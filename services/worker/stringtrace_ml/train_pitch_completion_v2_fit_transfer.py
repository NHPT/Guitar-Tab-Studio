"""Paired CPU fitting/P1 study; never update the original v2 trial or gates."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import time

from .download_guitar_techs_polyphonic import PROJECT_ROOT, digests, project_path, write_json
from .pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment

DESTINATION = Path("apps/api/data/training/pitch-completion-v2-fit-transfer")
DOCUMENT = Path("pitch-completion-v2-fit-transfer-preregistration.md")
STATUS_DOCUMENT = Path("pitch-completion-v2-fit-transfer-status.md")
RESULT_DOCUMENT = Path("pitch-completion-v2-fit-transfer-result.md")
ARMS = ("budget", "budget_p1")


def read(path: Path):
    return json.loads(project_path(path).read_text())


def original_hashes(source: Path) -> dict:
    names = ["commitment.json", "recipe.json", "sampling.json", "status.json",
             "reports/training.jsonl", "reports/cpu-implementation-gate.json",
             "reports/cpu-quality-gate.json", "recovery/cpu-pilot.pt", "recovery/cpu-diagnostic.pt",
             "reports/failure-diagnosis/plan.json", "reports/failure-diagnosis/summary.json"]
    return {name: digests(source / name)["sha256"] for name in names}


def value_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def freeze(destination: Path) -> None:
    source = project_path(DEFAULT_RUN)
    _, recipe, tracks, examples, sampling = verify_commitment(source)
    destination = project_path(destination)
    if destination.exists():
        raise FileExistsError("This paired experiment already exists; preserve its commitment")
    prior = read(source / "reports/failure-diagnosis/plan.json")
    train_ids = prior["subsets"]["pilot_training_audit"]
    if len(train_ids) != 1024 or sum(len(examples[i]["target_pitches"]) for i in train_ids) != 642:
        raise ValueError("Unexpected committed fitting subset")
    if not set(train_ids).issubset(sampling["pilot"]) or any(
        examples[i]["role"] != "train" or not examples[i]["completion_supervised"] or examples[i]["auxiliary_only"]
        for i in train_ids
    ):
        raise ValueError("Completion gradients must use the original training role only")
    views = defaultdict(list)
    for i in sampling["full_train"]:
        e = examples[i]
        if e["source"] == "Guitar-TECHS-P1-polyphonic" and e["auxiliary_only"]:
            if e["role"] != "train" or e["completion_supervised"] or e["target_pitches"] or e["candidate_pitches"]:
                raise ValueError("P1 completion/cardinality supervision must be absent")
            views[e["track_id"]].append(i)
    if len(views) != 64 or any(len(ids) < 4 for ids in views.values()):
        raise ValueError("P1 audit requires all 64 approved views")
    aux_ids = []
    for track_id in sorted(views):
        ranked = sorted(views[track_id], key=lambda i: value_hash(
            [recipe["seed"], "fit-transfer-p1-window", track_id, examples[i]["onset"]]))
        aux_ids.extend(ranked[:4])
    internal = sampling["internal"]
    if set(train_ids + aux_ids) & set(internal):
        raise ValueError("Gradient and internal roles overlap")
    permitted_tracks = {t["track_id"]: t for t in tracks}
    if any(permitted_tracks[examples[i]["track_id"]]["role"] != "train" for i in train_ids + aux_ids):
        raise ValueError("Track role differs from gradient role")
    spec = {
        "kind": "pitch-completion-v2-paired-fit-transfer-diagnostic", "seed": recipe["seed"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_run": str(DEFAULT_RUN), "source_artifacts_sha256": original_hashes(source),
        "implementation_sha256": digests(Path(__file__))["sha256"],
        "preregistration_sha256": digests(PROJECT_ROOT / DOCUMENT)["sha256"],
        "numeric_recipe": recipe,
        "training_ids": train_ids, "p1_auxiliary_ids": aux_ids, "internal_ids": internal,
        "training_ids_sha256": value_hash(train_ids), "auxiliary_ids_sha256": value_hash(aux_ids),
        "arms": list(ARMS), "maximum_epochs": 40, "updates_per_epoch_per_arm": 128,
        "auxiliary_batch_size": 2, "auxiliary_loss_multiplier": .25,
        "main_threshold": .5, "fit_f1_minimum": .95, "consecutive_common_fit_epochs": 2,
        "threads": 4, "maximum_seconds": 10800, "maximum_rss_gib": 6,
        "training_feature_cache_mib": 4096, "evaluation_feature_cache_mib": 384,
        "free_space_reserve_bytes": 1024**3,
        "disk_features_enabled": False, "GPU_training_authorized": False,
        "threshold_selection_authorized": False, "production_admitted": False,
        "internal_audio_before_checkpoint_freeze": False, "P2_audio_opened": False,
        "protected_assets_opened": False,
        "metadata": {
            "training_groups": len(train_ids), "training_targets": 642,
            "positive_training_groups": sum(bool(examples[i]["target_pitches"]) for i in train_ids),
            "training_sources": dict(Counter(examples[i]["source"] for i in train_ids)),
            "p1_auxiliary_groups": len(aux_ids), "p1_views": len(views),
            "internal_groups": len(internal),
            "internal_targets": sum(len(examples[i]["target_pitches"]) for i in internal),
        },
    }
    destination.mkdir(parents=True)
    write_json(destination / "commitment.json", spec)
    print(json.dumps({"event": "paired-scope-frozen", **spec["metadata"]}), flush=True)


def scores(counts: dict) -> dict:
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


class Study:
    def __init__(self, destination: Path):
        self.run = project_path(destination)
        self.spec = read(self.run / "commitment.json")
        self.commitment_sha256 = digests(self.run / "commitment.json")["sha256"]
        self.source = project_path(PROJECT_ROOT / self.spec["source_run"])
        self.verify()
        _, self.recipe, tracks, self.examples, _ = verify_commitment(self.source)
        if self.recipe != self.spec["numeric_recipe"]:
            raise ValueError("Original numeric recipe differs from the study commitment")
        import numpy as np
        import torch
        from .pitch_completion_v2_model import V2Dataset, V2Model
        self.np, self.torch = np, torch
        torch.set_num_threads(self.spec["threads"])
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(self.spec["seed"])
        self.models = {ARMS[0]: V2Model(self.recipe, reduced=True)}
        self.models[ARMS[1]] = copy.deepcopy(self.models[ARMS[0]])
        self.optimizers = {name: torch.optim.AdamW(
            model.parameters(), lr=self.recipe["optimization"]["learning_rate"],
            weight_decay=self.recipe["optimization"]["weight_decay"]) for name, model in self.models.items()}
        self.steps = {name: 0 for name in ARMS}
        self.dataset = V2Dataset(tracks, self.examples, self.recipe, self.run, diagnostic_ids=[])
        self.dataset.cache_budget = self.spec["training_feature_cache_mib"] * 1024**2
        self.tracks = tracks
        self.started = time.monotonic()
        self.history = []
        self.state = {"state": "running", "stage": "preflight", "pid": os.getpid(),
                      "epoch": 0, "optimizer_steps": self.steps, "GPU_training_started": False,
                      "CPU_training_started": False,
                      "P2_audio_opened": False, "protected_assets_opened": False,
                      "internal_audio_opened": False, "production_admitted": False}
        self.event("initialized", same_initial_weights=all(
            torch.equal(v, self.models[ARMS[1]].state_dict()[k])
            for k, v in self.models[ARMS[0]].state_dict().items()))

    def verify(self):
        if digests(self.run / "commitment.json")["sha256"] != self.commitment_sha256:
            raise ValueError("Paired input commitment changed during execution")
        verify_commitment(self.source)
        if original_hashes(self.source) != self.spec["source_artifacts_sha256"]:
            raise ValueError("Original trial or failure evidence changed")
        if digests(Path(__file__))["sha256"] != self.spec["implementation_sha256"]:
            raise ValueError("Paired implementation changed after freeze")
        if digests(PROJECT_ROOT / DOCUMENT)["sha256"] != self.spec["preregistration_sha256"]:
            raise ValueError("Preregistration changed after freeze")

    def budget(self):
        if time.monotonic() - self.started > self.spec["maximum_seconds"]:
            raise RuntimeError("Paired study exhausted its frozen runtime budget")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3 > self.spec["maximum_rss_gib"]:
            raise RuntimeError("Paired study exceeded its frozen RSS limit")
        if shutil.disk_usage(self.run).free < self.spec["free_space_reserve_bytes"]:
            raise RuntimeError("Paired study breached the free-space reserve")

    def event(self, stage: str, **values):
        event = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage,
                 "elapsed_seconds": round(time.monotonic() - self.started, 3), **values}
        self.state.update(event)
        self.state["optimizer_steps"] = dict(self.steps)
        reports = self.run / "reports"
        reports.mkdir(exist_ok=True)
        with (reports / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        write_json(self.run / "status.json", self.state)
        self.status_document()
        print(json.dumps(event, allow_nan=False), flush=True)

    def status_document(self):
        lines = [
            "# Pitch completion v2：拟合与迁移对照状态", "",
            f"状态：{self.state['state']}。阶段：{self.state['stage']}。",
            f"当前轮数：{self.state['epoch']} / {self.spec['maximum_epochs']}。",
            f"更新次数：预算对照 {self.steps['budget']}，P1 对照 {self.steps['budget_p1']}。",
            "",
            "两组使用同样的 1,024 个补全训练组；P1 对照另有 256 个固定辅助窗口。",
            "训练侧条件确定共同结束轮数；末轮快照冻结后再评估内部来源。",
        ]
        if self.history:
            last = self.history[-1]
            lines += ["", "| 对照 | 训练 F1（阈值 0.5） | TP | FP | FN |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for name, title in (("budget", "增加预算"), ("budget_p1", "增加预算与 P1")):
                m = last["training_metrics"][name]["thresholds"]["0.5"]
                lines.append(f"| {title} | {m['f1']:.6f} | {m['tp']} | {m['fp']} | {m['fn']} |")
        if self.state.get("failure_type"):
            lines += ["", f"本次停止类型：{self.state['failure_type']}。"]
        lines += ["", "原 G3 失败记录保留。本轮属于研究诊断，不表示生产模型准入或发布。", ""]
        project_path(PROJECT_ROOT / STATUS_DOCUMENT).write_text("\n".join(lines))

    def gradient_batch(self, indexes: list[int], auxiliary=False):
        for index in indexes:
            e = self.examples[index]
            if e["role"] != "train" or bool(e["auxiliary_only"]) != auxiliary:
                raise ValueError("Forbidden gradient role")
        batch = self.dataset.batch(indexes, "cpu")
        if auxiliary:
            if bool(batch["completion_weight"].any()) or bool(batch["target"].any()) or bool(batch["candidate_mask"].any()):
                raise ValueError("Auxiliary-only P1 has completion supervision")
        return batch

    def epoch(self, epoch: int):
        from .pitch_completion_v2_model import v2_loss
        torch, np = self.torch, self.np
        ordered = np.random.default_rng(self.spec["seed"] + epoch).permutation(self.spec["training_ids"]).tolist()
        auxiliary = np.random.default_rng(self.spec["seed"] + 100000 + epoch).permutation(
            self.spec["p1_auxiliary_ids"]).tolist()
        size, aux_size = self.recipe["optimization"]["batch_size"], self.spec["auxiliary_batch_size"]
        totals = {name: defaultdict(float) for name in ARMS}
        for model in self.models.values():
            model.train()
        for batch_index, start in enumerate(range(0, len(ordered), size)):
            self.budget()
            batch = self.gradient_batch(ordered[start:start + size])
            aux_batch = self.gradient_batch(auxiliary[batch_index * aux_size:(batch_index + 1) * aux_size], auxiliary=True)
            for name in ARMS:
                optimizer, model = self.optimizers[name], self.models[name]
                optimizer.zero_grad(set_to_none=True)
                loss, parts = v2_loss(model(batch["features"], batch["candidate_mask"]), batch, self.recipe)
                if name == "budget_p1":
                    extra, extra_parts = v2_loss(model(aux_batch["features"], aux_batch["candidate_mask"]), aux_batch, self.recipe)
                    if float(extra_parts["completion"]) != 0 or float(extra_parts["cardinality"]) != 0:
                        raise ValueError("P1 contributes completion/cardinality loss")
                    loss = loss + self.spec["auxiliary_loss_multiplier"] * extra
                    totals[name]["p1_auxiliary"] += float(extra.detach())
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite paired loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.recipe["optimization"]["gradient_clip"],
                                                     error_if_nonfinite=True)
                first = next(model.parameters())
                before = first.detach().clone() if self.steps[name] == 0 else None
                optimizer.step()
                self.steps[name] += 1
                if before is not None:
                    delta = float((first.detach() - before).abs().max())
                    if not math.isfinite(delta) or delta <= 0:
                        raise RuntimeError("Paired optimizer made no actual parameter update")
                    self.state["CPU_training_started"] = True
                    self.event("first-update", arm=name, parameter_max_update=delta, gradient_norm=float(norm))
                for key, value in parts.items():
                    totals[name][key] += float(value.detach())
                totals[name]["total"] += float(loss.detach())
                del loss, parts
                if name == "budget_p1":
                    del extra, extra_parts
            if (batch_index + 1) % 16 == 0:
                self.event("training", epoch=epoch, batch=batch_index + 1,
                           batches=self.spec["updates_per_epoch_per_arm"])
            del batch, aux_batch
        if self.steps["budget"] != self.steps["budget_p1"]:
            raise ValueError("Paired optimizer budgets diverged")
        return {name: {k: value / self.spec["updates_per_epoch_per_arm"] for k, value in parts.items()}
                for name, parts in totals.items()}

    def evaluate(self, ids: list[int], *, internal=False):
        from .pitch_completion_v2_model import decode_masks
        torch = self.torch
        thresholds = self.recipe["thresholds"]
        totals = {name: {str(t): {"tp": 0, "fp": 0, "fn": 0} for t in thresholds} for name in ARMS}
        source_totals = {name: {str(t): defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0}) for t in thresholds} for name in ARMS}
        attrs = {name: {"positive_groups": 0, "positive_count_zero": 0, "positive_count_histogram": Counter(),
                        "target_ranks": [], "target_raw": [], "target_joint": [],
                        "dense": {key: {"tp": 0, "fp": 0, "fn": 0} for key in ("pitch", "onset")}} for name in ARMS}
        stream = (self.run / "reports/internal-targets.jsonl").open("x") if internal else None
        if internal:
            if not (self.run / "checkpoint-freeze.json").exists():
                raise RuntimeError("Internal audio cannot be opened before checkpoint freeze")
            self.state["internal_audio_opened"] = True
        for model in self.models.values():
            model.eval()
        try:
            with torch.inference_mode():
                size = self.recipe["optimization"]["batch_size"]
                for start in range(0, len(ids), size):
                    self.budget()
                    indexes = ids[start:start + size]
                    if any(self.examples[i]["role"] != ("internal" if internal else "train") for i in indexes):
                        raise ValueError("Evaluation role mismatch")
                    batch = self.dataset.batch(indexes, "cpu")
                    target, present = batch["target"].bool(), batch["candidate_mask"].bool()
                    eligible = ~present & batch["completion_weight"].bool()[:, None]
                    for name, model in self.models.items():
                        output = model(batch["features"], batch["candidate_mask"])
                        raw, card = output["completion"].sigmoid(), output["cardinality"].softmax(-1)
                        count = card.argmax(-1)
                        joint = raw * (1 - card[:, :1])
                        masked = joint.masked_fill(present, -1)
                        order = masked.argsort(dim=-1, descending=True, stable=True)
                        ranks = torch.empty_like(order)
                        ranks.scatter_(1, order, torch.arange(49).expand_as(order))
                        positive = target.any(-1)
                        attrs[name]["positive_groups"] += int(positive.sum())
                        attrs[name]["positive_count_zero"] += int((positive & (count == 0)).sum())
                        attrs[name]["positive_count_histogram"].update(count[positive].tolist())
                        attrs[name]["target_ranks"].extend((ranks[target] + 1).tolist())
                        attrs[name]["target_raw"].extend(raw[target].tolist())
                        attrs[name]["target_joint"].extend(joint[target].tolist())
                        for dense_name in ("pitch", "onset"):
                            predicted = output[dense_name].sigmoid() >= .5
                            reference, mask = batch["dense_" + dense_name].bool(), batch[dense_name + "_mask"].bool()
                            for k, value in (("tp", predicted & reference & mask),
                                             ("fp", predicted & ~reference & mask),
                                             ("fn", ~predicted & reference & mask)):
                                attrs[name]["dense"][dense_name][k] += int(value.sum())
                        for threshold in thresholds:
                            predicted, _ = decode_masks(output, batch["candidate_mask"], threshold)
                            if bool((predicted & present).any()):
                                raise ValueError("Decoder changed an existing candidate pitch")
                            values = {
                                "tp": (predicted & target & eligible).sum(-1).tolist(),
                                "fp": (predicted & ~target & eligible).sum(-1).tolist(),
                                "fn": (~predicted & target & eligible).sum(-1).tolist(),
                            }
                            for k, v in values.items():
                                totals[name][str(threshold)][k] += sum(v)
                                for local, index in enumerate(indexes):
                                    source_totals[name][str(threshold)][self.examples[index]["source"]][k] += v[local]
                        if stream:
                            for local, index in enumerate(indexes):
                                for pitch in self.examples[index]["target_pitches"]:
                                    p = pitch - 40
                                    stream.write(json.dumps({
                                        "arm": name, "example_index": index, "source": self.examples[index]["source"],
                                        "target_pitch": pitch, "predicted_count": int(count[local]),
                                        "p_count_zero": float(card[local, 0]), "raw_probability": float(raw[local, p]),
                                        "joint_probability": float(joint[local, p]), "absent_rank": int(ranks[local, p]) + 1,
                                    }, allow_nan=False) + "\n")
                        del output
                    if internal and (start // size + 1) % 128 == 0:
                        self.event("internal-evaluation", groups_completed=start + len(indexes), groups_total=len(ids))
                    del batch
        finally:
            if stream:
                stream.close()
        results = {}
        for name in ARMS:
            detail = attrs[name]
            for key in ("target_ranks", "target_raw", "target_joint"):
                values = detail.pop(key)
                detail[key + "_summary"] = {
                    "n": len(values), "mean": float(self.np.mean(values)) if values else None,
                    "median": float(self.np.median(values)) if values else None,
                    "top1": sum(v == 1 for v in values) if key == "target_ranks" else None,
                }
            detail["positive_count_histogram"] = dict(detail["positive_count_histogram"])
            detail["dense"] = {k: scores(v) for k, v in detail["dense"].items()}
            results[name] = {
                "groups": len(ids), "thresholds": {str(t): {**scores(totals[name][str(t)]),
                    "sources": {s: scores(c) for s, c in source_totals[name][str(t)].items()}} for t in thresholds},
                "attribution": detail, "changed_base_candidates": 0,
            }
        return results

    def snapshot(self, epoch: int):
        for name, model in self.models.items():
            path = self.run / f"{name}-recovery.pt"
            temporary = path.with_suffix(".pt.writing")
            self.torch.save({
                "kind": "pitch-completion-v2-paired-private-research", "arm": name, "epoch": epoch,
                "optimizer_steps": self.steps[name], "numeric_recipe": self.recipe,
                "study_commitment_sha256": digests(self.run / "commitment.json")["sha256"],
                "model_state_dict": model.state_dict(), "optimizer_state_dict": self.optimizers[name].state_dict(),
                "production_admitted": False, "threshold": self.spec["main_threshold"],
            }, temporary)
            temporary.replace(path)

    def execute(self):
        consecutive = 0
        for epoch in range(1, self.spec["maximum_epochs"] + 1):
            self.state["epoch"] = epoch
            losses = self.epoch(epoch)
            metrics = self.evaluate(self.spec["training_ids"])
            record = {"epoch": epoch, "mean_losses": losses, "training_metrics": metrics}
            self.history.append(record)
            write_json(self.run / f"reports/train-epoch-{epoch:02d}.json", record)
            self.snapshot(epoch)
            fitted = all(metrics[name]["thresholds"]["0.5"]["f1"] >= self.spec["fit_f1_minimum"] for name in ARMS)
            consecutive = consecutive + 1 if fitted else 0
            self.event("training-epoch-complete", epoch=epoch,
                       fitting_metrics={name: metrics[name]["thresholds"]["0.5"] for name in ARMS},
                       common_fit_consecutive_epochs=consecutive, mean_losses=losses)
            if consecutive >= self.spec["consecutive_common_fit_epochs"]:
                break
        self.verify()
        final = {
            "epoch": epoch, "optimizer_steps_per_arm": dict(self.steps),
            "stop_reason": "common-training-fit" if consecutive >= 2 else "maximum-epochs",
            "training_metrics": self.history[-1]["training_metrics"],
            "checkpoint_sha256": {name: digests(self.run / f"{name}-recovery.pt")["sha256"] for name in ARMS},
            "threshold": self.spec["main_threshold"], "threshold_selected": False,
            "production_admitted": False,
        }
        write_json(self.run / "checkpoint-freeze.json", final)
        self.event("checkpoint-frozen", checkpoint_sha256=final["checkpoint_sha256"])
        self.optimizers.clear()
        self.dataset.feature_cache.clear()
        self.dataset.audio_cache.clear()
        del self.dataset
        gc.collect()
        from .pitch_completion_v2_model import V2Dataset
        self.dataset = V2Dataset(self.tracks, self.examples, self.recipe, self.run, diagnostic_ids=[])
        internal = self.evaluate(self.spec["internal_ids"], internal=True)
        self.verify()
        if any(digests(self.run / f"{name}-recovery.pt")["sha256"] != h for name, h in final["checkpoint_sha256"].items()):
            raise ValueError("Frozen checkpoints changed during internal evaluation")
        result = {
            "kind": self.spec["kind"], "completed": True, **final, "internal_metrics": internal,
            "original_artifacts_unchanged": True, "P2_audio_opened": False,
            "protected_assets_opened": False, "GPU_training_started": False,
        }
        write_json(self.run / "reports/result.json", result)
        self.result_document(result)
        self.state["state"] = "completed"
        self.event("completed", internal_metrics_at_0_5={name: internal[name]["thresholds"]["0.5"] for name in ARMS})
        directory = self.dataset.feature_directory
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()

    def result_document(self, result: dict):
        lines = ["# Pitch completion v2：拟合与迁移对照结果", "",
                 f"共同结束轮数：{result['epoch']}。每组更新 {self.steps['budget']} 次。",
                 f"停止原因：{result['stop_reason']}。原 G3 失败记录保留，本轮无生产准入。",
                 "", "| 数据与对照 | 阈值 | TP | FP | FN | Precision | Recall | F1 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for role, key in (("训练侧", "training_metrics"), ("内部开发", "internal_metrics")):
            for name, title in (("budget", "增加预算"), ("budget_p1", "增加预算与 P1")):
                for threshold in ("0.1", "0.5"):
                    m = result[key][name]["thresholds"][threshold]
                    lines.append(f"| {role} / {title} | {threshold} | {m['tp']} | {m['fp']} | {m['fn']} |"
                                 f" {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.6f} |")
        lines += ["", "两组从相同参数开始，补全组、顺序、更新次数和解码规则相同。"
                  "P1 对照额外使用已知正例辅助监督，未给 P1 数量或缺失音高标签。",
                  "停止轮数只由训练侧条件决定；内部音频在末轮快照冻结后读取一次，"
                  "没有按内部结果挑选轮数或阈值。", ""]
        fitted = {name: result["training_metrics"][name]["thresholds"]["0.5"]["f1"] >= .95 for name in ARMS}
        lines.append("训练拟合达到预定 0.95 标准：" + "，".join(
            f"{'增加预算' if name == 'budget' else 'P1 对照'} {'达到' if fitted[name] else '未达到'}" for name in ARMS) + "。")
        delta = result["internal_metrics"]["budget_p1"]["thresholds"]["0.5"]["f1"] - result["internal_metrics"]["budget"]["thresholds"]["0.5"]["f1"]
        lines.append(f"P1 对照在固定阈值 0.5 的内部 F1 差值为 {delta:+.6f}。"
                     "单一种子及已观察内部数据不能证明稳定泛化；完整数值按来源保存在审计记录中。")
        lines += ["", "原输入、代码、配方、门禁和快照哈希前后一致。P2 与受保护评测保持未读，"
                  "未启动 MPS、修改生产模型、提交或发布。", ""]
        project_path(PROJECT_ROOT / RESULT_DOCUMENT).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("freeze", "run"))
    parser.add_argument("--run", type=Path, default=DESTINATION)
    args = parser.parse_args()
    destination = project_path(args.run)
    if args.phase == "freeze":
        freeze(destination)
        return
    with (destination / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (destination / "status.json").exists():
            raise SystemExit("Paired study already started; do not repeat it")
        study = None
        try:
            study = Study(destination)
            study.execute()
        except Exception as error:
            if study is not None:
                study.state["state"] = "failed"
                study.event("failed", failure_type=type(error).__name__)
            raise


if __name__ == "__main__":
    main()
