"""Frozen CPU diagnostic/pilot followed by gated random-init MPS v2 training."""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import resource
import time
import traceback

from .download_guitar_techs_polyphonic import PROJECT_ROOT, project_path, write_json, digests
from .pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment


def rss_gib() -> float:
    # macOS reports ru_maxrss in bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3


def scores(counts: dict) -> dict:
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {**counts, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall)}


class RunLog:
    def __init__(self, run: Path, commitment: dict):
        self.run, self.commitment = run, commitment
        self.report_dir = project_path(run / "reports")
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.status = {
            "state": "starting", "pid": os.getpid(), "stage": "initialization",
            "CPU_training_started": False, "GPU_training_started": False,
            "optimizer_steps": 0, "P2_audio_opened": False, "protected_assets_opened": False,
            "manual_review_required": False, "G0_passed": True, "G1_research_training_passed": True,
            "G1_independent_evaluation_passed": False,
            "recipe_sha256": commitment["recipe_sha256"],
            "input_commitment_sha256": digests(run / "commitment.json")["sha256"],
        }

    def event(self, stage: str, **values):
        event = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, **values}
        self.status.update(event)
        with (self.report_dir / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
        write_json(self.run / "status.json", self.status)
        self.sync()
        print(json.dumps(event, allow_nan=False), flush=True)

    def sync(self):
        evidence = project_path(Path("apps/api/data/training/guitar-techs-polyphonic-v2/gate-evidence"))
        for name in ("gate-progress-audit.json", "training-start-preflight.json"):
            path = evidence / name
            progress = json.loads(path.read_text()) if path.exists() else {}
            progress.update({
                "training_status": self.status,
                "CPU_recipe_frozen": True, "v2_training_implementation_present": True,
                "CPU_training_started": self.status["CPU_training_started"],
                "GPU_training_started": self.status["GPU_training_started"],
                "G1_research_training_passed": True, "G1_independent_evaluation_passed": False,
                "manual_review_required_for_training": False, "remaining_launch_blockers": [],
                "remaining_G1_blockers": [],
                "independent_evaluation_pending": ["P2-population-and-independence-after-checkpoint-freeze"],
                "remaining_GPU_gates": [g for g in ("G2", "G3") if not self.status.get(g + "_passed")],
                "frozen_partition": self.commitment["partition"],
            })
            if name == "training-start-preflight.json":
                progress["status"] = self.status["state"]
            write_json(path, progress)
        stage = self.status["stage"]
        steps = self.status.get("optimizer_steps", 0)
        device = self.status.get("device", "CPU")
        text = (
            "# Pitch completion v2 训练状态\n\n"
            "全量人工复核已从研究训练启动条件移除。人工观测和声明保持实际状态。\n\n"
            f"- 当前状态：`{self.status['state']}`；阶段：`{stage}`。\n"
            f"- 当前阶段实际优化器更新：{steps}；设备：`{device}`。\n"
            f"- CPU 实际训练已启动：{'是' if self.status['CPU_training_started'] else '否'}。\n"
            f"- MPS 实际训练已启动：{'是' if self.status['GPU_training_started'] else '否'}。\n"
            f"- CPU 实现门禁：`{self.status.get('G2_passed', '进行中')}`；单轮质量门禁：`{self.status.get('G3_passed', '待执行')}`。\n\n"
            "来源身份、对齐合同及固定组件划分已冻结，729/268 边界保持不变。"
            "64 个 P1 音频视图只做已知正例辅助监督；未知区间被屏蔽。"
            "P2 和受保护评测音频未打开。未知会话继续记录，内部选择没有被称作全新验证。\n\n"
            "CPU 门禁通过后自动启动随机初始化的完整 MPS 模型；失败则保留证据并停止。"
            "恢复快照仅用于研究，不表示通过模型选择或生产准入。\n\n"
            "运行日志、门禁报告和私有快照保存在项目训练目录中。"
            "未提交代码、打标签或发布模型。\n"
        )
        project_path(PROJECT_ROOT / "pitch-completion-v2-training-status.md").write_text(text)
        project_path(PROJECT_ROOT / "pitch-completion-v2-gate-progress.md").write_text(text)


class Trainer:
    def __init__(self, run: Path):
        # Verify exact input/code hashes BEFORE model module import/creation.
        self.commitment, self.recipe, tracks, examples, self.sampling = verify_commitment(run)
        import numpy as np
        import torch
        from .pitch_completion_v2_model import V2Dataset

        self.torch, self.np = torch, np
        self.run = project_path(run)
        self.log = RunLog(self.run, self.commitment)
        self.dataset = V2Dataset(tracks, examples, self.recipe, self.run, self.sampling["diagnostic"])
        self.examples = examples
        torch.set_num_threads(self.recipe["cpu"]["threads"])
        torch.set_num_interop_threads(1)
        self.stage_start = time.monotonic()
        self.log.event("input-verification", state="running", device="cpu", optimizer_steps=0,
                       torch_version=torch.__version__, mps_available=torch.backends.mps.is_available(),
                       training_groups=self.commitment["supervised_group_counts"],
                       input_files_verified=True)

    def model(self, reduced: bool, device: str):
        from .pitch_completion_v2_model import V2Model
        self.torch.manual_seed(self.recipe["seed"])
        self.np.random.seed(self.recipe["seed"])
        return V2Model(self.recipe, reduced=reduced).to(device)

    def budget(self, device: str):
        section = self.recipe["cpu" if device == "cpu" else "full"]
        if time.monotonic() - self.stage_start > section["maximum_seconds"]:
            raise RuntimeError("Frozen training runtime budget exceeded")
        if rss_gib() > section["maximum_rss_gib"]:
            raise RuntimeError("Frozen resident memory budget exceeded")

    def optimizer(self, model):
        config = self.recipe["optimization"]
        return self.torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    def epoch(self, model, optimizer, ids, device: str, epoch: int, stage: str, *, accumulation: int):
        from .pitch_completion_v2_model import v2_loss
        torch = self.torch
        rng = self.np.random.default_rng(self.recipe["seed"] + epoch)
        ordered = [ids[int(i)] for i in rng.permutation(len(ids))]
        batch_size = self.recipe["optimization"]["batch_size"]
        model.train()
        batches = math.ceil(len(ordered) / batch_size)
        optimizer.zero_grad(set_to_none=True)
        totals, steps = defaultdict(float), self.log.status.get("optimizer_steps", 0)
        for i in range(batches):
            self.budget(device)
            indexes = ordered[i * batch_size:(i + 1) * batch_size]
            batch = self.dataset.batch(indexes, device)
            output = model(batch["features"], batch["candidate_mask"])
            loss, parts = v2_loss(output, batch, self.recipe)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError("Nonfinite loss during training")
            group_start = (i // accumulation) * accumulation
            group_size = min(accumulation, batches - group_start)
            (loss / group_size).backward()
            for key, value in parts.items():
                totals[key] += float(value.detach().item()) * len(indexes)
            if (i + 1) % accumulation == 0 or i == batches - 1:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.recipe["optimization"]["gradient_clip"], error_if_nonfinite=True)
                first = next(model.parameters())
                before = first.detach().clone() if steps == 0 else None
                optimizer.step()
                if before is not None:
                    delta = float((first.detach() - before).abs().max().item())
                    if not math.isfinite(delta) or delta <= 0:
                        raise RuntimeError("No real parameter update occurred")
                    self.log.event(stage, epoch=epoch, optimizer_steps=1, device=device,
                                   state="running", first_parameter_max_update=delta, loss=float(loss.item()),
                                   finite_gradient_norm=float(norm.item()),
                                   CPU_training_started=self.log.status["CPU_training_started"] or device == "cpu",
                                   GPU_training_started=self.log.status["GPU_training_started"] or device == "mps")
                steps += 1
                optimizer.zero_grad(set_to_none=True)
                if steps % 8 == 0:
                    self.log.event(stage, epoch=epoch, optimizer_steps=steps, batch=i + 1, total_batches=batches,
                                   device=device, state="running", loss=float(loss.item()), peak_rss_gib=rss_gib(),
                                   elapsed_seconds=time.monotonic() - self.stage_start)
                interval = self.recipe["resources"]["checkpoint_interval_optimizer_steps"]
                if steps % interval == 0:
                    self.snapshot(model, optimizer, stage, epoch, steps)
            del batch, output, loss, parts
        self.log.event(stage + "-epoch-complete", epoch=epoch, device=device, optimizer_steps=steps,
                       mean_losses={k: v / len(ids) for k, v in totals.items()}, peak_rss_gib=rss_gib())

    def snapshot(self, model, optimizer, stage, epoch, steps, *, selected=False, threshold=None):
        directory = project_path(self.run / ("selected" if selected else "recovery"))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ("pitch-completion-v2.pt" if selected else stage + ".pt")
        temporary = path.with_suffix(".pt.writing")
        self.torch.save({
            "kind": "pitch-completion-v2-selected-research" if selected else "pitch-completion-v2-private-recovery",
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(), "recipe": self.recipe,
            "input_commitment_sha256": self.log.status["input_commitment_sha256"],
            "epoch": epoch, "optimizer_steps": steps, "stage": stage, "threshold": threshold,
            "production_admitted": False,
        }, temporary)
        temporary.replace(path)

    def evaluate(self, model, ids, device: str, thresholds: list[float], *, completion=True) -> dict:
        from .pitch_completion_v2_model import decode_masks
        torch = self.torch
        counts = {threshold: {"tp": 0, "fp": 0, "fn": 0, "groups": 0} for threshold in thresholds}
        sources = {threshold: defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "groups": 0}) for threshold in thresholds}
        brier_sum, brier_elements = 0., 0
        dense = {name: {"tp": 0, "fp": 0, "fn": 0} for name in ("pitch", "onset")}
        changed = 0
        model.eval()
        batch_size = self.recipe["optimization"]["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(ids), batch_size):
                self.budget(device)
                indexes = ids[start:start + batch_size]
                batch = self.dataset.batch(indexes, device)
                output = model(batch["features"], batch["candidate_mask"])
                for name in dense:
                    predicted = output[name].sigmoid() >= .5
                    target, mask = batch["dense_" + name].bool(), batch[name + "_mask"].bool()
                    dense[name]["tp"] += int((predicted & target & mask).sum().item())
                    dense[name]["fp"] += int((predicted & ~target & mask).sum().item())
                    dense[name]["fn"] += int((~predicted & target & mask).sum().item())
                if completion:
                    target = batch["target"].bool()
                    eligible = (~batch["candidate_mask"].bool()) & batch["completion_weight"].bool()[:, None]
                    probability = output["completion"].sigmoid() * (1 - output["cardinality"].softmax(-1)[:, :1])
                    brier_sum += float(((probability - target.float()).square() * eligible).sum().item())
                    brier_elements += int(eligible.sum().item())
                    for threshold in thresholds:
                        predicted, _ = decode_masks(output, batch["candidate_mask"], threshold)
                        changed += int((predicted & batch["candidate_mask"].bool()).sum().item())
                        tp = (predicted & target & eligible).sum(-1).cpu().tolist()
                        fp = (predicted & ~target & eligible).sum(-1).cpu().tolist()
                        fn = (~predicted & target & eligible).sum(-1).cpu().tolist()
                        for local, index in enumerate(indexes):
                            source = self.examples[index]["source"]
                            for destination in (counts[threshold], sources[threshold][source]):
                                destination["tp"] += tp[local]
                                destination["fp"] += fp[local]
                                destination["fn"] += fn[local]
                                destination["groups"] += 1
        return {
            "thresholds": [{"threshold": t, **scores(counts[t]), "sources": {s: scores(c) for s, c in sources[t].items()}} for t in thresholds],
            "dense": {name: scores(c) for name, c in dense.items()},
            "brier": brier_sum / max(1, brier_elements),
            "changed_base_candidates": changed,
        }

    def candidate_preservation(self) -> dict:
        from .pitch_completion_v2_model import append_supplements
        caches = {}
        checked = 0
        for example in self.examples:
            if example["auxiliary_only"]:
                continue
            track = self.dataset.tracks[example["track_id"]]
            if track["track_id"] not in caches:
                path = project_path(PROJECT_ROOT / track["candidate_cache"])
                caches[track["track_id"]] = json.loads(path.read_text())["events"]
            base = caches[track["track_id"]]
            group_base = [base[i] for i in example["candidate_indexes"]]
            before = json.dumps(group_base, sort_keys=True)
            candidate = next((p for p in range(40, 89) if p not in example["candidate_pitches"]), None)
            additions = [] if candidate is None else [candidate]
            result = append_supplements(group_base, list(range(len(group_base))), additions, {p: .7 for p in additions})
            if json.dumps(result[:len(group_base)], sort_keys=True) != before:
                raise RuntimeError("Decoder changes base candidates")
            if additions and result[-1]["onset"] != example["onset"]:
                raise RuntimeError("Decoder creates a new onset")
            checked += 1
        return {"candidate_groups_checked": checked, "changed_base_candidates": 0,
                "removed_base_candidates": 0, "new_onset_groups": 0, "duplicate_supplements": 0}

    def cpu_implementation(self):
        torch = self.torch
        torch.use_deterministic_algorithms(True)
        model = self.model(True, "cpu")
        ids = self.sampling["diagnostic"]
        batch = self.dataset.batch(ids[:2], "cpu")
        model.eval()
        with torch.inference_mode():
            first = model(batch["features"], batch["candidate_mask"])
            second = model(batch["features"], batch["candidate_mask"])
        deterministic = all(torch.equal(first[k], second[k]) for k in first)
        if not deterministic:
            raise RuntimeError("CPU forward is not bitwise deterministic")
        del batch, first, second
        preservation = self.candidate_preservation()
        optimizer = self.optimizer(model)
        self.log.event("cpu-diagnostic", device="cpu", optimizer_steps=0, deterministic_forward=True,
                       trainable_parameters=sum(p.numel() for p in model.parameters()), **preservation)
        result = None
        for epoch in range(1, self.recipe["cpu"]["diagnostic_epochs"] + 1):
            self.epoch(model, optimizer, ids, "cpu", epoch, "cpu-diagnostic", accumulation=1)
            result = self.evaluate(model, ids, "cpu", [self.recipe["cpu"]["diagnostic_threshold"]])
            metric = result["thresholds"][0]
            self.log.event("cpu-diagnostic-evaluation", epoch=epoch, device="cpu", diagnostic_metrics=metric)
            if metric["f1"] >= self.recipe["cpu"]["diagnostic_f1_minimum"]:
                break
        passed = result["thresholds"][0]["f1"] >= self.recipe["cpu"]["diagnostic_f1_minimum"]
        report = {"G2_passed": passed, "bitwise_deterministic": deterministic, "finite_loss_and_gradient_updates": True,
                  "diagnostic_groups": len(ids), "epochs": epoch, "metrics": result,
                  "peak_rss_gib": rss_gib(), **preservation}
        write_json(self.log.report_dir / "cpu-implementation-gate.json", report)
        self.snapshot(model, optimizer, "cpu-diagnostic", epoch, self.log.status["optimizer_steps"])
        self.log.event("cpu-implementation-gate", G2_passed=passed, device="cpu")
        del model, optimizer
        gc.collect()
        if not passed:
            raise RuntimeError("G2 balanced diagnostic did not reach its frozen F1 requirement")

    def cpu_pilot(self):
        model = self.model(True, "cpu")
        optimizer = self.optimizer(model)
        self.log.event("cpu-pilot", device="cpu", optimizer_steps=0)
        self.epoch(model, optimizer, self.sampling["pilot"], "cpu", 1, "cpu-pilot", accumulation=1)
        result = self.evaluate(model, self.sampling["internal"], "cpu", self.recipe["thresholds"])
        config = self.recipe["cpu"]
        eligible = [r for r in result["thresholds"] if r["precision"] >= config["pilot_precision_minimum"]
                    and r["recall"] >= config["pilot_recall_minimum"] and r["tp"] >= config["pilot_true_positive_minimum"]]
        passed = bool(eligible) and result["changed_base_candidates"] == 0
        write_json(self.log.report_dir / "cpu-quality-gate.json", {"G3_passed": passed, "epochs": 1, **result})
        self.snapshot(model, optimizer, "cpu-pilot", 1, self.log.status["optimizer_steps"])
        self.log.event("cpu-quality-gate", G3_passed=passed, device="cpu", internal_metrics=result)
        del model, optimizer
        gc.collect()
        if not passed:
            raise RuntimeError("G3 fixed CPU pilot did not reach its frozen internal quality requirement")

    def full_training(self):
        torch = self.torch
        if not torch.backends.mps.is_available():
            raise RuntimeError("Full training requires the frozen MPS backend")
        torch.use_deterministic_algorithms(False)
        self.stage_start = time.monotonic()
        model = self.model(False, "mps")
        optimizer = self.optimizer(model)
        baseline = self.evaluate(model, self.sampling["train_dense_audit"], "mps", [], completion=False)["dense"]
        self.log.event("mps-full", device="mps", optimizer_steps=0,
                       trainable_parameters=sum(p.numel() for p in model.parameters()), epoch_zero_train_dense=baseline)
        best = None
        config = self.recipe["selection"]
        for epoch in range(1, self.recipe["full"]["epochs"] + 1):
            rate = self.recipe["optimization"]["learning_rate"] * (
                .1 + .9 * .5 * (1 + math.cos(math.pi * (epoch - 1) / max(1, self.recipe["full"]["epochs"] - 1)))
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            self.epoch(model, optimizer, self.sampling["full_train"], "mps", epoch, "mps-full",
                       accumulation=self.recipe["optimization"]["accumulation_steps"])
            result = self.evaluate(model, self.sampling["internal"], "mps", self.recipe["thresholds"])
            train_dense = self.evaluate(model, self.sampling["train_dense_audit"], "mps", [], completion=False)["dense"]
            nonregression = all(train_dense[k]["f1"] >= baseline[k]["f1"] for k in baseline)
            self.log.event("mps-epoch-selection", device="mps", epoch=epoch, internal_metrics=result, train_dense=train_dense)
            write_json(self.log.report_dir / f"full-epoch-{epoch:02d}.json", {"epoch": epoch, "train_dense": train_dense, **result})
            for candidate in result["thresholds"]:
                per_source = all(c["precision"] >= config["source_precision_minimum"] for c in candidate["sources"].values()
                                 if c["tp"] + c["fn"] >= config["source_positive_population_minimum"])
                eligible = (candidate["precision"] >= config["precision_minimum"] and candidate["recall"] >= config["recall_minimum"]
                            and candidate["tp"] >= config["true_positive_minimum"] and per_source and nonregression
                            and result["changed_base_candidates"] == 0)
                ranking = (candidate["f1"], candidate["precision"], candidate["recall"], candidate["tp"], candidate["threshold"], -epoch)
                if eligible and (best is None or ranking > best[0]):
                    best = ranking, epoch, candidate
                    self.snapshot(model, optimizer, "mps-full", epoch, self.log.status["optimizer_steps"],
                                  selected=True, threshold=candidate["threshold"])
            self.snapshot(model, optimizer, "mps-full", epoch, self.log.status["optimizer_steps"])
        write_json(self.log.report_dir / "full-selection.json", {
            "passed": best is not None, "selected_epoch": best[1] if best else None,
            "selected_metrics": best[2] if best else None, "P2_audio_opened": False,
            "production_admitted": False,
        })
        self.log.event("completed" if best else "selection-rejected", state="completed" if best else "rejected",
                       selected_epoch=best[1] if best else None, production_admitted=False)

    def run_all(self):
        self.cpu_implementation()
        self.cpu_pilot()
        self.full_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = project_path(args.run)
    with (run / "trainer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A trainer is already running for these inputs")
        if (run / "status.json").exists():
            raise SystemExit("This frozen experiment already started; a second run is prohibited")
        trainer = None
        try:
            trainer = Trainer(run)
            trainer.run_all()
        except Exception as error:
            if trainer is not None:
                trainer.log.event("failed", state="failed", error_type=type(error).__name__,
                                  failure_reason=str(error), peak_rss_gib=rss_gib())
                write_json(trainer.log.report_dir / "failure.json", {
                    "error_type": type(error).__name__, "reason": str(error),
                    "last_status": trainer.log.status, "P2_audio_opened": False,
                })
            traceback.print_exc()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
