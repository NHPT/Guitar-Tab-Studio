#!/usr/bin/env python3
"""Frozen, inference-only attribution for existing pitch-completion v2 snapshots."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))

from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment

SEED = 20261125
REPORT = Path("reports/failure-diagnosis")
MODEL_SUBSETS = {
    "pilot": ["internal_control", "pilot_training_audit", "original_diagnostic"],
    "diagnostic": ["internal_control", "original_diagnostic"],
}


def read(path: Path):
    return json.loads(project_path(path).read_text())


def ordered(ids: list[int], label: str) -> list[int]:
    return sorted(ids, key=lambda i: hashlib.sha256(
        json.dumps([SEED, label, i], separators=(",", ":")).encode()
    ).hexdigest())


def controls(ids: list[int], examples: list[dict], size: int, label: str) -> list[int]:
    positive = [i for i in ids if examples[i]["completion_supervised"] and examples[i]["target_pitches"]]
    negative = [i for i in ids if examples[i]["completion_supervised"] and not examples[i]["target_pitches"]]
    if len(positive) < size or len(negative) < size:
        raise ValueError("Insufficient examples for the fixed balanced audit")
    return ordered(positive, label + "-positive")[:size] + ordered(negative, label + "-negative")[:size]


def metadata(ids: list[int], examples: list[dict]) -> dict:
    return {
        "groups": len(ids),
        "positive_groups": sum(bool(examples[i]["target_pitches"]) for i in ids),
        "targets": sum(len(examples[i]["target_pitches"]) for i in ids),
        "sources": dict(Counter(examples[i]["source"] for i in ids)),
        "candidate_counts": dict(Counter(len(examples[i]["candidate_pitches"]) for i in ids)),
        "target_counts": dict(Counter(len(examples[i]["target_pitches"]) for i in ids)),
        "target_pitches": dict(Counter(p for i in ids for p in examples[i]["target_pitches"])),
    }


def originals(run: Path) -> dict:
    paths = ["commitment.json", "recipe.json", "sampling.json", "status.json",
             "reports/cpu-implementation-gate.json", "reports/cpu-quality-gate.json",
             "reports/training.jsonl", "recovery/cpu-pilot.pt", "recovery/cpu-diagnostic.pt"]
    return {name: digests(run / name)["sha256"] for name in paths}


def freeze(run: Path) -> None:
    commitment, recipe, tracks, examples, sampling = verify_commitment(run)
    directory = project_path(run / REPORT)
    plan_path = directory / "plan.json"
    if plan_path.exists():
        raise FileExistsError("Diagnostic scope is already frozen; do not replace it")
    positives = [i for i in sampling["internal"] if examples[i]["target_pitches"]]
    if len(positives) != 370 or sum(len(examples[i]["target_pitches"]) for i in positives) != 370:
        raise ValueError("Unexpected original internal positive population")
    negatives = [i for i in sampling["internal"] if
                 examples[i]["completion_supervised"] and not examples[i]["target_pitches"]]
    subsets = {
        "internal_control": positives + ordered(negatives, "internal-negative-control")[:370],
        "pilot_training_audit": controls(sampling["pilot"], examples, 512, "pilot-audit"),
        "original_diagnostic": sampling["diagnostic"],
    }
    ablation = controls(sampling["internal"], examples, 32, "silence-ablation")
    all_ids = set().union(*map(set, subsets.values()), set(ablation))
    if any(not examples[i]["completion_supervised"] or examples[i]["auxiliary_only"] for i in all_ids):
        raise ValueError("Diagnostic contains an ineligible completion example")
    if any(set(examples[i]["target_pitches"]) & set(examples[i]["candidate_pitches"]) for i in all_ids):
        raise ValueError("Target is present in the candidate mask")
    plan = {
        "kind": "pitch-completion-v2-inference-only-failure-diagnosis",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": SEED, "optimizer_steps_authorized": 0, "device": "cpu",
        "threads": recipe["cpu"]["threads"], "batch_size": recipe["optimization"]["batch_size"],
        "script_sha256": digests(Path(__file__))["sha256"],
        "original_artifacts_sha256": originals(run),
        "frozen_code_sha256": commitment["code_sha256"],
        "thresholds": recipe["thresholds"],
        "subsets": subsets, "model_subsets": MODEL_SUBSETS,
        "silence_ablation_ids": ablation,
        "subset_metadata": {k: metadata(v, examples) for k, v in subsets.items()},
        "population_metadata": {k: metadata(sampling[k], examples) for k in ("diagnostic", "pilot", "internal")},
        "hypotheses": {
            "H1": "Actual target tensors, eligibility masks or counting hide positive targets.",
            "H2": "Zero predicted missing cardinality suppresses positive groups.",
            "H3": "Target pitch rank and joint probability suppress additions.",
            "H4": "Pilot fitting and/or source transfer fails despite diagnostic overfitting.",
        },
        "counterfactuals": ["remove_threshold_only", "oracle_count", "remove_count_limit",
                            "remove_count_head", "raw_probability_only"],
        "counterfactuals_are_attribution_only": True,
        "threshold_selection_authorized": False,
        "P2_audio_opened": False, "protected_assets_opened": False,
        "production_admitted": False,
    }
    write_json(plan_path, plan)
    print(json.dumps({"phase": "scope-frozen", "subsets": plan["subset_metadata"]}), flush=True)


def distribution(values: list[float]) -> dict:
    import numpy as np
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=np.float64)
    return {"n": len(values), "mean": float(array.mean()), **{
        label: float(np.quantile(array, q)) for label, q in
        (("min", 0), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1))
    }}


def metric(predicted, target, eligible) -> dict:
    return {
        "tp": int((predicted & target & eligible).sum()),
        "fp": int((predicted & ~target & eligible).sum()),
        "fn": int((~predicted & target & eligible).sum()),
    }


def summarize(rows: list[dict], thresholds: list[float]) -> dict:
    import numpy as np
    raw = np.asarray([r["completion_probability"] for r in rows])
    count_prob = np.asarray([r["cardinality_probability"] for r in rows])
    counts = count_prob.argmax(axis=1)
    present = np.zeros_like(raw, dtype=bool)
    target = np.zeros_like(raw, dtype=bool)
    for local, row in enumerate(rows):
        present[local, np.asarray(row["candidate_pitches"], dtype=int) - 40] = True
        target[local, np.asarray(row["target_pitches"], dtype=int) - 40] = True
    joint = raw * (1 - count_prob[:, :1])
    ranked_joint = np.where(present, -1, joint)
    order = np.argsort(-ranked_joint, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(49), order.shape), axis=1)
    eligible = ~present
    true_count = target.sum(axis=1)
    positives = true_count > 0
    target_count = np.broadcast_to(counts[:, None], target.shape)[target]
    target_ranks = ranks[target]
    target_probability = joint[target]
    result = {
        "groups": len(rows), "positive_groups": int(positives.sum()), "targets": int(target.sum()),
        "actual_tensor_audit": {
            "targets_equal_manifest": all(r["tensor_targets_equal_manifest"] for r in rows),
            "all_completion_weights_one": all(r["completion_weight"] == 1 for r in rows),
            "target_candidate_overlap": int((target & present).sum()),
        },
        "predicted_count_positive": dict(Counter(map(int, counts[positives]))),
        "predicted_count_negative": dict(Counter(map(int, counts[~positives]))),
        "positive_group_p0": distribution(count_prob[positives, 0].tolist()),
        "target_raw_probability": distribution(raw[target].tolist()),
        "target_joint_probability": distribution(target_probability.tolist()),
        "target_absent_rank_one_based": distribution((target_ranks + 1).tolist()),
        "target_rank_top1": int((target_ranks == 0).sum()),
        "target_rank_top3": int((target_ranks < 3).sum()),
        "target_rank_within_predicted_count": int((target_ranks < target_count).sum()),
        "cardinality_accuracy": float((counts == true_count).mean()),
        "thresholds": {}, "dense": {},
    }
    for name in ("pitch", "onset"):
        counts_dense = {k: sum(r["dense"][name][k] for r in rows) for k in ("tp", "fp", "fn")}
        result["dense"][name] = scores(counts_dense)
    for threshold in thresholds:
        predicted = (ranks < counts[:, None]) & (joint >= threshold) & eligible
        sources = {}
        for source in sorted({r["source"] for r in rows}):
            locations = np.asarray([r["source"] == source for r in rows])
            sources[source] = scores(metric(predicted[locations], target[locations], eligible[locations]))
        result["thresholds"][str(threshold)] = {
            **scores(metric(predicted, target, eligible)), "sources": sources,
            "sequential_target_rejections": {
                "count_zero": int((target_count == 0).sum()),
                "rank_outside_nonzero_count": int(((target_count > 0) & (target_ranks >= target_count)).sum()),
                "threshold_after_count_and_rank": int(((target_ranks < target_count) & (target_probability < threshold)).sum()),
                "recovered": int(((target_ranks < target_count) & (target_probability >= threshold)).sum()),
            },
            "joint_probability_pass_ignoring_count": int((target_probability >= threshold).sum()),
            "raw_probability_pass": int((raw[target] >= threshold).sum()),
            "attribution_counterfactuals": {
                "remove_threshold_only": metric((ranks < counts[:, None]) & eligible, target, eligible),
                "oracle_count": metric((ranks < true_count[:, None]) & (joint >= threshold) & eligible, target, eligible),
                "remove_count_limit": metric((joint >= threshold) & eligible, target, eligible),
                "remove_count_head": metric((ranks < true_count[:, None]) & (raw >= threshold) & eligible, target, eligible),
                "raw_probability_only": metric((raw >= threshold) & eligible, target, eligible),
            },
        }
    return result


def scores(counts: dict) -> dict:
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def infer(run: Path) -> None:
    import torch
    from stringtrace_ml.pitch_completion_v2_model import V2Dataset, V2Model, decode_masks
    directory = project_path(run / REPORT)
    plan = read(directory / "plan.json")
    if (directory / "summary.json").exists() or (directory / "predictions.jsonl").exists():
        raise FileExistsError("Diagnostic inference already exists; preserve its evidence")
    if digests(Path(__file__))["sha256"] != plan["script_sha256"] or originals(run) != plan["original_artifacts_sha256"]:
        raise ValueError("Diagnostic script or frozen original artifacts changed")
    _, recipe, tracks, examples, _ = verify_commitment(run)
    torch.set_num_threads(plan["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    dataset = V2Dataset(tracks, examples, recipe, run, diagnostic_ids=[])
    models, snapshots = {}, {}
    for name, stage in (("pilot", "cpu-pilot"), ("diagnostic", "cpu-diagnostic")):
        checkpoint = torch.load(project_path(run / f"recovery/{stage}.pt"), map_location="cpu", weights_only=True)
        if checkpoint["stage"] != stage or checkpoint["recipe"] != recipe:
            raise ValueError("Unexpected snapshot stage or recipe")
        if checkpoint["input_commitment_sha256"] != plan["original_artifacts_sha256"]["commitment.json"]:
            raise ValueError("Snapshot input commitment differs from the diagnostic plan")
        if checkpoint["production_admitted"]:
            raise ValueError("Unexpected production snapshot")
        model = V2Model(recipe, reduced=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        models[name] = model
        snapshots[name] = {key: checkpoint[key] for key in ("stage", "epoch", "optimizer_steps", "production_admitted")}
        del checkpoint
    saved = {name: {} for name in models}
    oracle = {str(t): {"tp": 0, "fp": 0, "fn": 0} for t in plan["thresholds"]}
    begun = time.monotonic()
    with (directory / "predictions.jsonl").open("x") as stream, torch.inference_mode():
        for subset, ids in plan["subsets"].items():
            active = [name for name in models if subset in plan["model_subsets"][name]]
            for name in active:
                saved[name][subset] = []
            for start in range(0, len(ids), plan["batch_size"]):
                indexes = ids[start:start + plan["batch_size"]]
                batch = dataset.batch(indexes, "cpu")
                target, present = batch["target"].bool(), batch["candidate_mask"].bool()
                eligible = ~present & batch["completion_weight"].bool()[:, None]
                if subset == "internal_control":
                    known = {"completion": torch.where(target, 20., -20.),
                             "cardinality": torch.full((len(indexes), 7), -20.)}
                    known["cardinality"].scatter_(1, batch["cardinality"][:, None], 20.)
                    for threshold in plan["thresholds"]:
                        predicted, _ = decode_masks(known, batch["candidate_mask"], threshold)
                        counts = metric(predicted, target, eligible)
                        for key in counts:
                            oracle[str(threshold)][key] += counts[key]
                for name in active:
                    output = models[name](batch["features"], batch["candidate_mask"])
                    raw = output["completion"].sigmoid()
                    card = output["cardinality"].softmax(-1)
                    predictions = {str(t): decode_masks(output, batch["candidate_mask"], t)[0] for t in plan["thresholds"]}
                    for local, index in enumerate(indexes):
                        example = examples[index]
                        real_targets = (target[local].nonzero().flatten() + 40).tolist()
                        row = {
                            "model": name, "subset": subset, "example_index": index, "source": example["source"],
                            "onset": example["onset"], "candidate_pitches": example["candidate_pitches"],
                            "target_pitches": example["target_pitches"],
                            "tensor_targets_equal_manifest": real_targets == example["target_pitches"],
                            "completion_weight": float(batch["completion_weight"][local]),
                            "completion_probability": raw[local].tolist(),
                            "cardinality_probability": card[local].tolist(),
                            "predicted_count": int(card[local].argmax()),
                            "decoded_pitches": {t: (p[local].nonzero().flatten() + 40).tolist() for t, p in predictions.items()},
                            "dense": {},
                        }
                        for dense_name in ("pitch", "onset"):
                            dense_target = batch["dense_" + dense_name][local].bool()
                            dense_mask = batch[dense_name + "_mask"][local].bool()
                            dense_pred = output[dense_name][local].sigmoid() >= .5
                            row["dense"][dense_name] = metric(dense_pred, dense_target, dense_mask)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        saved[name][subset].append(row)
                if start % (8 * plan["batch_size"]) == 0 or start + len(indexes) == len(ids):
                    stream.flush()
                    print(json.dumps({"phase": "inference", "subset": subset, "groups_completed": start + len(indexes),
                                      "groups_total": len(ids), "seconds": round(time.monotonic() - begun, 1)}), flush=True)
    summary = {
        "kind": plan["kind"], "plan_sha256": digests(directory / "plan.json")["sha256"],
        "optimizer_steps_executed": 0, "snapshots": snapshots, "results": {},
        "oracle_tensor_decoder": oracle, "silence_ablation": {},
        "counterfactuals_are_attribution_only": True, "threshold_selected": None,
        "P2_audio_opened": False, "protected_assets_opened": False, "production_admitted": False,
    }
    for name, subsets in saved.items():
        summary["results"][name] = {subset: summarize(rows, plan["thresholds"]) for subset, rows in subsets.items()}
        # Confirm that the independent aggregation exactly matches the actual frozen decoder.
        for subset, rows in subsets.items():
            for threshold in plan["thresholds"]:
                aggregate = Counter()
                for row in rows:
                    predicted = set(row["decoded_pitches"][str(threshold)])
                    target = set(row["target_pitches"])
                    aggregate.update(tp=len(predicted & target), fp=len(predicted - target), fn=len(target - predicted))
                if any(aggregate[k] != summary["results"][name][subset]["thresholds"][str(threshold)][k] for k in ("tp", "fp", "fn")):
                    raise ValueError("Independent aggregate differs from the frozen decoder")
    with torch.inference_mode():
        ablation_rows = []
        for start in range(0, len(plan["silence_ablation_ids"]), plan["batch_size"]):
            indexes = plan["silence_ablation_ids"][start:start + plan["batch_size"]]
            batch = dataset.batch(indexes, "cpu")
            for name, model in models.items():
                real = model(batch["features"], batch["candidate_mask"])
                silent = model(torch.zeros_like(batch["features"]), batch["candidate_mask"])
                real_raw, silent_raw = real["completion"].sigmoid(), silent["completion"].sigmoid()
                real_card, silent_card = real["cardinality"].softmax(-1), silent["cardinality"].softmax(-1)
                real_top = real_raw.masked_fill(batch["candidate_mask"].bool(), -1).argmax(-1)
                silent_top = silent_raw.masked_fill(batch["candidate_mask"].bool(), -1).argmax(-1)
                for local, index in enumerate(indexes):
                    target_positions = batch["target"][local].bool()
                    ablation_rows.append({
                        "model": name, "example_index": index, "positive": bool(target_positions.any()),
                        "completion_probability_mean_absolute_change": float((real_raw[local] - silent_raw[local]).abs().mean()),
                        "cardinality_probability_mean_absolute_change": float((real_card[local] - silent_card[local]).abs().mean()),
                        "count_changed": bool(real_card[local].argmax() != silent_card[local].argmax()),
                        "top1_pitch_changed": bool(real_top[local] != silent_top[local]),
                        "real_target_probability": real_raw[local][target_positions].tolist(),
                        "silent_target_probability": silent_raw[local][target_positions].tolist(),
                    })
        write_json(directory / "silence-ablation.json", ablation_rows)
        for name in models:
            rows = [r for r in ablation_rows if r["model"] == name]
            summary["silence_ablation"][name] = {
                "groups": len(rows), "positive_groups": sum(r["positive"] for r in rows),
                "count_changed": sum(r["count_changed"] for r in rows),
                "top1_pitch_changed": sum(r["top1_pitch_changed"] for r in rows),
                "completion_probability_mean_absolute_change": distribution([r["completion_probability_mean_absolute_change"] for r in rows]),
                "cardinality_probability_mean_absolute_change": distribution([r["cardinality_probability_mean_absolute_change"] for r in rows]),
                "real_target_probability": distribution([p for r in rows for p in r["real_target_probability"]]),
                "silent_target_probability": distribution([p for r in rows for p in r["silent_target_probability"]]),
                "interpretation_limit": "Zero-feature intervention is out of distribution; sensitivity does not prove usable pitch recognition.",
            }
    _, _, _, _, _ = verify_commitment(run)
    if originals(run) != plan["original_artifacts_sha256"]:
        raise ValueError("An original training artifact changed during inference")
    summary["original_artifacts_unchanged"] = True
    summary["verified_audio_tracks"] = len(dataset.verified)
    summary["predictions_sha256"] = digests(directory / "predictions.jsonl")["sha256"]
    summary["seconds"] = round(time.monotonic() - begun, 3)
    # Empty directory is the sole dataset side effect; no feature files are written.
    if dataset.feature_directory.exists() and not any(dataset.feature_directory.iterdir()):
        dataset.feature_directory.rmdir()
        summary["empty_diagnostic_feature_directory_removed"] = True
    else:
        summary["empty_diagnostic_feature_directory_removed"] = False
    write_json(directory / "summary.json", summary)
    print(json.dumps({"phase": "complete", "seconds": summary["seconds"],
                      "original_artifacts_unchanged": True,
                      "oracle_tensor_decoder": oracle}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("freeze", "infer"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = project_path(args.run)
    freeze(run) if args.phase == "freeze" else infer(run)


if __name__ == "__main__":
    main()
