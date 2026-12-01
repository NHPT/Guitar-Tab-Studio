"""Audit the finished paired study without fitting or opening evaluation audio."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import select
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1"
ARMS = ("budget", "budget_p1")


def confined(path: Path) -> Path:
    result = path.resolve()
    result.relative_to(ROOT)
    return result


def read(path: Path):
    return json.loads(confined(path).read_text())


def lines(path: Path):
    return [json.loads(line) for line in confined(path).read_text().splitlines() if line.strip()]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with confined(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def check(condition, message: str):
    if not condition:
        raise ValueError(message)


def value_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_scores(metric):
    tp, fp, fn = (metric[key] for key in ("tp", "fp", "fn"))
    check(all(isinstance(value, int) and value >= 0 for value in (tp, fp, fn)), "Invalid event counts")
    expected = {
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }
    for key, value in expected.items():
        check(math.isclose(metric[key], value, abs_tol=1e-12), f"Incorrect {key}")
    if "sources" in metric:
        for source in metric["sources"].values():
            verify_scores(source)
        for key in ("tp", "fp", "fn"):
            check(sum(source[key] for source in metric["sources"].values()) == metric[key],
                  f"Source totals differ: {key}")


def await_exit(pid: int):
    """Use a kernel process-exit notification; do not poll training output."""
    event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                          flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                          fflags=select.KQ_NOTE_EXIT)
    with select.kqueue() as queue:
        try:
            queue.control([event], 0, 0)
        except ProcessLookupError:
            return
        print(json.dumps({"event": "awaiting-training-exit", "output_polling": False}), flush=True)
        while not queue.control(None, 1, 60):
            pass


def audit():
    sys.path.insert(0, str(confined(ROOT / "services/worker")))
    from stringtrace_ml.pitch_completion_v2_inputs import verify_commitment

    spec = read(RUN / "commitment.json")
    source = confined(ROOT / spec["source_run"])
    _, recipe, tracks, examples, sampling = verify_commitment(source)
    for name, expected in spec["source_artifacts_sha256"].items():
        check(digest(source / name) == expected, f"Original artifact changed: {name}")
    check(digest(ROOT / "services/worker/stringtrace_ml/train_pitch_completion_v2_fit_transfer.py")
          == spec["implementation_sha256"], "Frozen study implementation changed")
    check(digest(ROOT / "pitch-completion-v2-fit-transfer-preregistration.md")
          == spec["preregistration_sha256"], "Preregistration changed")
    check(recipe == spec["numeric_recipe"], "Numeric recipe changed")
    if "resource_amendment" in spec:
        amendment = spec["resource_amendment"]
        check(digest(ROOT / amendment["document"]) == amendment["document_sha256"],
              "Resource amendment changed")
        check(digest(ROOT / "services/worker/stringtrace_ml/train_pitch_completion_v2_fit_transfer_resource.py")
              == amendment["implementation_sha256"], "Resource wrapper changed")
        check(digest(Path(__file__)) == amendment["auditor_sha256"], "Frozen auditor changed")
        for name, expected in amendment["parent_artifacts_sha256"].items():
            check(digest(ROOT / amendment["parent_run"] / name) == expected, "Preserved failure changed")
        check(spec["training_feature_cache_mib"] == 2048, "Amended cache budget differs")
    check(recipe["pitch_min"] == 40 and recipe["pitch_max"] == 88, "Unexpected pitch geometry")
    train, auxiliary, internal = (spec[key] for key in ("training_ids", "p1_auxiliary_ids", "internal_ids"))
    check(train == read(source / "reports/failure-diagnosis/plan.json")["subsets"]["pilot_training_audit"],
          "Completion training subset changed")
    check(internal == sampling["internal"], "Internal subset changed")
    check(len(train) == len(set(train)) == 1024, "Wrong completion training group count")
    check(len(auxiliary) == len(set(auxiliary)) == 256, "Wrong P1 window count")
    check(len(internal) == len(set(internal)) == 10580, "Wrong internal group count")
    check(sum(len(examples[i]["target_pitches"]) for i in train) == 642, "Wrong training target count")
    check(sum(len(examples[i]["target_pitches"]) for i in internal) == 370, "Wrong internal target count")
    check(not set(train + auxiliary) & set(internal), "Gradient/internal overlap")
    check(not set(train) & set(auxiliary), "Completion/P1 overlap")
    check(value_hash(train) == spec["training_ids_sha256"], "Training list digest changed")
    check(value_hash(auxiliary) == spec["auxiliary_ids_sha256"], "P1 list digest changed")
    check(all(examples[i]["role"] == "train" and examples[i]["completion_supervised"]
              and not examples[i]["auxiliary_only"] for i in train), "Forbidden completion gradient role")
    check(all(examples[i]["role"] == "train" and examples[i]["auxiliary_only"]
              and not examples[i]["completion_supervised"] and not examples[i]["target_pitches"]
              and not examples[i]["candidate_pitches"] for i in auxiliary), "P1 completion supervision present")
    views = {}
    for i in sampling["full_train"]:
        example = examples[i]
        if example["source"] == "Guitar-TECHS-P1-polyphonic" and example["auxiliary_only"]:
            views.setdefault(example["track_id"], []).append(i)
    selected = []
    for view in sorted(views):
        selected.extend(sorted(views[view], key=lambda i: value_hash([
            recipe["seed"], "fit-transfer-p1-window", view, examples[i]["onset"]]))[:4])
    check(len(views) == 64 and selected == auxiliary, "P1 selection rule differs")
    track_roles = {track["track_id"]: track["role"] for track in tracks}
    check(all(track_roles[examples[i]["track_id"]] == "train" for i in train + auxiliary),
          "Gradient track role differs")
    check(all(examples[i]["role"] == "internal" and track_roles[examples[i]["track_id"]] == "internal"
              for i in internal), "Internal track role differs")

    state = read(RUN / "status.json")
    check(state["state"] == "completed", f"Study did not complete: {state['state']}")
    result = read(RUN / "reports/result.json")
    frozen = read(RUN / "checkpoint-freeze.json")
    check(result["completed"], "Result is incomplete")
    epoch = result["epoch"]
    check(1 <= epoch <= spec["maximum_epochs"], "Invalid final epoch")
    steps = {arm: epoch * spec["updates_per_epoch_per_arm"] for arm in ARMS}
    check(result["optimizer_steps_per_arm"] == frozen["optimizer_steps_per_arm"]
          == state["optimizer_steps"] == steps, "Unequal or incorrect optimizer budgets")
    check(result["training_metrics"] == frozen["training_metrics"], "Post-freeze training metrics changed")
    check(result["threshold"] == spec["main_threshold"] == .5 and not result["threshold_selected"],
          "Threshold was selected or changed")
    check(result["original_artifacts_unchanged"], "Original preservation not recorded")
    for key in ("production_admitted", "P2_audio_opened", "protected_assets_opened", "GPU_training_started"):
        check(result[key] is False and state[key] is False, f"Unexpected authorization state: {key}")

    records = [read(RUN / f"reports/train-epoch-{number:02d}.json") for number in range(1, epoch + 1)]
    check([record["epoch"] for record in records] == list(range(1, epoch + 1)), "Epoch history differs")
    check(records[-1]["training_metrics"] == result["training_metrics"], "Final epoch differs")
    fitted = [all(record["training_metrics"][arm]["thresholds"]["0.5"]["f1"] >= spec["fit_f1_minimum"]
                  for arm in ARMS) for record in records]
    common_stops = [number + 1 for number in range(1, len(fitted)) if fitted[number - 1] and fitted[number]]
    if result["stop_reason"] == "common-training-fit":
        check(bool(common_stops) and common_stops[0] == epoch, "Common fit stopping rule differs")
    else:
        check(result["stop_reason"] == "maximum-epochs" and epoch == spec["maximum_epochs"]
              and not common_stops, "Maximum-epoch stopping rule differs")
    for record in records:
        for arm in ARMS:
            check(all(math.isfinite(value) for value in record["mean_losses"][arm].values()), "Nonfinite loss")
        check("p1_auxiliary" not in record["mean_losses"]["budget"], "Baseline received P1 loss")
        check("p1_auxiliary" in record["mean_losses"]["budget_p1"], "P1 loss absent")

    events = lines(RUN / "reports/training.jsonl")
    check([event["elapsed_seconds"] for event in events]
          == sorted(event["elapsed_seconds"] for event in events), "Event ordering differs")
    initial = [event for event in events if event["stage"] == "initialized"]
    check(len(initial) == 1 and initial[0]["same_initial_weights"], "Initial weights differ")
    first = [event for event in events if event["stage"] == "first-update"]
    check(Counter(event["arm"] for event in first) == Counter(ARMS), "First update count differs")
    check(all(math.isfinite(event["parameter_max_update"]) and event["parameter_max_update"] > 0
              and math.isfinite(event["gradient_norm"]) for event in first), "No finite parameter update")
    freeze_positions = [i for i, event in enumerate(events) if event["stage"] == "checkpoint-frozen"]
    check(len(freeze_positions) == 1, "Checkpoint freeze repeated or absent")
    freeze_position = freeze_positions[0]
    check([event["epoch"] for event in events if event["stage"] == "training-epoch-complete"]
          == list(range(1, epoch + 1)), "Training completion events differ")
    check(not any(event["stage"] == "internal-evaluation" for event in events[:freeze_position]),
          "Internal evaluation preceded checkpoint freeze")
    check(not any(event["stage"] in ("training", "training-epoch-complete", "first-update")
                  for event in events[freeze_position + 1:]), "Training occurred after checkpoint freeze")
    check([event["groups_completed"] for event in events if event["stage"] == "internal-evaluation"]
          == list(range(1024, 10581, 1024)), "Internal pass progress differs")
    check(sum(event["stage"] == "completed" for event in events) == 1, "Completion repeated")
    check(not any(event["stage"] == "failed" for event in events), "Failure event in completed study")

    import torch
    for arm in ARMS:
        path = RUN / f"{arm}-recovery.pt"
        expected = frozen["checkpoint_sha256"][arm]
        check(digest(path) == result["checkpoint_sha256"][arm] == expected, "Frozen checkpoint changed")
        checkpoint = torch.load(confined(path), map_location="cpu", weights_only=True)
        check(checkpoint["epoch"] == epoch and checkpoint["optimizer_steps"] == steps[arm],
              "Checkpoint epoch/budget differs")
        check(checkpoint["study_commitment_sha256"] == digest(RUN / "commitment.json"),
              "Checkpoint input commitment differs")
        check(checkpoint["numeric_recipe"] == recipe and checkpoint["arm"] == arm
              and not checkpoint["production_admitted"], "Checkpoint provenance differs")
        check(all(bool(torch.isfinite(value).all()) for value in checkpoint["model_state_dict"].values()),
              "Nonfinite checkpoint parameters")
        del checkpoint

    targets = lines(RUN / "reports/internal-targets.jsonl")
    expected_targets = {(arm, i, pitch) for arm in ARMS for i in internal
                        for pitch in examples[i]["target_pitches"]}
    identities = [(row["arm"], row["example_index"], row["target_pitch"]) for row in targets]
    check(len(identities) == len(set(identities)) == 740 and set(identities) == expected_targets,
          "Internal target rows are missing, duplicated or unexpected")
    for row in targets:
        check(row["source"] == examples[row["example_index"]]["source"], "Target source differs")
        check(0 <= row["predicted_count"] <= 6 and 1 <= row["absent_rank"] <= 49, "Invalid target attribution")
        check(all(math.isfinite(row[key]) and 0 <= row[key] <= 1
                  for key in ("p_count_zero", "raw_probability", "joint_probability")), "Invalid target probability")
        check(math.isclose(row["joint_probability"], row["raw_probability"] * (1 - row["p_count_zero"]),
                           abs_tol=1e-7), "Target joint probability differs")

    for role, count in (("training_metrics", 1024), ("internal_metrics", 10580)):
        for arm in ARMS:
            metric = result[role][arm]
            check(metric["groups"] == count and metric["changed_base_candidates"] == 0,
                  "Group count or base candidates changed")
            for threshold in recipe["thresholds"]:
                verify_scores(metric["thresholds"][str(threshold)])
            for dense in metric["attribution"]["dense"].values():
                verify_scores(dense)
    attribution = {}
    for arm in ARMS:
        rows = [row for row in targets if row["arm"] == arm]
        attribution[arm] = {}
        for threshold in recipe["thresholds"]:
            counts = Counter()
            source_counts = Counter()
            for row in rows:
                if row["predicted_count"] == 0:
                    stage = "count_zero"
                elif row["absent_rank"] > row["predicted_count"]:
                    stage = "rank"
                elif row["joint_probability"] < threshold:
                    stage = "threshold"
                else:
                    stage = "recovered"
                    source_counts[row["source"]] += 1
                counts[stage] += 1
            threshold_metric = result["internal_metrics"][arm]["thresholds"][str(threshold)]
            check(counts["recovered"] == threshold_metric["tp"]
                  and 370 - counts["recovered"] == threshold_metric["fn"], "Target recovery counts differ")
            for source_name, source_metric in threshold_metric["sources"].items():
                check(source_counts[source_name] == source_metric["tp"], "Source recovery count differs")
            attribution[arm][str(threshold)] = {key: counts[key] for key in (
                "count_zero", "rank", "threshold", "recovered")}

    for path in RUN.iterdir():
        check(not path.name.endswith(".writing"), "Unfinished checkpoint write")
    cache = RUN / "diagnostic-features"
    if cache.exists():
        check(not any(cache.iterdir()), "Unexpected disk features")
        cache.rmdir()
    return {
        "kind": "pitch-completion-v2-fit-transfer-independent-artifact-audit",
        "passed": True, "commitment_sha256": digest(RUN / "commitment.json"),
        "original_artifacts_unchanged": True, "same_initial_parameters": True,
        "equal_optimizer_steps": steps, "epoch": epoch,
        "training_gradient_internal_overlap": 0,
        "p1_auxiliary_views": 64, "p1_completion_supervision": False,
        "internal_target_rows": 740, "internal_evaluation_after_checkpoint_freeze": True,
        "internal_target_counts_recomputed": True, "threshold_selection": False,
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "target_attribution": attribution,
        "production_admitted": False, "P2_audio_opened": False,
        "protected_assets_opened": False, "audio_loaded_by_auditor": False,
        "temporary_cache_cleanup": "No disk features or unfinished snapshot writes; empty feature directory removed if present",
    }


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on-training-exit", action="store_true")
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    RUN = confined(args.run if args.run.is_absolute() else ROOT / args.run)
    if args.on_training_exit:
        await_exit(read(RUN / "status.json")["pid"])
    destination = confined(RUN / "reports/execution-audit.json")
    try:
        result = audit()
    except Exception as error:
        destination.write_text(json.dumps({"passed": False, "failure_type": type(error).__name__,
                                           "error": str(error)}, ensure_ascii=False, indent=2) + "\n")
        raise
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
