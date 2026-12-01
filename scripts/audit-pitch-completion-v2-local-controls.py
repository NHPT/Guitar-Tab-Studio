#!/usr/bin/env python3
"""Complete-label activity control at the already frozen local window."""
# ruff: noqa: E402 -- import project packages after establishing their path
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.pitch_completion_v2_model import dense_targets
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"


def activity_labels(track, onset, offsets):
    """Manual activity union; a sustained reference is a positive, not an extra attack."""
    at = onset + offsets
    valid = (at >= 0) & (at < track["duration"])
    for interval in track["excluded_ranges"]:
        start, end = (interval["start"], interval["end"]) if isinstance(interval, dict) else interval
        valid &= ~((at >= start) & (at < end))
    mask = np.broadcast_to(valid[:, None], (len(at), 49)).copy()
    for start, end in track["unknown_string_intervals"]:
        mask[(at >= start) & (at < end)] = False
    labels = np.zeros((len(at), 49), dtype=bool)
    for event in track["events"]:
        if event["sounding_pitch"] is None or not event["positive_label_valid"]:
            continue
        if any((r["start"] <= event["onset"] < r["end"]) if isinstance(r, dict)
               else r[0] <= event["onset"] < r[1] for r in track["excluded_ranges"]):
            continue
        active = (at >= event["onset"]) & (at < event["offset"]) & valid
        if 40 <= event["sounding_pitch"] <= 88:
            labels[active, event["sounding_pitch"] - 40] = True
    return labels, mask


def main():
    destination = RUN / "local-activity-controls.json"
    if destination.exists():
        raise FileExistsError("Preserve supplementary control")
    contract, recipe, tracks, examples, _ = verify_sounding_contract(RUN)
    verification = json.loads((RUN / "verification.json").read_text())
    assert verification["passed"]
    source_sha = digests(HEAD / "groups.jsonl")["sha256"]
    plan = {
        "supplementary_complete_label_control": True, "post_primary_scoring": True,
        "source_groups_sha256": source_sha, "contract_sha256": digests(RUN / "contract.json")["sha256"],
        "script_sha256": digests(Path(__file__).resolve())["sha256"], "window": [0, .16],
        "threshold": .5, "label": "any activity in the four original frames",
        "negative_mask": "all four original frames have complete labels",
        "audio_or_model_loaded": False, "independent_validation_claimed": False,
    }
    write_json(RUN / "local-activity-control-plan.json", plan)
    tracks = {t["track_id"]: t for t in tracks}
    input_frames = round(recipe["window_seconds"] * recipe["sample_rate"]) // recipe["hop"] + 1
    output_frames = (input_frames + 7) // 8
    times = np.arange(output_frames) * recipe["hop"] / recipe["sample_rate"] * 8
    relative = times - recipe["pre_onset_seconds"]
    frames = np.where((relative >= 0) & (relative < .16))[0]
    assert frames.tolist() == [14, 15, 16, 17]
    checked = {}
    stats = defaultdict(lambda: dict(groups=0, excluded_groups=0, eligible_pitch_cells=0,
                                    positives=0, negatives=0, tp=0, fp=0, fn=0, tn=0))
    with (HEAD / "groups.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["index"]
            example = examples[i]
            track = tracks[example["track_id"]]
            if track["label_policy"] != "complete" or not example["completion_supervised"]:
                continue
            if i not in checked:
                expected, valid = activity_labels(track, example["onset"], relative[frames])
                actual = dense_targets(track, example["onset"], times, recipe)
                assert np.array_equal(expected, actual["dense_pitch"][frames].numpy().astype(bool))
                assert np.array_equal(valid, actual["pitch_mask"][frames].numpy())
                checked[i] = (expected.any(0), valid.all(0))
            truth, mask = checked[i]
            mask = mask.copy()
            for pitch in example["candidate_pitches"]:
                if 40 <= pitch <= 88:
                    mask[pitch - 40] = False
            prediction = np.asarray(row["dense_local"]) >= .5
            for label in ("all", row["source"]):
                value = stats[(row["subset"], row["arm"], label)]
                if not mask.any():
                    value["excluded_groups"] += 1
                    continue
                value["groups"] += 1
                value["eligible_pitch_cells"] += int(mask.sum())
                value["positives"] += int((truth & mask).sum())
                value["negatives"] += int((~truth & mask).sum())
                value["tp"] += int((prediction & truth & mask).sum())
                value["fp"] += int((prediction & ~truth & mask).sum())
                value["fn"] += int((~prediction & truth & mask).sum())
                value["tn"] += int((~prediction & ~truth & mask).sum())
    result = {"plan_sha256": digests(RUN / "local-activity-control-plan.json")["sha256"],
              "frames": frames.tolist(), "relative_frame_seconds": relative[frames].tolist(),
              "unique_complete_groups_tensor_checked": len(checked), "subsets": {}}
    for (subset, arm, source), value in stats.items():
        tp, fp, fn, tn = (value[k] for k in ("tp", "fp", "fn", "tn"))
        assert tp + fp + fn + tn == value["eligible_pitch_cells"]
        value.update(precision=tp / (tp + fp) if tp + fp else None,
                     recall=tp / (tp + fn) if tp + fn else None,
                     f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                     false_positive_rate=fp / (fp + tn) if fp + tn else None)
        result["subsets"].setdefault(subset, {}).setdefault(arm, {})[source] = value
    assert digests(HEAD / "groups.jsonl")["sha256"] == source_sha
    assert digests(RUN / "contract.json")["sha256"] == plan["contract_sha256"]
    write_json(destination, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
