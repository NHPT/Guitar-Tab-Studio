#!/usr/bin/env python3
"""Freeze, correct and re-score v2 sounding labels; no training or model inference."""
# ruff: noqa: E402 -- project-local script imports after establishing its package path
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment, write_lines
from stringtrace_ml.pitch_completion_v2_sounding import (
    NODE_INTERVALS, SEMANTICS, corrected_track, natural_scope, sounding_examples,
    verify_sounding_contract,
)

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
PAIR = ROOT / "apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1"
DOC = ROOT / "pitch-completion-v2-sounding-preregistration.md"
AMENDMENT = ROOT / "pitch-completion-v2-sounding-r2-amendment.md"
CODE = [
    Path(__file__).resolve(),
    ROOT / "services/worker/stringtrace_ml/pitch_completion_v2_sounding.py",
    ROOT / "services/worker/test_pitch_completion_v2_sounding.py",
    ROOT / "scripts/verify-pitch-completion-v2-sounding.py",
]
FIXED = ("example_id", "track_id", "source", "role", "onset", "candidate_indexes",
         "candidate_pitches", "candidate_duration", "auxiliary_only")
SCORES = ("raw", "dense_local", "dense_nearest", "dense_context", "onset_local")


def read(path):
    return json.loads(project_path(path).read_text())


def artifact_hashes():
    old = read(ROOT / DEFAULT_RUN / "commitment.json")
    paths = [ROOT / DEFAULT_RUN / name for name in (*old["files"], "commitment.json")]
    paths.extend(ROOT / name for name in old["code_sha256"])
    paths.extend([HEAD / name for name in ("plan.json", "groups.jsonl", "verification.json")])
    paths.extend([PAIR / name for name in ("commitment.json", "checkpoint-freeze.json",
                                         "budget-recovery.pt", "budget_p1-recovery.pt")])
    paths.extend([DOC, AMENDMENT, *CODE])
    return {str(p.relative_to(ROOT)): digests(p)["sha256"] for p in paths}


def freeze():
    if RUN.exists():
        raise FileExistsError("Preserve existing sounding audit")
    _, recipe, tracks, examples, _ = verify_commitment(ROOT / DEFAULT_RUN)
    previous = read(HEAD / "plan.json")
    verification = read(HEAD / "verification.json")
    assert verification["passed"]
    assert digests(HEAD / "groups.jsonl")["sha256"] == verification["output_sha256"]["groups.jsonl"]
    for path, expected in previous["artifact_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected
    checkpoint = read(PAIR / "checkpoint-freeze.json")
    assert checkpoint["epoch"] == 40 and previous["threshold"] == .5
    assert checkpoint["optimizer_steps_per_arm"] == {"budget": 5120, "budget_p1": 5120}
    for arm, expected in checkpoint["checkpoint_sha256"].items():
        assert digests(PAIR / f"{arm}-recovery.pt")["sha256"] == expected
    scope = [t for t in tracks if natural_scope(t)]
    assert len(scope) == 54 and sum(len(t["events"]) for t in scope) == 432
    assert len(tracks) == 793 and len(examples) == 92512
    RUN.mkdir(parents=True)
    plan = {
        "kind": SEMANTICS, "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts_sha256": artifact_hashes(), "recipe": recipe,
        "natural_track_ids": [t["track_id"] for t in scope],
        "natural_events": 432, "subsets": previous["subsets"],
        "spectrum_window": [.08, .28], "band_cents": 35,
        "support": {"minimum_rms": 1e-5, "minimum_band_amplitude": .01,
                    "strongest_pitch_matches_or_different_label_advantage_db": 6},
        "local_window": [0, .16], "threshold": .5,
        "reuse_predictions": True, "model_inference": False, "training": False,
        "checkpoint_selection": False, "threshold_selection": False,
        "P2_audio_opened": False, "protected_assets_opened": False,
        "independent_validation": False, "production_admitted": False,
    }
    write_json(RUN / "plan.json", plan)
    print(json.dumps({"frozen": True, "natural_tracks": len(scope), "events": 432}))


def verify_plan():
    plan = read(RUN / "plan.json")
    assert plan["artifacts_sha256"] == artifact_hashes(), "Registered inputs or implementation changed"
    return plan


def spectrum(track, event, sf, np):
    path = project_path(ROOT / track["audio"])
    info = sf.info(path)
    start = round((event["onset"] + .08) * info.samplerate)
    frames = min(round(.2 * info.samplerate), info.frames - start)
    if frames <= 0:
        raise ValueError("Spectral audit window is empty")
    values, rate = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    assert len(values) == frames and rate == info.samplerate
    mono = values.mean(1)
    nfft = max(32768, 2 ** int(np.ceil(np.log2(len(mono)))))
    amplitude = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=nfft))
    frequencies = np.fft.rfftfreq(nfft, 1 / rate)
    theoretical = track["tuning"][event["string"] - 1] + NODE_INTERVALS[event["fret"]]
    bands = {}
    for name, pitch in (("old", event["pitch"]), ("theoretical", theoretical)):
        hz = 440 * 2 ** ((pitch - 69) / 12)
        locations = np.flatnonzero((frequencies >= hz * 2 ** (-35 / 1200)) &
                                   (frequencies <= hz * 2 ** (35 / 1200)))
        assert len(locations)
        at = locations[amplitude[locations].argmax()]
        bands[name] = {"peak_hz": float(frequencies[at]), "amplitude": float(amplitude[at]),
                       "cents_from_pitch": float(1200 * np.log2(frequencies[at] / hz))}
    locations = np.flatnonzero((frequencies >= 70) & (frequencies <= 2000))
    at = locations[amplitude[locations].argmax()]
    strongest = int(round(69 + 12 * np.log2(frequencies[at] / 440)))
    advantage = float(20 * np.log10(max(bands["theoretical"]["amplitude"], 1e-12) /
                                   max(bands["old"]["amplitude"], 1e-12)))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    supported = rms >= 1e-5 and bands["theoretical"]["amplitude"] >= .01 and (
        strongest == theoretical or event["pitch"] != theoretical and advantage >= 6)
    return {"theoretical_sounding_pitch": theoretical, "supported": bool(supported),
            "bands": bands, "theoretical_to_old_db": advantage, "rms": rms,
            "strongest_rounded_pitch": strongest, "strongest_peak_hz": float(frequencies[at]),
            "samples": len(mono), "sample_rate": rate}


def transition_summary(old, new):
    result = {}
    for role in ("train", "internal"):
        ids = [i for i, e in enumerate(old) if e["role"] == role]
        o = {(i, p) for i in ids if old[i]["completion_supervised"] for p in old[i]["target_pitches"]}
        n = {(i, p) for i in ids if new[i]["completion_supervised"] for p in new[i]["target_pitches"]}
        result[role] = {
            "old_targets": len(o), "new_targets": len(n), "retained_targets": len(o & n),
            "removed_targets": len(o - n), "added_targets": len(n - o),
            "old_positive_groups": sum(bool(old[i]["target_pitches"]) and old[i]["completion_supervised"] for i in ids),
            "new_positive_groups": sum(bool(new[i]["target_pitches"]) and new[i]["completion_supervised"] for i in ids),
            "new_targets_from_old_empty_groups": sum(not old[i]["target_pitches"] for i, _ in n - o),
            "new_targets_from_old_positive_groups": sum(bool(old[i]["target_pitches"]) for i, _ in n - o),
            "changed_groups": sum(old[i] != new[i] for i in ids),
            "lost_supervision": sum(old[i]["completion_supervised"] and not new[i]["completion_supervised"] for i in ids),
            "gained_supervision": sum(not old[i]["completion_supervised"] and new[i]["completion_supervised"] for i in ids),
        }
    return result


def correct():
    started = time.monotonic()
    plan = verify_plan()
    if (RUN / "contract.json").exists():
        raise FileExistsError("Preserve existing corrected contract")
    import numpy as np
    import soundfile as sf
    _, recipe, tracks, examples, sampling = verify_commitment(ROOT / DEFAULT_RUN)
    corrected, ledger = [], []
    for track in tracks:
        evidence = {}
        if natural_scope(track):
            assert track["track_id"] in plan["natural_track_ids"]
            assert digests(ROOT / track["audio"])["sha256"] == track["audio_sha256"]
            evidence = {i: spectrum(track, event, sf, np) for i, event in enumerate(track["events"])}
        updated = corrected_track(track, evidence)
        corrected.append(updated)
        for i, event in enumerate(track["events"]):
            if natural_scope(track) or "harmonic" in event.get("technique", ""):
                new = updated["events"][i]
                ledger.append({
                    "track_id": track["track_id"], "event_index": i, "source": track["source"],
                    "role": track["role"], "string": event["string"], "fret": event["fret"],
                    "onset": event["onset"], "offset": event["offset"], "old_pitch": event["pitch"],
                    "sounding_pitch": new["sounding_pitch"], "pitch_semantics": new["pitch_semantics"],
                    "pitch_changed": new["sounding_pitch"] is not None and new["pitch"] != event["pitch"],
                    "evidence": evidence.get(i), "audio_sha256": track["audio_sha256"],
                })
    by_track = defaultdict(list)
    for i, example in enumerate(examples):
        by_track[example["track_id"]].append(i)
    revised = copy.deepcopy(examples)
    caches_verified = 0
    for track in corrected:
        if not track["candidate_cache"]:
            assert track["p1_addition"]
            assert all(examples[i]["auxiliary_only"] and not examples[i]["completion_supervised"]
                       and not examples[i]["target_pitches"] for i in by_track[track["track_id"]])
            continue
        path = project_path(ROOT / track["candidate_cache"])
        assert digests(path)["sha256"] == track["candidate_sha256"]
        caches_verified += 1
        candidates = read(path)["events"]
        generated = sounding_examples(track, candidates, recipe)
        ids = by_track[track["track_id"]]
        assert len(generated) == len(ids)
        for i, new in zip(ids, generated):
            new["example_id"] = examples[i]["example_id"]
            assert all(examples[i][key] == new[key] for key in FIXED), (i, "feature conditions changed")
            revised[i] = new
    changes = [{"index": i, "track_id": e["track_id"], "source": e["source"], "role": e["role"],
                "old_targets": examples[i]["target_pitches"], "new_targets": e["target_pitches"],
                "old_supervised": examples[i]["completion_supervised"],
                "new_supervised": e["completion_supervised"], "old_mask": examples[i]["mask_reason"],
                "new_mask": e["mask_reason"]}
               for i, e in enumerate(revised) if e != examples[i]]
    eligible = {k: [i for i in ids if revised[i]["completion_supervised"] or revised[i]["auxiliary_only"]]
                for k, ids in sampling.items()}
    eligible_sets = {k: set(ids) for k, ids in eligible.items()}
    removed = {k: [i for i in ids if i not in eligible_sets[k]] for k, ids in sampling.items()}
    # The original sampling stays byte-for-byte intact; no replacement draw.
    for name in ("recipe.json", "sampling.json"):
        shutil.copyfile(ROOT / DEFAULT_RUN / name, RUN / name)
    write_lines(RUN / "tracks.jsonl", corrected)
    write_lines(RUN / "examples.jsonl", revised)
    write_lines(RUN / "event-ledger.jsonl", ledger)
    write_lines(RUN / "group-changes.jsonl", changes)
    write_json(RUN / "sampling-eligible.json", eligible)
    write_json(RUN / "sampling-exclusions.json", removed)
    natural = [x for x in ledger if x["evidence"] is not None]
    changed = [x for x in natural if x["pitch_changed"]]
    summary = {
        "natural_tracks": len(plan["natural_track_ids"]), "natural_events": len(natural),
        "natural_supported": sum(x["evidence"]["supported"] for x in natural),
        "natural_unresolved": sum(not x["evidence"]["supported"] for x in natural),
        "natural_changed_pitch": len(changed), "natural_node_counts": dict(Counter(x["fret"] for x in natural)),
        "changed_band_stronger": sum(x["evidence"]["theoretical_to_old_db"] > 0 for x in changed),
        "changed_median_db": float(np.median([x["evidence"]["theoretical_to_old_db"] for x in changed])),
        "natural_strongest_matches_theory": sum(x["evidence"]["strongest_rounded_pitch"] ==
                                               x["evidence"]["theoretical_sounding_pitch"] for x in natural),
        "unresolved_other_harmonic_events": sum(x["evidence"] is None for x in ledger),
        "unresolved_other_harmonic_tracks": len({x["track_id"] for x in ledger if x["evidence"] is None}),
        "candidate_caches_verified": caches_verified,
        "transitions": transition_summary(examples, revised),
        "sampling_exclusion_counts": {k: len(v) for k, v in removed.items()},
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(RUN / "correction-summary.json", summary)
    verify_plan()
    names = ("tracks.jsonl", "examples.jsonl", "recipe.json", "sampling.json", "sampling-eligible.json",
             "sampling-exclusions.json", "event-ledger.jsonl", "group-changes.jsonl", "correction-summary.json")
    contract = {"kind": "versioned-corrected-sounding-inputs", "sounding_semantics": SEMANTICS,
                "plan_sha256": digests(RUN / "plan.json")["sha256"],
                "source_commitment_sha256": digests(ROOT / DEFAULT_RUN / "commitment.json")["sha256"],
                "files": {n: digests(RUN / n)["sha256"] for n in names},
                "tracks": len(tracks), "examples": len(examples), "immutable_group_conditions_verified": True,
                "legacy_schema_roundtrip_allowed": False, "original_sampling_retained": True,
                "P1_completion_supervision_added": False, "human_review_fabricated": False,
                "production_admitted": False, "fresh_validation_claimed": False}
    write_json(RUN / "contract.json", contract)
    verify_sounding_contract(RUN)
    print(json.dumps(summary, indent=2))


def metric(predicted, targets):
    tp, fp, fn = len(predicted & targets), len(predicted - targets), len(targets - predicted)
    return {"tp": tp, "fp_relative_known_labels": fp, "fn": fn}


def score_group(row, example, track):
    import numpy as np
    targets = set(example["target_pitches"])
    present = set(example["candidate_pitches"])
    eligible = [p for p in range(40, 89) if p not in present]
    ranks = {name: {p: i + 1 for i, p in enumerate(sorted(eligible, key=lambda p: (-row[name][p - 40], p)))}
             for name in SCORES}
    count = int(np.argmax(row["count_probability"]))
    joint = [v * (1 - row["count_probability"][0]) for v in row["raw"]]
    order = sorted(eligible, key=lambda p: (-joint[p - 40], p))
    predicted = {p for p in order[:count] if joint[p - 40] >= .5}
    dense = {p for p in eligible if row["dense_local"][p - 40] >= .5}
    raw_only = {p for p in eligible if row["raw"][p - 40] >= .5}
    target_rows = []
    others = [p for p in eligible if p not in targets]
    for pitch in sorted(targets):
        stage = "count_zero" if count == 0 else (
            "rank" if ranks["raw"][pitch] > count else (
                "threshold" if joint[pitch - 40] < .5 else "recovered"))
        scores = {}
        for name in SCORES:
            values = [row[name][p - 40] for p in others]
            value = row[name][pitch - 40]
            wins = sum(value > v for v in values) + .5 * sum(value == v for v in values)
            scores[name] = {
                "rank": ranks[name][pitch], "score": value,
                "max_competitor": max(values) if values else None,
                "competitors_above_half": sum(v >= .5 for v in values),
                "pairwise_win_rate": wins / len(values) if values else None,
                "competitor_count": len(values),
            }
        target_rows.append({"arm": row["arm"], "subset": row["subset"], "index": row["index"],
                            "source": row["source"], "label_policy": track["label_policy"],
                            "pitch": pitch, "predicted_count": count, "stage": stage,
                            "joint_score": joint[pitch - 40], "scores": scores})
    item = {"arm": row["arm"], "subset": row["subset"], "index": row["index"],
            "source": row["source"], "label_policy": track["label_policy"],
            "targets": sorted(targets), "predicted_count": count, "predicted": sorted(predicted),
            "dense_predicted": sorted(dense), "original": metric(predicted, targets),
            "dense_half": metric(dense, targets), "raw_half": metric(raw_only, targets)}
    return item, target_rows


def aggregate(groups, target_rows):
    import numpy as np
    cm = [[0] * 7 for _ in range(7)]
    for group in groups:
        cm[len(group["targets"])][group["predicted_count"]] += 1
    result = {
        "groups": len(groups), "positive_groups": sum(bool(g["targets"]) for g in groups),
        "targets": len(target_rows), "count_confusion": cm,
        "stages": {k: sum(t["stage"] == k for t in target_rows)
                   for k in ("count_zero", "rank", "threshold", "recovered")},
        "decoders": {}, "ranking": {},
    }
    for name in ("original", "dense_half", "raw_half"):
        total = {k: sum(g[name][k] for g in groups) for k in ("tp", "fp_relative_known_labels", "fn")}
        tp, fp, fn = total["tp"], total["fp_relative_known_labels"], total["fn"]
        total.update(precision_relative_known_labels=tp / (tp + fp) if tp + fp else 0,
                     recall=tp / (tp + fn) if tp + fn else 0,
                     f1_relative_known_labels=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
        result["decoders"][name] = total
    for name in SCORES:
        values = [t["scores"][name] for t in target_rows]
        ranks = [v["rank"] for v in values]
        def average(key, values=values):
            selected = [v[key] for v in values if v[key] is not None]
            return float(np.mean(selected)) if selected else None
        result["ranking"][name] = {
            "top1": sum(v == 1 for v in ranks), "top3": sum(v <= 3 for v in ranks),
            "mrr": float(np.mean([1 / v for v in ranks])) if ranks else None,
            "mean_target_score": average("score"), "mean_max_competitor": average("max_competitor"),
            "mean_competitors_above_half": average("competitors_above_half"),
            "mean_pairwise_win_rate": average("pairwise_win_rate"),
        }
    return result


def score():
    started = time.monotonic()
    plan = verify_plan()
    if (RUN / "residual-summary.json").exists():
        raise FileExistsError("Preserve existing corrected residual scores")
    _, _, old_tracks, old_examples, _ = verify_commitment(ROOT / DEFAULT_RUN)
    _, _, tracks, examples, _ = verify_sounding_contract(RUN)
    tracks = {t["track_id"]: t for t in tracks}
    groups, target_rows, exclusions = [], [], []
    observed = set()
    subsets = {k: set(ids) for k, ids in plan["subsets"].items()}
    with (HEAD / "groups.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["index"]
            key = (row["arm"], row["subset"], i)
            assert key not in observed
            observed.add(key)
            assert i in subsets[row["subset"]]
            assert row["source"] == examples[i]["source"]
            assert row["candidate_pitches"] == examples[i]["candidate_pitches"]
            assert row["target_pitches"] == old_examples[i]["target_pitches"]
            assert all(examples[i][k] == old_examples[i][k] for k in FIXED)
            assert all(len(row[k]) == 49 for k in SCORES)
            if not examples[i]["completion_supervised"]:
                exclusions.append({"arm": row["arm"], "subset": row["subset"], "index": i,
                                   "reason": examples[i]["mask_reason"]})
                continue
            g, ts = score_group(row, examples[i], tracks[examples[i]["track_id"]])
            groups.append(g)
            target_rows.extend(ts)
    assert observed == {(arm, subset, i) for arm in ("budget", "budget_p1")
                        for subset, ids in plan["subsets"].items() for i in ids}
    summary = {"kind": "corrected-local-residual-discrimination", "subsets": {},
               "input_rows": len(observed), "excluded_prediction_rows": len(exclusions),
               "threshold": .5, "model_inference": False, "full_frame_dense_f1_recomputed": False,
               "production_admitted": False, "internal_is_independent": False,
               "elapsed_seconds": time.monotonic() - started}
    for subset in plan["subsets"]:
        summary["subsets"][subset] = {}
        for arm in ("budget", "budget_p1"):
            gs = [g for g in groups if g["subset"] == subset and g["arm"] == arm]
            ts = [t for t in target_rows if t["subset"] == subset and t["arm"] == arm]
            value = aggregate(gs, ts)
            value["sources"] = {s: aggregate([g for g in gs if g["source"] == s],
                                             [t for t in ts if t["source"] == s])
                                for s in sorted({g["source"] for g in gs})}
            value["label_policies"] = {s: aggregate([g for g in gs if g["label_policy"] == s],
                                                    [t for t in ts if t["label_policy"] == s])
                                       for s in sorted({g["label_policy"] for g in gs})}
            summary["subsets"][subset][arm] = value
    write_lines(RUN / "residual-groups.jsonl", groups)
    write_lines(RUN / "residual-targets.jsonl", target_rows)
    write_lines(RUN / "prediction-exclusions.jsonl", exclusions)
    summary["elapsed_seconds"] = time.monotonic() - started
    summary["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3
    write_json(RUN / "residual-summary.json", summary)
    verify_plan()
    names = ("contract.json", "residual-groups.jsonl", "residual-targets.jsonl",
             "prediction-exclusions.jsonl", "residual-summary.json")
    write_json(RUN / "score-freeze.json", {"files": {n: digests(RUN / n)["sha256"] for n in names},
                                         "plan_sha256": digests(RUN / "plan.json")["sha256"]})
    print(json.dumps({subset: {arm: {"targets": x["targets"], "stages": x["stages"],
                                    "dense_local": x["ranking"]["dense_local"], "decoders": x["decoders"]}
                               for arm, x in arms.items()} for subset, arms in summary["subsets"].items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "correct", "score"))
    args = parser.parse_args()
    {"freeze": freeze, "correct": correct, "score": score}[args.action]()


if __name__ == "__main__":
    main()
