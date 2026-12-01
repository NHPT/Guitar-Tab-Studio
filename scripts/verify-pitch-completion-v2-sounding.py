#!/usr/bin/env python3
"""Independent node/spectrum/group/metric reconstruction, not the producer's helpers."""
# ruff: noqa: E402 -- project-local script imports after establishing its package path
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
NAMES = ("raw", "dense_local", "dense_nearest", "dense_context", "onset_local")


def read(path):
    return json.loads(project_path(path).read_text())


def lines(path):
    return [json.loads(x) for x in project_path(path).read_text().splitlines() if x.strip()]


def close(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for k in a:
            close(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            close(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (a, b)
    else:
        assert a == b, (a, b)


def audit_spectrum(track, event, saved):
    """Re-read the registered window and reconstruct support, not just the mapping."""
    path = project_path(ROOT / track["audio"])
    info = sf.info(path)
    size = min(round(info.samplerate / 5), info.frames - round((event["onset"] + .08) * info.samplerate))
    samples, rate = sf.read(path, start=round((event["onset"] + .08) * info.samplerate),
                            frames=size, dtype="float32", always_2d=True)
    x = samples.mean(axis=1)
    fft = max(32768, 1 << (len(x) - 1).bit_length())
    power = abs(np.fft.rfft(x * np.hanning(len(x)), n=fft))
    frequency = np.arange(len(power)) * rate / fft
    pitch = track["tuning"][event["string"] - 1] + {5: 24, 7: 19, 12: 12}[event["fret"]]
    bands = {}
    for name, midi in (("old", event["pitch"]), ("theoretical", pitch)):
        hz = 440 * 2 ** ((midi - 69) / 12)
        indexes = np.where((frequency >= hz / 2 ** (35 / 1200)) & (frequency <= hz * 2 ** (35 / 1200)))[0]
        winner = indexes[np.argmax(power[indexes])]
        bands[name] = {"peak_hz": float(frequency[winner]), "amplitude": float(power[winner]),
                       "cents_from_pitch": float(1200 * np.log2(frequency[winner] / hz))}
    indexes = np.where((frequency >= 70) & (frequency <= 2000))[0]
    winner = indexes[np.argmax(power[indexes])]
    strongest = round(69 + 12 * math.log2(frequency[winner] / 440))
    db = 20 * math.log10(max(bands["theoretical"]["amplitude"], 1e-12) /
                        max(bands["old"]["amplitude"], 1e-12))
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    supported = rms >= .00001 and bands["theoretical"]["amplitude"] >= .01 and (
        strongest == pitch or event["pitch"] != pitch and db >= 6)
    observed = {"theoretical_sounding_pitch": pitch, "supported": bool(supported),
                "bands": bands, "theoretical_to_old_db": db, "rms": rms,
                "strongest_rounded_pitch": strongest, "strongest_peak_hz": float(frequency[winner]),
                "samples": len(x), "sample_rate": rate}
    close(observed, saved)
    return pitch if supported else None


def grouped(events, tolerance, distinct=False):
    out = []
    for i in sorted(range(len(events)), key=lambda j: events[j]["onset"]):
        if (not out or events[i]["onset"] - events[out[-1][0]]["onset"] > tolerance or
                distinct and any(events[j]["string"] == events[i]["string"] for j in out[-1])):
            out.append([i])
        else:
            out[-1].append(i)
    return out


def excluded(onset, ranges):
    return any((r["start"] <= onset < r["end"]) if isinstance(r, dict) else (r[0] <= onset < r[1])
               for r in ranges)


def reconstruct_examples(track, candidates, old, recipe):
    valid = [i for i, e in enumerate(candidates) if not excluded(e["onset"], track["excluded_ranges"])]
    events = [candidates[i] for i in valid]
    groups = grouped(events, recipe["candidate_group_tolerance"])
    onsets = [events[g[0]]["onset"] for g in groups]
    references = [e for e in track["events"] if not excluded(e["onset"], track["excluded_ranges"])]
    assigned = defaultdict(list)
    for group in grouped(references, recipe["candidate_group_tolerance"], True):
        onset = references[group[0]]["onset"]
        at = int(np.searchsorted(onsets, onset))
        nearby = [j for j in (at - 1, at) if 0 <= j < len(onsets)]
        if not nearby:
            continue
        winner = min(nearby, key=lambda j: (abs(onsets[j] - onset), j))
        if abs(onsets[winner] - onset) <= recipe["reference_match_tolerance"]:
            assigned[winner].extend(references[j] for j in group)
    assert len(groups) == len(old)
    result = []
    for number, (g, original) in enumerate(zip(groups, old)):
        present = {events[j]["pitch"] for j in g}
        ref = assigned[number]
        onset = onsets[number]
        assert original["onset"] == onset and original["candidate_pitches"] == sorted(present)
        assert original["candidate_indexes"] == [valid[j] for j in g]
        assert original["candidate_duration"] == float(np.median([events[j]["offset"] - events[j]["onset"] for j in g]))
        known = [e for e in ref if e["sounding_pitch"] is not None and e.get("positive_label_valid", True)]
        pitches = {e["sounding_pitch"] for e in known}
        targets = pitches - present
        unknown = any(e["sounding_pitch"] is None for e in ref) or any(
            e["sounding_pitch"] is None and e["onset"] - recipe["reference_match_tolerance"] <= onset <
            e["offset"] + recipe["reference_match_tolerance"] for e in references)
        collision = len({e["string"] for e in ref}) != len(ref)
        valid_pitch = all(recipe["pitch_min"] <= p <= recipe["pitch_max"] for p in pitches) and len(targets) <= 6
        complete = track["label_policy"] == "complete"
        supervised = (complete or bool(known)) and valid_pitch and not collision and not unknown
        reason = "unresolved-sounding-pitch" if unknown else (
            "reference-string-collision" if collision else (
                "unknown-label-region" if not complete and not known else (
                    "out-of-range-or-cardinality" if not valid_pitch else None)))
        result.append({**original, "target_pitches": sorted(targets) if valid_pitch and not unknown else [],
                       "completion_supervised": supervised, "mask_reason": reason})
    return result


def independent_summary(rows, examples, tracks):
    groups, ts = [], []
    cm = np.zeros((7, 7), int)
    decoders = {k: Counter() for k in ("original", "dense_half", "raw_half")}
    stages = Counter({k: 0 for k in ("count_zero", "rank", "threshold", "recovered")})
    ranking = {k: [] for k in NAMES}
    for row in rows:
        i = row["index"]
        e = examples[i]
        track = tracks[e["track_id"]]
        present, target = set(e["candidate_pitches"]), set(e["target_pitches"])
        absent = [p for p in range(40, 89) if p not in present]
        positions = {}
        for name in NAMES:
            positions[name] = sorted(absent, key=lambda p: (-row[name][p - 40], p))
        n = max(range(7), key=lambda j: row["count_probability"][j])
        joint = [v * (1 - row["count_probability"][0]) for v in row["raw"]]
        order = sorted(absent, key=lambda p: (-joint[p - 40], p))
        pred = set(order[:n]) & {p for p in absent if joint[p - 40] >= .5}
        dp = {p for p in absent if row["dense_local"][p - 40] >= .5}
        rp = {p for p in absent if row["raw"][p - 40] >= .5}
        cm[len(target), n] += 1
        values = {}
        for name, predicted in (("original", pred), ("dense_half", dp), ("raw_half", rp)):
            values[name] = {"tp": len(predicted & target), "fp_relative_known_labels": len(predicted - target),
                            "fn": len(target - predicted)}
            decoders[name].update(values[name])
        groups.append({"arm": row["arm"], "subset": row["subset"], "index": i, "source": row["source"],
                       "label_policy": track["label_policy"], "targets": sorted(target), "predicted_count": n,
                       "predicted": sorted(pred), "dense_predicted": sorted(dp), **values})
        competitors = [p for p in absent if p not in target]
        for pitch in sorted(target):
            rank = positions["raw"].index(pitch) + 1
            stage = "count_zero" if n == 0 else (
                "rank" if rank > n else ("threshold" if joint[pitch - 40] < .5 else "recovered"))
            stages[stage] += 1
            scores = {}
            for name in NAMES:
                v = row[name][pitch - 40]
                others = [row[name][p - 40] for p in competitors]
                wins = sum(1 if v > x else .5 if v == x else 0 for x in others)
                saved = {"rank": positions[name].index(pitch) + 1, "score": v,
                         "max_competitor": max(others) if others else None,
                         "competitors_above_half": sum(x >= .5 for x in others),
                         "pairwise_win_rate": wins / len(others) if others else None,
                         "competitor_count": len(others)}
                scores[name] = saved
                ranking[name].append(saved)
            ts.append({"arm": row["arm"], "subset": row["subset"], "index": i, "source": row["source"],
                       "label_policy": track["label_policy"], "pitch": pitch, "predicted_count": n,
                       "stage": stage, "joint_score": joint[pitch - 40], "scores": scores})
    output = {"groups": len(rows), "positive_groups": sum(bool(g["targets"]) for g in groups),
              "targets": len(ts), "count_confusion": cm.tolist(), "stages": dict(stages),
              "decoders": {}, "ranking": {}}
    for name, numbers in decoders.items():
        tp, fp, fn = numbers["tp"], numbers["fp_relative_known_labels"], numbers["fn"]
        output["decoders"][name] = {**numbers,
            "precision_relative_known_labels": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1_relative_known_labels": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}
    for name, values in ranking.items():
        def avg(key, values=values):
            selected = [x[key] for x in values if x[key] is not None]
            return float(np.mean(selected)) if selected else None
        output["ranking"][name] = {
            "top1": sum(x["rank"] == 1 for x in values), "top3": sum(x["rank"] <= 3 for x in values),
            "mrr": float(np.mean([1 / x["rank"] for x in values])) if values else None,
            "mean_target_score": avg("score"), "mean_max_competitor": avg("max_competitor"),
            "mean_competitors_above_half": avg("competitors_above_half"),
            "mean_pairwise_win_rate": avg("pairwise_win_rate")}
    return output, groups, ts


def verify_tensors(tracks, examples, recipe):
    from stringtrace_ml.pitch_completion_v2_model import V2Dataset, dense_targets
    import torch
    times = np.arange(56, dtype=float) * recipe["hop"] / recipe["sample_rate"] * 8
    verified = 0
    for track in tracks.values():
        if track["source"] != "AG-PT-set" or "naturalharmonics" not in track["track_id"]:
            continue
        for event in track["events"]:
            actual = dense_targets(track, event["onset"], times, recipe)
            absolute = times + event["onset"] - recipe["pre_onset_seconds"]
            expected = np.zeros((len(times), 49), np.float32)
            expected_fret = np.zeros((len(times), 6), np.int64)
            for ev in track["events"]:
                if ev["sounding_pitch"] is None or not ev["positive_label_valid"]:
                    continue
                active = (absolute >= ev["onset"]) & (absolute < ev["offset"])
                expected[active, ev["sounding_pitch"] - 40] = 1
                expected_fret[active, ev["string"] - 1] = ev["fret"] + 1
            assert np.array_equal(actual["dense_pitch"].numpy(), expected)
            assert np.array_equal(actual["fret"].numpy(), expected_fret)
            if not track["unknown_string_intervals"]:
                assert torch.equal(actual["pitch_mask"], actual["dense_pitch"].bool())
            verified += 1
    # Real legacy tensor encoder, in-memory feature stub: checks labels, not inference.
    dataset = V2Dataset.__new__(V2Dataset)
    dataset.tracks, dataset.examples, dataset.recipe, dataset.times = tracks, examples, recipe, times
    dataset.features = lambda index, track: np.zeros((1, 1, 1), dtype=np.float16)
    selected = [i for i, e in enumerate(examples) if "naturalharmonics" in e["track_id"] and e["completion_supervised"]]
    selected = selected[:1] + [i for i in selected if examples[i]["target_pitches"]][:2]
    for i in selected:
        item = dataset[i]
        assert int(item["cardinality"]) == len(examples[i]["target_pitches"])
        assert item["completion_weight"] == 1
        assert torch.nonzero(item["target"], as_tuple=False).flatten().add(40).tolist() == examples[i]["target_pitches"]
        assert torch.nonzero(item["candidate_mask"], as_tuple=False).flatten().add(40).tolist() == examples[i]["candidate_pitches"]
    return {"dense_events": verified, "legacy_dataset_items": len(selected),
            "dataset_features_stubbed_only_for_label_encoding": True}


def main():
    started = time.monotonic()
    if (RUN / "verification.json").exists():
        raise FileExistsError("Preserve independent audit result")
    plan, contract, frozen = read(RUN / "plan.json"), read(RUN / "contract.json"), read(RUN / "score-freeze.json")
    for mapping, base in ((plan["artifacts_sha256"], ROOT), (contract["files"], RUN), (frozen["files"], RUN)):
        for path, expected in mapping.items():
            assert digests(base / path)["sha256"] == expected
    assert frozen["plan_sha256"] == contract["plan_sha256"] == digests(RUN / "plan.json")["sha256"]
    _, recipe, old_tracks, old_examples, original_sampling = verify_commitment(ROOT / DEFAULT_RUN)
    new_tracks, examples = lines(RUN / "tracks.jsonl"), lines(RUN / "examples.jsonl")
    assert len(new_tracks) == len(old_tracks) == 793 and len(examples) == len(old_examples) == 92512
    ledger = {(x["track_id"], x["event_index"]): x for x in lines(RUN / "event-ledger.jsonl")}
    audio_verified, ledger_keys = set(), set()
    for original, revised in zip(old_tracks, new_tracks):
        assert len(original["events"]) == len(revised["events"])
        assert revised["sounding_semantics"] == "pitch-completion-v2-sounding-v1"
        for k in original.keys() - {"events", "unknown_string_intervals"}:
            assert original[k] == revised[k], (original["track_id"], k)
        unknown = list(original["unknown_string_intervals"])
        for j, (event, new) in enumerate(zip(original["events"], revised["events"])):
            for k in event.keys() - {"pitch", "positive_label_valid"}:
                assert new[k] == event[k]
            natural = original["source"] == "AG-PT-set" and "naturalharmonics" in original["track_id"]
            harmonic = "harmonic" in event.get("technique", "")
            if natural or harmonic:
                key = (original["track_id"], j)
                ledger_keys.add(key)
                saved = ledger[key]
                assert saved["old_pitch"] == event["pitch"] and saved["fret"] == event["fret"]
                if natural:
                    if original["track_id"] not in audio_verified:
                        assert digests(ROOT / original["audio"])["sha256"] == original["audio_sha256"]
                        audio_verified.add(original["track_id"])
                    pitch = audit_spectrum(original, event, saved["evidence"])
                else:
                    assert saved["evidence"] is None
                    pitch = None
            else:
                pitch = event["pitch"]
            assert new["sounding_pitch"] == pitch
            assert new["position_pitch"] == original["tuning"][event["string"] - 1] + event["fret"]
            if pitch is None:
                assert not new["positive_label_valid"]
                unknown.append([event["onset"], event["offset"]])
            else:
                assert new["pitch"] == pitch and new["positive_label_valid"] == event["positive_label_valid"]
        assert revised["unknown_string_intervals"] == unknown
    assert ledger_keys == ledger.keys() and len(audio_verified) == 54
    correction = read(RUN / "correction-summary.json")
    natural = [x for x in ledger.values() if x["evidence"] is not None]
    changed = [x for x in natural if x["pitch_changed"]]
    assert len(natural) == correction["natural_events"] == 432
    assert sum(x["evidence"]["supported"] for x in natural) == correction["natural_supported"]
    assert sum(not x["evidence"]["supported"] for x in natural) == correction["natural_unresolved"]
    assert len(changed) == correction["natural_changed_pitch"]
    assert sum(x["evidence"]["theoretical_to_old_db"] > 0 for x in changed) == correction["changed_band_stronger"]
    close(float(np.median([x["evidence"]["theoretical_to_old_db"] for x in changed])), correction["changed_median_db"])
    by_track = defaultdict(list)
    for i, e in enumerate(old_examples):
        by_track[e["track_id"]].append(i)
    caches = 0
    for track in new_tracks:
        ids = by_track[track["track_id"]]
        if track["candidate_cache"]:
            assert digests(ROOT / track["candidate_cache"])["sha256"] == track["candidate_sha256"]
            candidates = read(ROOT / track["candidate_cache"])["events"]
            expected = reconstruct_examples(track, candidates, [old_examples[i] for i in ids], recipe)
            for i, e in zip(ids, expected):
                assert examples[i] == e, i
            caches += 1
        else:
            assert track["p1_addition"] and all(examples[i] == old_examples[i] for i in ids)
    for role in ("train", "internal"):
        ids = [i for i, e in enumerate(examples) if e["role"] == role]
        before = {(i, p) for i in ids if old_examples[i]["completion_supervised"]
                  for p in old_examples[i]["target_pitches"]}
        after = {(i, p) for i in ids if examples[i]["completion_supervised"] for p in examples[i]["target_pitches"]}
        transition = {
            "old_targets": len(before), "new_targets": len(after), "retained_targets": len(before & after),
            "removed_targets": len(before - after), "added_targets": len(after - before),
            "old_positive_groups": sum(bool(old_examples[i]["target_pitches"]) and old_examples[i]["completion_supervised"] for i in ids),
            "new_positive_groups": sum(bool(examples[i]["target_pitches"]) and examples[i]["completion_supervised"] for i in ids),
            "new_targets_from_old_empty_groups": sum(not old_examples[i]["target_pitches"] for i, p in after - before),
            "new_targets_from_old_positive_groups": sum(bool(old_examples[i]["target_pitches"]) for i, p in after - before),
            "changed_groups": sum(old_examples[i] != examples[i] for i in ids),
            "lost_supervision": sum(old_examples[i]["completion_supervised"] and not examples[i]["completion_supervised"] for i in ids),
            "gained_supervision": sum(not old_examples[i]["completion_supervised"] and examples[i]["completion_supervised"] for i in ids)}
        close(transition, correction["transitions"][role])
    assert read(RUN / "sampling.json") == original_sampling
    assert digests(RUN / "sampling.json") == digests(ROOT / DEFAULT_RUN / "sampling.json")
    for k, ids in original_sampling.items():
        expected = [i for i in ids if examples[i]["completion_supervised"] or examples[i]["auxiliary_only"]]
        assert read(RUN / "sampling-eligible.json")[k] == expected
        removed = set(ids) - set(expected)
        assert read(RUN / "sampling-exclusions.json")[k] == [i for i in ids if i in removed]
    observed_groups = {(r["arm"], r["subset"], r["index"]): r for r in lines(RUN / "residual-groups.jsonl")}
    observed_targets = {(r["arm"], r["subset"], r["index"], r["pitch"]): r for r in lines(RUN / "residual-targets.jsonl")}
    raw = lines(HEAD / "groups.jsonl")
    summary = read(RUN / "residual-summary.json")
    tracks = {t["track_id"]: t for t in new_tracks}
    selected = [r for r in raw if examples[r["index"]]["completion_supervised"]]
    expected_exclusions = [{"arm": r["arm"], "subset": r["subset"], "index": r["index"],
                            "reason": examples[r["index"]]["mask_reason"]}
                           for r in raw if not examples[r["index"]]["completion_supervised"]]
    close(expected_exclusions, lines(RUN / "prediction-exclusions.jsonl"))
    assert len(expected_exclusions) == summary["excluded_prediction_rows"]
    group_keys, target_keys = set(), set()
    for subset in plan["subsets"]:
        for arm in ("budget", "budget_p1"):
            rows = [r for r in selected if r["subset"] == subset and r["arm"] == arm]
            value, gs, ts = independent_summary(rows, examples, tracks)
            value["sources"] = {s: independent_summary([r for r in rows if r["source"] == s], examples, tracks)[0]
                                for s in sorted({r["source"] for r in rows})}
            value["label_policies"] = {
                s: independent_summary([r for r in rows if tracks[examples[r["index"]]["track_id"]]["label_policy"] == s],
                                       examples, tracks)[0]
                for s in sorted({tracks[examples[r["index"]]["track_id"]]["label_policy"] for r in rows})}
            close(value, summary["subsets"][subset][arm])
            for g in gs:
                key = (arm, subset, g["index"])
                close(g, observed_groups[key])
                group_keys.add(key)
            for t in ts:
                key = (arm, subset, t["index"], t["pitch"])
                close(t, observed_targets[key])
                target_keys.add(key)
    assert group_keys == observed_groups.keys() and target_keys == observed_targets.keys()
    tensors = verify_tensors(tracks, examples, recipe)
    for path, expected in plan["artifacts_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected
    result = {"passed": True, "audio_tracks_independently_verified": len(audio_verified),
              "harmonic_events_independently_verified": len(ledger_keys),
              "candidate_caches_independently_verified": caches,
              "all_groups_independently_regenerated": len(examples),
              "residual_group_rows_independently_verified": len(group_keys),
              "residual_target_rows_independently_verified": len(target_keys),
              "all_summary_metrics_independently_recomputed": True,
              "original_artifacts_unchanged": True, "sampling_preserved": True,
              "tensors": tensors, "elapsed_seconds": time.monotonic() - started,
              "auditor_sha256": digests(Path(__file__).resolve())["sha256"],
              "score_freeze_sha256": digests(RUN / "score-freeze.json")["sha256"]}
    write_json(RUN / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
