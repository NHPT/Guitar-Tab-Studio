#!/usr/bin/env python3
"""Frozen competitor, activity and attack attribution; no training or inference."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import write_lines
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
PAIR = ROOT / "apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1"
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
DOC = ROOT / "pitch-completion-v2-competitor-preregistration.md"
CODE = [Path(__file__).resolve(), ROOT / "scripts/verify-pitch-completion-v2-competitors.py"]
ARMS = ("budget", "budget_p1")


def read(path):
    return json.loads(project_path(path).read_text())


def lines(path):
    return [json.loads(line) for line in project_path(path).read_text().splitlines() if line.strip()]


def inside(t, intervals):
    return any((r["start"] <= t < r["end"]) if isinstance(r, dict) else r[0] <= t < r[1]
               for r in intervals)


def valid_event(track, event):
    return event["sounding_pitch"] is not None and event.get("positive_label_valid", True) and not inside(
        event["onset"], track["excluded_ranges"])


def frames(recipe):
    count = (round(recipe["window_seconds"] * recipe["sample_rate"]) // recipe["hop"] + 8) // 8
    step = recipe["hop"] / recipe["sample_rate"] * 8
    relative = [i * step - recipe["pre_onset_seconds"] for i in range(count)]
    local = [t for t in relative if 0 <= t <= .16]
    attack = [t for t in relative if -.05 <= t <= .05]
    context = [t for t in relative if -.24 <= t <= .48]
    return local, attack, context, step


def assignments(track, group_ids, examples, recipe):
    """Reference grouping independently implemented from the frozen contract reader."""
    events = track["events"]
    ordered = sorted((i for i, e in enumerate(events) if not inside(
        e["onset"], track["excluded_ranges"])), key=lambda i: events[i]["onset"])
    groups = []
    for i in ordered:
        e = events[i]
        if (not groups or e["onset"] - events[groups[-1][0]]["onset"] > recipe["candidate_group_tolerance"]
                or e["string"] in {events[k]["string"] for k in groups[-1]}):
            groups.append([i])
        else:
            groups[-1].append(i)
    onsets = [examples[i]["onset"] for i in group_ids]
    assert onsets == sorted(onsets)
    result = {}
    for ids in groups:
        t = events[ids[0]]["onset"]
        at = bisect_left(onsets, t)
        nearby = [k for k in (at - 1, at) if 0 <= k < len(onsets)]
        if nearby:
            nearest = min(nearby, key=lambda k: (abs(t - onsets[k]), k))
            if abs(t - onsets[nearest]) <= recipe["reference_match_tolerance"]:
                for i in ids:
                    result[i] = group_ids[nearest]
    return result


def state(track, example, index, pitch, assigned, recipe):
    local, attack, context, step = frames(recipe)
    t = example["onset"]
    valid_times = [0 <= t + d < track["duration"] and not inside(t + d, track["excluded_ranges"])
                   and not inside(t + d, track["unknown_string_intervals"]) for d in local]
    known = [(i, e) for i, e in enumerate(track["events"]) if valid_event(track, e)
             and e["sounding_pitch"] == pitch]
    active = [i for i, e in known if any(e["onset"] <= t + d < e["offset"]
                                       for d, ok in zip(local, valid_times) if ok)]
    context_ids = [i for i, e in known if any(e["onset"] <= t + d < e["offset"] and
                   0 <= t + d < track["duration"] and not inside(t + d, track["excluded_ranges"]) and
                   not inside(t + d, track["unknown_string_intervals"]) for d in context)]
    assigned_ids = [i for i, _ in known if assigned.get(i) == index]
    onset_ids = [i for i, e in known if any(abs(t + d - e["onset"]) <= step / 2 + 1e-8 and
                 0 <= t + d < track["duration"] and not inside(t + d, track["excluded_ranges"]) and
                 not inside(t + d, track["unknown_string_intervals"]) for d in attack)]
    if assigned_ids:
        category = "assigned_current_attack"
    elif active:
        category = "known_local_sustain" if all(track["events"][i]["onset"] < t - .05 for i in active) else (
            "known_local_other_attack")
    elif context_ids:
        category = "known_context_only"
    elif track["label_policy"] == "complete" and all(valid_times):
        category = "complete_inactive"
    else:
        category = "unknown"
    return {"category": category, "active_event_ids": active, "context_event_ids": context_ids,
            "assigned_event_ids": assigned_ids, "onset_frame_event_ids": onset_ids,
            "complete_local_mask": track["label_policy"] == "complete" and all(valid_times),
            "activity_positive": bool(active), "current_group_attack_positive": bool(assigned_ids),
            "cached_onset_label_positive": bool(onset_ids)}


def relations(track, example, pitch, candidates, recipe):
    local, _, _, _ = frames(recipe)
    at = [example["onset"] + t for t in local if 0 <= example["onset"] + t < track["duration"] and
          not inside(example["onset"] + t, track["excluded_ranges"]) and
          not inside(example["onset"] + t, track["unknown_string_intervals"])]
    roots = []
    for i, event in enumerate(track["events"]):
        if valid_event(track, event) and any(event["onset"] <= t < event["offset"] for t in at):
            roots.append((event["sounding_pitch"], "reference_activity", i))
    for i, event in enumerate(candidates):
        if any(event["onset"] <= t < event["offset"] for t in at):
            roots.append((int(event["pitch"]), "candidate_activity", i))
    found = []
    for root, source, i in roots:
        if root == pitch:
            continue
        for harmonic in range(2, 7):
            interval = 12 * math.log2(harmonic)
            for direction in (1, -1):
                cents = 100 * ((pitch - root) - direction * interval)
                if abs(cents) <= 35:
                    found.append({"root_pitch": root, "source": source, "event_index": i,
                                  "harmonic": harmonic, "direction": direction, "cents": cents})
    return sorted(found, key=lambda r: (abs(r["cents"]), r["source"] != "reference_activity",
                                       r["harmonic"], r["root_pitch"], r["event_index"]))


def freeze():
    if RUN.exists():
        raise FileExistsError("Preserve existing competitor audit")
    contract, recipe, _, examples, _ = verify_sounding_contract(SOURCE)
    verification = read(SOURCE / "verification.json")
    assert verification["passed"]
    head_verification = read(HEAD / "verification.json")
    assert digests(HEAD / "groups.jsonl")["sha256"] == head_verification["output_sha256"]["groups.jsonl"]
    old_plan = read(SOURCE / "plan.json")
    subsets = {s: [i for i in ids if examples[i]["completion_supervised"]]
               for s, ids in old_plan["subsets"].items()}
    assert {s: sum(len(examples[i]["target_pitches"]) for i in ids) for s, ids in subsets.items()} == {
        "training": 635, "internal": 150}
    paths = [SOURCE / name for name in ("contract.json", *contract["files"], "verification.json",
                                       "residual-summary.json", "residual-targets.jsonl",
                                       "local-activity-controls.json")]
    paths += [HEAD / name for name in ("groups.jsonl", "plan.json", "verification.json")]
    paths += [PAIR / name for name in ("checkpoint-freeze.json", "budget-recovery.pt", "budget_p1-recovery.pt")]
    paths += [DOC, *CODE]
    RUN.mkdir(parents=True)
    plan = {"kind": "fixed-competitor-onset-attribution-v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "artifact_sha256": {str(p.relative_to(ROOT)): digests(p)["sha256"] for p in paths},
            "subsets": subsets, "recipe": recipe, "arms": list(ARMS), "top_k": 3, "threshold": .5,
            "frames": dict(zip(("local", "attack", "context", "step"), frames(recipe))),
            "spectral_windows": {"pre": [-.16, -.02], "post": [.02, .16]},
            "spectrum_band_cents": 35, "spectrum_ratio_db": -30, "minimum_rms": 1e-5,
            "spectrum_rise_db": 6, "harmonics": [2, 3, 4, 5, 6],
            "audio_population": "all internal corrected target groups, both arms' top competitors",
            "independent_generalization": False, "training": False, "inference": False,
            "threshold_selection": False, "checkpoint_selection": False, "production_admitted": False}
    write_json(RUN / "plan.json", plan)
    print(json.dumps({"frozen": True, "groups": {s: len(v) for s, v in subsets.items()}}, ensure_ascii=False))


def verify_plan():
    plan = read(RUN / "plan.json")
    for name, sha in plan["artifact_sha256"].items():
        assert digests(ROOT / name)["sha256"] == sha, f"Frozen artifact changed: {name}"
    return plan


def spectrum(track, onset):
    import numpy as np
    import soundfile as sf
    path = project_path(ROOT / track["audio"])
    info = sf.info(path)
    result = {}
    for name, (left, right) in (("pre", (-.16, -.02)), ("post", (.02, .16))):
        first, last = round((onset + left) * info.samplerate), round((onset + right) * info.samplerate)
        start, stop = max(0, first), min(info.frames, last)
        if stop <= start:
            result[name] = {"available": False, "truncated": True}
            continue
        audio, rate = sf.read(path, start=start, frames=stop - start, dtype="float32", always_2d=True)
        mono = audio.mean(1).astype(np.float64)
        window = np.hanning(len(mono))
        nfft = max(32768, 2 ** math.ceil(math.log2(len(mono))))
        amplitude = np.abs(np.fft.rfft(mono * window, nfft)) / max(window.sum(), 1e-12)
        hz = np.fft.rfftfreq(nfft, 1 / rate)
        strongest = float(amplitude[(hz >= 70) & (hz <= 2200)].max())
        bands = []
        for pitch in range(40, 89):
            center = 440 * 2 ** ((pitch - 69) / 12)
            ids = np.flatnonzero((hz >= center * 2 ** (-35 / 1200)) & (hz <= center * 2 ** (35 / 1200)))
            at = ids[np.argmax(amplitude[ids])]
            peak = float(amplitude[at])
            bands.append({"amplitude": peak, "relative_db": 20 * math.log10(max(peak, 1e-12) /
                          max(strongest, 1e-12)), "peak_hz": float(hz[at])})
        result[name] = {"available": True, "truncated": start != first or stop != last,
                        "samples": len(mono), "sample_rate": rate, "nfft": nfft,
                        "rms": float(np.sqrt(np.mean(mono ** 2))), "bands": bands}
    return result


def add_stat(stats, key, row):
    value = stats.setdefault(key, {"targets": 0, "blocked": 0, "top1": 0, "oracle_top1": 0,
                                  "strongest_categories": Counter(), "blocked_categories": Counter(),
                                  "blocked_relations": Counter(), "intervals": Counter()})
    value["targets"] += 1
    value["blocked"] += row["blocked"]
    value["top1"] += row["rank"] == 1
    value["oracle_top1"] += row["oracle_rank"] == 1
    first = row["competitors"][0]
    value["strongest_categories"][first["state"]["category"]] += 1
    value["intervals"][str(first["pitch"] - row["pitch"])] += 1
    if row["blocked"]:
        value["blocked_categories"][first["state"]["category"]] += 1
        related = first["harmonic_relations"]
        relation = "no_relation" if not related else ("upper_harmonic" if related[0]["direction"] == 1
                                                     else "lower_harmonic_relation")
        value["blocked_relations"][relation] += 1


def audit():
    started = time.monotonic()
    plan = verify_plan()
    if (RUN / "summary.json").exists():
        raise FileExistsError("Preserve completed audit")
    _, recipe, tracks, examples, _ = verify_sounding_contract(SOURCE)
    tracks = {t["track_id"]: t for t in tracks}
    ids = {s: set(v) for s, v in plan["subsets"].items()}
    by_track = defaultdict(list)
    for i, example in enumerate(examples):
        if not example["auxiliary_only"]:
            by_track[example["track_id"]].append(i)
    assignment, caches = {}, {}
    target_rows, controls, target_events = [], [], []
    stats, activity_stats, onset_stats = {}, {}, {}
    covered_event_rows = set()
    expected_rows = {(arm, s, i) for arm in ARMS for s, values in ids.items() for i in values}
    observed = set()
    for row in lines(HEAD / "groups.jsonl"):
        index, arm, subset = row["index"], row["arm"], row["subset"]
        if index not in ids[subset]:
            continue
        key = (arm, subset, index)
        assert key not in observed
        observed.add(key)
        example = examples[index]
        track = tracks[example["track_id"]]
        tid = track["track_id"]
        if tid not in assignment:
            assignment[tid] = assignments(track, by_track[tid], examples, recipe)
            path = project_path(ROOT / track["candidate_cache"])
            assert digests(path)["sha256"] == track["candidate_sha256"]
            caches[tid] = read(path)["events"]
        assigned = assignment[tid]
        present, targets = set(example["candidate_pitches"]), set(example["target_pitches"])
        if not targets and track["label_policy"] != "complete":
            continue
        states = {p: state(track, example, index, p, assigned, recipe) for p in range(40, 89)}
        ordered = sorted((p for p in range(40, 89) if p not in present | targets),
                         key=lambda p: (-row["dense_local"][p - 40], p))
        competitor_rows = []
        for p in ordered[:3] if targets else []:
            s = states[p]
            assert not s["assigned_event_ids"], "Competitor cannot be a known assigned target"
            competitor_rows.append({"pitch": p, "dense_score": row["dense_local"][p - 40],
                                    "onset_score": row["onset_local"][p - 40], "state": s,
                                    "harmonic_relations": relations(track, example, p, caches[tid], recipe)})
        removed = {p for p in ordered if states[p]["category"] in (
            "known_local_sustain", "known_local_other_attack", "known_context_only")}
        for pitch in sorted(targets):
            score = row["dense_local"][pitch - 40]
            rank = 1 + sum(row["dense_local"][p - 40] > score or
                           row["dense_local"][p - 40] == score and p < pitch for p in ordered)
            oracle_rank = 1 + sum((row["dense_local"][p - 40] > score or
                                 row["dense_local"][p - 40] == score and p < pitch)
                                 for p in ordered if p not in removed)
            result = {"index": index, "arm": arm, "subset": subset, "source": track["source"],
                      "label_policy": track["label_policy"], "track_id": tid, "pitch": pitch,
                      "score": score, "onset_score": row["onset_local"][pitch - 40], "rank": rank,
                      "blocked": competitor_rows[0]["dense_score"] > score, "oracle_rank": oracle_rank,
                      "oracle_removed_pitches": sorted(removed), "target_state": states[pitch],
                      "competitors": competitor_rows}
            target_rows.append(result)
            for source in ("all", track["source"]):
                add_stat(stats, (subset, arm, source), result)
            if (index, pitch) not in covered_event_rows:
                covered_event_rows.add((index, pitch))
                for event_id in states[pitch]["assigned_event_ids"]:
                    event = track["events"][event_id]
                    delta = event["onset"] - example["onset"]
                    local, attack, _, step = frames(recipe)
                    covered = any(abs(delta - d) <= step / 2 + 1e-8 for d in attack)
                    event_row = {"index": index, "subset": subset, "source": track["source"], "pitch": pitch,
                                 "event_index": event_id, "delta_seconds": delta,
                                 "cached_attack_frames_cover": covered,
                                 "local_activity_frames_cover": any(event["onset"] <= example["onset"] + d <
                                                                     event["offset"] for d in local)}
                    target_events.append(event_row)
                for source in ("all", track["source"]):
                    v = onset_stats.setdefault((subset, source), {"targets": 0, "targets_with_cached_onset_label": 0,
                                                                  "assigned_events": 0, "covered_events": 0})
                    v["targets"] += 1
                    v["targets_with_cached_onset_label"] += states[pitch]["cached_onset_label_positive"]
                    event_ids = states[pitch]["assigned_event_ids"]
                    v["assigned_events"] += len(event_ids)
                    v["covered_events"] += sum(any(abs(track["events"][i]["onset"] - example["onset"] - d) <=
                                                       step / 2 + 1e-8 for d in attack) for i in event_ids)
        if track["label_policy"] == "complete":
            for p in range(40, 89):
                s = states[p]
                if p in present or not s["complete_local_mask"]:
                    continue
                predicted = row["dense_local"][p - 40] >= .5
                for source in ("all", track["source"]):
                    v = activity_stats.setdefault((subset, arm, source), {"groups": set(), "cells": 0,
                        "positives": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "predicted_categories": Counter(),
                        "false_positive_relations": Counter(), "current_attack_tp": 0})
                    v["groups"].add(index)
                    v["cells"] += 1
                    v["positives"] += s["activity_positive"]
                    v["tp" if predicted and s["activity_positive"] else "fp" if predicted else
                      "fn" if s["activity_positive"] else "tn"] += 1
                    if predicted:
                        v["predicted_categories"][s["category"]] += 1
                        v["current_attack_tp"] += s["current_group_attack_positive"]
                if predicted:
                    related = relations(track, example, p, caches[tid], recipe)
                    relation = "no_relation" if not related else (
                        "upper_harmonic" if related[0]["direction"] == 1 else "lower_harmonic_relation")
                    if not s["activity_positive"]:
                        for source in ("all", track["source"]):
                            activity_stats[(subset, arm, source)]["false_positive_relations"][relation] += 1
                    controls.append({"index": index, "arm": arm, "subset": subset, "source": track["source"],
                                     "pitch": p, "score": row["dense_local"][p - 40], "state": s,
                                     "harmonic_relations": related})
    assert observed == expected_rows
    acoustic = []
    for index in sorted({r["index"] for r in target_rows if r["subset"] == "internal"}):
        example = examples[index]
        track = tracks[example["track_id"]]
        acoustic.append({"index": index, "track_id": track["track_id"],
                         "audio_sha256": track["audio_sha256"], "windows": spectrum(track, example["onset"])})
    audio_tracks = {a["track_id"] for a in acoustic}
    for tid in sorted(audio_tracks):
        assert digests(ROOT / tracks[tid]["audio"])["sha256"] == tracks[tid]["audio_sha256"]
    acoustic_by_index = {a["index"]: a for a in acoustic}
    spectral_stats = {}
    for row in target_rows:
        if row["subset"] != "internal":
            continue
        windows = acoustic_by_index[row["index"]]["windows"]
        first = row["competitors"][0]
        post, pre = windows["post"], windows["pre"]
        visible = post["available"] and post["rms"] >= 1e-5 and post["bands"][first["pitch"] - 40]["relative_db"] >= -30
        rise = None if not (post["available"] and pre["available"]) else 20 * math.log10(
            max(post["bands"][first["pitch"] - 40]["amplitude"], 1e-12) /
            max(pre["bands"][first["pitch"] - 40]["amplitude"], 1e-12))
        row["strongest_acoustic"] = {"visible_band_energy": visible, "rise_db": rise,
                                    "energy_rise": rise is not None and rise >= 6,
                                    "truncated": post["truncated"] or pre["truncated"]}
        for source in ("all", row["source"]):
            v = spectral_stats.setdefault((row["arm"], source), {"targets": 0, "visible": 0, "rise": 0,
                                          "blocked": 0, "blocked_visible": 0, "truncated": 0})
            v["targets"] += 1
            v["visible"] += visible
            v["rise"] += rise is not None and rise >= 6
            v["blocked"] += row["blocked"]
            v["blocked_visible"] += row["blocked"] and visible
            v["truncated"] += row["strongest_acoustic"]["truncated"]
    summary = {"target_stats": {}, "activity_stats": {}, "onset_coverage": {}, "spectral_stats": {},
               "target_rows": len(target_rows), "control_prediction_rows": len(controls),
               "acoustic_groups": len(acoustic), "audio_tracks_verified": len(audio_tracks),
               "candidate_tracks_verified": len(caches), "score_group_rows": len(observed),
               "elapsed_seconds": time.monotonic() - started}
    for (subset, arm, source), v in stats.items():
        summary["target_stats"].setdefault(subset, {}).setdefault(arm, {})[source] = v
    for (subset, arm, source), v in activity_stats.items():
        v["groups"] = len(v["groups"])
        summary["activity_stats"].setdefault(subset, {}).setdefault(arm, {})[source] = v
    for (subset, source), v in onset_stats.items():
        summary["onset_coverage"].setdefault(subset, {})[source] = v
    for (arm, source), v in spectral_stats.items():
        summary["spectral_stats"].setdefault(arm, {})[source] = v
    write_lines(RUN / "targets.jsonl", target_rows)
    write_lines(RUN / "complete-predictions.jsonl", controls)
    write_lines(RUN / "target-onsets.jsonl", target_events)
    write_lines(RUN / "acoustic.jsonl", acoustic)
    verify_plan()
    write_json(RUN / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "audit"))
    action = parser.parse_args().action
    (freeze if action == "freeze" else audit)()
