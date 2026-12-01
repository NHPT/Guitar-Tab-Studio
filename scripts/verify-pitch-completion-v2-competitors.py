#!/usr/bin/env python3
"""Independent reconstruction of fixed competitor accounting and spectral evidence."""
# ruff: noqa: E402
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
from stringtrace_ml.pitch_completion_v2_model import dense_targets

SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"


def read(path):
    return json.loads(project_path(path).read_text())


def rows(path):
    with project_path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def masked(t, spans):
    return any((s["start"] <= t < s["end"]) if isinstance(s, dict) else s[0] <= t < s[1] for s in spans)


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7), (a, b)
    else:
        assert a == b, (a, b)


def event_assignment(track, ids, examples, recipe):
    events = track["events"]
    reference_groups = []
    for i in sorted(range(len(events)), key=lambda i: events[i]["onset"]):
        e = events[i]
        if masked(e["onset"], track["excluded_ranges"]):
            continue
        if reference_groups and e["onset"] <= events[reference_groups[-1][0]]["onset"] + recipe[
                "candidate_group_tolerance"] and all(events[k]["string"] != e["string"] for k in reference_groups[-1]):
            reference_groups[-1].append(i)
        else:
            reference_groups.append([i])
    result = {}
    group_times = np.asarray([examples[i]["onset"] for i in ids])
    for group in reference_groups:
        t = events[group[0]]["onset"]
        distance = np.abs(group_times - t)
        k = int(distance.argmin())
        if distance[k] <= recipe["reference_match_tolerance"]:
            for i in group:
                result[i] = ids[k]
    return result


def main():
    started = time.monotonic()
    assert not (RUN / "verification.json").exists(), "Preserve completed verification"
    plan, summary = read(RUN / "plan.json"), read(RUN / "summary.json")
    for name, sha in plan["artifact_sha256"].items():
        assert digests(ROOT / name)["sha256"] == sha
    contract = read(SOURCE / "contract.json")
    for name, sha in contract["files"].items():
        assert digests(SOURCE / name)["sha256"] == sha
    tracks = {t["track_id"]: t for t in rows(SOURCE / "tracks.jsonl")}
    examples = rows(SOURCE / "examples.jsonl")
    recipe = plan["recipe"]
    step = recipe["hop"] * 8 / recipe["sample_rate"]
    n = math.ceil((round(recipe["window_seconds"] * recipe["sample_rate"]) // recipe["hop"] + 1) / 8)
    times = np.arange(n) * step - recipe["pre_onset_seconds"]
    local = times[(times >= 0) & (times <= .16)]
    attack = times[(times >= -.05) & (times <= .05)]
    context = times[(times >= -.24) & (times <= .48)]
    assert np.flatnonzero((times >= 0) & (times <= .16)).tolist() == [14, 15, 16, 17]
    assert np.flatnonzero((times >= -.05) & (times <= .05)).tolist() == [13, 14]
    compare(plan["frames"], {"local": local.tolist(), "attack": attack.tolist(), "context": context.tolist(), "step": step})
    groups = defaultdict(list)
    for i, e in enumerate(examples):
        if not e["auxiliary_only"]:
            groups[e["track_id"]].append(i)
    assignments, candidates, states = {}, {}, {}

    def annotations(index):
        if index in states:
            return states[index]
        e = examples[index]
        track = tracks[e["track_id"]]
        tid = track["track_id"]
        if tid not in assignments:
            assignments[tid] = event_assignment(track, groups[tid], examples, recipe)
            p = project_path(ROOT / track["candidate_cache"])
            assert digests(p)["sha256"] == track["candidate_sha256"]
            candidates[tid] = read(p)["events"]
        t = e["onset"]

        def valid_times(offsets):
            return [t + d for d in offsets if 0 <= t + d < track["duration"] and
                    not masked(t + d, track["excluded_ranges"]) and
                    not masked(t + d, track["unknown_string_intervals"])]

        a, c, o = valid_times(local), valid_times(context), valid_times(attack)
        per_pitch = {}
        for pitch in range(40, 89):
            ref = [(k, v) for k, v in enumerate(track["events"]) if v.get("positive_label_valid", True)
                   and v["sounding_pitch"] == pitch and not masked(v["onset"], track["excluded_ranges"])]
            active = [k for k, v in ref if any(v["onset"] <= d < v["offset"] for d in a)]
            ctx = [k for k, v in ref if any(v["onset"] <= d < v["offset"] for d in c)]
            owned = [k for k, _ in ref if assignments[tid].get(k) == index]
            on = [k for k, v in ref if any(abs(d - v["onset"]) <= step * .5 + 1e-8 for d in o)]
            complete = track["label_policy"] == "complete" and len(a) == 4
            category = ("assigned_current_attack" if owned else (
                ("known_local_sustain" if max(track["events"][k]["onset"] for k in active) < t - .05
                 else "known_local_other_attack") if active else (
                    "known_context_only" if ctx else "complete_inactive" if complete else "unknown")))
            per_pitch[pitch] = {"category": category, "active_event_ids": active, "context_event_ids": ctx,
                               "assigned_event_ids": owned, "onset_frame_event_ids": on,
                               "complete_local_mask": complete, "activity_positive": bool(active),
                               "current_group_attack_positive": bool(owned), "cached_onset_label_positive": bool(on)}
        if track["label_policy"] == "complete":
            tensor = dense_targets(track, t, times + recipe["pre_onset_seconds"], recipe)
            ix = [14, 15, 16, 17]
            for pitch, value in per_pitch.items():
                assert value["activity_positive"] == bool((tensor["dense_pitch"][ix, pitch - 40] *
                                                           tensor["pitch_mask"][ix, pitch - 40]).any())
                assert value["complete_local_mask"] == bool(tensor["pitch_mask"][ix, pitch - 40].all())
        states[index] = per_pitch
        return per_pitch

    def harmonic_matches(index, pitch):
        ex = examples[index]
        track = tracks[ex["track_id"]]
        roots = []
        for p, v in annotations(index).items():
            roots += [(p, "reference_activity", i) for i in v["active_event_ids"]]
        at = [ex["onset"] + d for d in local if 0 <= ex["onset"] + d < track["duration"] and
              not masked(ex["onset"] + d, track["excluded_ranges"]) and
              not masked(ex["onset"] + d, track["unknown_string_intervals"])]
        for i, e in enumerate(candidates[ex["track_id"]]):
            if any(e["onset"] <= t < e["offset"] for t in at):
                roots.append((int(e["pitch"]), "candidate_activity", i))
        result = []
        for p, label, i in roots:
            if p == pitch:
                continue
            for h in (2, 3, 4, 5, 6):
                for sign in (-1, 1):
                    cents = 100 * (pitch - p - sign * 12 * math.log2(h))
                    if abs(cents) <= 35:
                        result.append({"root_pitch": p, "source": label, "event_index": i,
                                       "harmonic": h, "direction": sign, "cents": cents})
        return sorted(result, key=lambda v: (abs(v["cents"]), v["source"] != "reference_activity",
                                             v["harmonic"], v["root_pitch"], v["event_index"]))

    id_sets = {s: set(ids) for s, ids in plan["subsets"].items()}
    scores = {(r["subset"], r["arm"], r["index"]): r for r in rows(HEAD / "groups.jsonl")
              if r["index"] in id_sets[r["subset"]]}
    target_rows = rows(RUN / "targets.jsonl")
    observed_targets = set()
    reconstructed = {}
    for r in target_rows:
        s, arm, index, p = r["subset"], r["arm"], r["index"], r["pitch"]
        ex, source_score = examples[index], scores[(s, arm, index)]
        assert p in ex["target_pitches"] and (s, arm, index, p) not in observed_targets
        observed_targets.add((s, arm, index, p))
        compare(r["target_state"], annotations(index)[p])
        assert r["score"] == source_score["dense_local"][p - 40]
        assert r["onset_score"] == source_score["onset_local"][p - 40]
        absent = set(range(40, 89)) - set(ex["candidate_pitches"]) - set(ex["target_pitches"])
        order = sorted(absent, key=lambda p: (-source_score["dense_local"][p - 40], p))
        remove = sorted(p for p in absent if annotations(index)[p]["category"] in (
            "known_local_sustain", "known_local_other_attack", "known_context_only"))
        assert remove == r["oracle_removed_pitches"]
        assert [v["pitch"] for v in r["competitors"]] == order[:3]
        for competitor in r["competitors"]:
            q = competitor["pitch"]
            assert competitor["dense_score"] == source_score["dense_local"][q - 40]
            assert competitor["onset_score"] == source_score["onset_local"][q - 40]
            compare(competitor["state"], annotations(index)[q])
            compare(competitor["harmonic_relations"], harmonic_matches(index, q))
        rank = sorted(absent | {p}, key=lambda q: (-source_score["dense_local"][q - 40], q)).index(p) + 1
        oracle_rank = sorted((absent - set(remove)) | {p},
                             key=lambda q: (-source_score["dense_local"][q - 40], q)).index(p) + 1
        assert r["rank"] == rank and r["oracle_rank"] == oracle_rank
        blocked = source_score["dense_local"][order[0] - 40] > r["score"]
        assert r["blocked"] == blocked
        first = r["competitors"][0]
        rel = first["harmonic_relations"]
        relation = "no_relation" if not rel else "upper_harmonic" if rel[0]["direction"] == 1 else "lower_harmonic_relation"
        for source in ("all", r["source"]):
            v = reconstructed.setdefault((s, arm, source), dict(targets=0, blocked=0, top1=0, oracle_top1=0,
                strongest_categories=Counter(), blocked_categories=Counter(), blocked_relations=Counter(), intervals=Counter()))
            for k, x in (("targets", 1), ("blocked", blocked), ("top1", rank == 1), ("oracle_top1", oracle_rank == 1)):
                v[k] += x
            v["strongest_categories"][first["state"]["category"]] += 1
            v["intervals"][str(first["pitch"] - p)] += 1
            if blocked:
                v["blocked_categories"][first["state"]["category"]] += 1
                v["blocked_relations"][relation] += 1
    expected_targets = {(s, arm, i, p) for s, ids in plan["subsets"].items() for arm in plan["arms"]
                        for i in ids for p in examples[i]["target_pitches"]}
    assert observed_targets == expected_targets
    for (s, arm, source), v in reconstructed.items():
        compare(dict(v), summary["target_stats"][s][arm][source])

    controls = rows(RUN / "complete-predictions.jsonl")
    predicted_cells = {(r["subset"], r["arm"], r["index"], r["pitch"]): r for r in controls}
    assert len(predicted_cells) == len(controls)
    activity = {}
    checked_cells = set()
    for (s, arm, index), r in scores.items():
        ex = examples[index]
        track = tracks[ex["track_id"]]
        if track["label_policy"] != "complete":
            continue
        for pitch, v in annotations(index).items():
            if pitch in ex["candidate_pitches"] or not v["complete_local_mask"]:
                continue
            predicted = r["dense_local"][pitch - 40] >= .5
            truth = v["activity_positive"]
            key = (s, arm, index, pitch)
            relation = None
            if predicted:
                checked_cells.add(key)
                compare(predicted_cells[key]["state"], v)
                related = harmonic_matches(index, pitch)
                compare(predicted_cells[key]["harmonic_relations"], related)
                relation = "no_relation" if not related else (
                    "upper_harmonic" if related[0]["direction"] == 1 else "lower_harmonic_relation")
            for source in ("all", track["source"]):
                out = activity.setdefault((s, arm, source), dict(groups=set(), cells=0, positives=0,
                    tp=0, fp=0, fn=0, tn=0, predicted_categories=Counter(), false_positive_relations=Counter(),
                    current_attack_tp=0))
                out["groups"].add(index)
                out["cells"] += 1
                out["positives"] += truth
                out["tp" if predicted and truth else "fp" if predicted else "fn" if truth else "tn"] += 1
                if predicted:
                    out["predicted_categories"][v["category"]] += 1
                    out["current_attack_tp"] += v["current_group_attack_positive"]
                    if not truth:
                        out["false_positive_relations"][relation] += 1
    assert checked_cells == predicted_cells.keys()
    previous = read(SOURCE / "local-activity-controls.json")
    for (s, arm, source), v in activity.items():
        v["groups"] = len(v["groups"])
        compare(v, summary["activity_stats"][s][arm][source])
        for k in ("groups", "tp", "fp", "fn", "tn", "positives"):
            assert v[k] == previous["subsets"][s][arm][source][k]

    onset_rows, onset_counts = rows(RUN / "target-onsets.jsonl"), {}
    expected_onsets = []
    for s, ids in plan["subsets"].items():
        for index in ids:
            ex = examples[index]
            track = tracks[ex["track_id"]]
            for pitch in ex["target_pitches"]:
                a = annotations(index)[pitch]
                for event_id in a["assigned_event_ids"]:
                    ev = track["events"][event_id]
                    dt = ev["onset"] - ex["onset"]
                    expected_onsets.append({"index": index, "subset": s, "source": track["source"], "pitch": pitch,
                        "event_index": event_id, "delta_seconds": dt,
                        "cached_attack_frames_cover": bool((np.abs(attack - dt) <= step / 2 + 1e-8).any()),
                        "local_activity_frames_cover": bool(((ex["onset"] + local >= ev["onset"]) &
                                                            (ex["onset"] + local < ev["offset"])).any())})
                for label in ("all", track["source"]):
                    out = onset_counts.setdefault((s, label), dict(targets=0, targets_with_cached_onset_label=0,
                                                                   assigned_events=0, covered_events=0))
                    out["targets"] += 1
                    out["targets_with_cached_onset_label"] += a["cached_onset_label_positive"]
                    out["assigned_events"] += len(a["assigned_event_ids"])
                    out["covered_events"] += sum(bool((np.abs(attack - (track["events"][i]["onset"] -
                                                   ex["onset"])) <= step / 2 + 1e-8).any())
                                                   for i in a["assigned_event_ids"])
    def ordering(r):
        return (r["subset"], r["index"], r["pitch"], r["event_index"])

    compare(sorted(expected_onsets, key=ordering), sorted(onset_rows, key=ordering))
    for (s, source), v in onset_counts.items():
        compare(v, summary["onset_coverage"][s][source])

    acoustic = rows(RUN / "acoustic.jsonl")
    assert {r["index"] for r in acoustic} == {i for i in plan["subsets"]["internal"] if examples[i]["target_pitches"]}
    spectrum_lookup = {}
    for item in acoustic:
        ex = examples[item["index"]]
        track = tracks[ex["track_id"]]
        path = project_path(ROOT / track["audio"])
        assert item["audio_sha256"] == track["audio_sha256"]
        info = sf.info(path)
        for name, spans in plan["spectral_windows"].items():
            lo, hi = (round((ex["onset"] + d) * info.samplerate) for d in spans)
            start, stop = max(0, lo), min(hi, info.frames)
            expected = {"available": False, "truncated": True}
            if stop > start:
                sample, rate = sf.read(path, start=start, frames=stop - start, always_2d=True, dtype="float32")
                mono = sample.mean(axis=1).astype("float64")
                hann = .5 - .5 * np.cos(2 * np.pi * np.arange(len(mono)) / (len(mono) - 1))
                size = 32768
                while size < len(mono):
                    size *= 2
                magnitude = np.abs(np.fft.rfft(mono * hann, size)) / max(float(hann.sum()), 1e-12)
                frequencies = np.arange(size // 2 + 1) * rate / size
                peak = float(max(magnitude[(frequencies >= 70) & (frequencies <= 2200)]))
                bands = []
                for pitch in range(40, 89):
                    target_hz = 440 * 2 ** ((pitch - 69) / 12)
                    locations = np.flatnonzero((frequencies >= target_hz / 2 ** (35 / 1200)) &
                                              (frequencies <= target_hz * 2 ** (35 / 1200)))
                    k = int(locations[np.argmax(magnitude[locations])])
                    amp = float(magnitude[k])
                    bands.append({"amplitude": amp, "relative_db": 20 * math.log10(max(amp, 1e-12) /
                                  max(peak, 1e-12)), "peak_hz": float(frequencies[k])})
                expected = dict(available=True, truncated=lo != start or hi != stop, samples=len(mono),
                                sample_rate=rate, nfft=size, rms=float(np.sqrt(np.dot(mono, mono) / len(mono))),
                                bands=bands)
            compare(expected, item["windows"][name])
        spectrum_lookup[item["index"]] = item["windows"]
    spectra = {}
    for r in target_rows:
        if r["subset"] != "internal":
            continue
        p = r["competitors"][0]["pitch"]
        pre, post = (spectrum_lookup[r["index"]][name] for name in ("pre", "post"))
        visible = post["available"] and post["rms"] >= 1e-5 and post["bands"][p - 40]["relative_db"] >= -30
        rise = None if not (pre["available"] and post["available"]) else 20 * math.log10(
            max(post["bands"][p - 40]["amplitude"], 1e-12) / max(pre["bands"][p - 40]["amplitude"], 1e-12))
        compare(r["strongest_acoustic"], dict(visible_band_energy=visible, rise_db=rise,
                                            energy_rise=rise is not None and rise >= 6,
                                            truncated=pre["truncated"] or post["truncated"]))
        for source in ("all", r["source"]):
            v = spectra.setdefault((r["arm"], source), dict(targets=0, visible=0, rise=0, blocked=0,
                                                           blocked_visible=0, truncated=0))
            v["targets"] += 1
            v["visible"] += visible
            v["rise"] += rise is not None and rise >= 6
            v["blocked"] += r["blocked"]
            v["blocked_visible"] += r["blocked"] and visible
            v["truncated"] += pre["truncated"] or post["truncated"]
    for (arm, source), v in spectra.items():
        compare(v, summary["spectral_stats"][arm][source])
    audio_tracks = {r["track_id"] for r in acoustic}
    for tid in audio_tracks:
        assert digests(ROOT / tracks[tid]["audio"])["sha256"] == tracks[tid]["audio_sha256"]
    assert summary["target_rows"] == len(target_rows) == 1570
    assert summary["control_prediction_rows"] == len(controls)
    assert summary["acoustic_groups"] == len(acoustic)
    assert summary["audio_tracks_verified"] == len(audio_tracks)
    assert summary["candidate_tracks_verified"] == len(candidates)
    assert summary["score_group_rows"] == len(scores) == 23160
    for name, sha in plan["artifact_sha256"].items():
        assert digests(ROOT / name)["sha256"] == sha
    outputs = {n: digests(RUN / n)["sha256"] for n in (
        "plan.json", "summary.json", "targets.jsonl", "complete-predictions.jsonl", "target-onsets.jsonl", "acoustic.jsonl")}
    verification = dict(passed=True, independent_target_rows=len(target_rows), independent_score_rows=len(scores),
                        independent_complete_prediction_cells=len(controls), complete_label_tensor_groups=len(
                            {i for _, _, i in scores if tracks[examples[i]["track_id"]]["label_policy"] == "complete"}),
                        independent_onset_event_rows=len(onset_rows), independent_acoustic_groups=len(acoustic),
                        original_inputs_hashes_unchanged=True, output_sha256=outputs,
                        elapsed_seconds=time.monotonic() - started)
    write_json(RUN / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
