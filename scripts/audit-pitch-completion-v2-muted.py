#!/usr/bin/env python3
"""Preregistered temporal acoustics; no training, inference, or relabeling."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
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
from stringtrace_ml.pitch_completion_v2_inputs import write_lines

SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
OLD = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
PAIR = ROOT / "apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1"
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-muted-v1"
DOC = ROOT / "pitch-completion-v2-muted-preregistration.md"
ARMS = ("budget", "budget_p1")
WINDOWS = {"pre": [-.16, -.02], "early": [0, .14], "local": [.02, .16],
           "middle": [.14, .28], "late": [.28, .42]}
TIMES = np.arange(-38, 99, dtype=np.float64) * .005


def read(p):
    return json.loads(project_path(p).read_text())


def rows(p):
    return [json.loads(v) for v in project_path(p).read_text().splitlines() if v.strip()]


def db(a, b):
    return float(20 * np.log10(max(float(a), 1e-12) / max(float(b), 1e-12)))


def percentile(v):
    a = [x for x in v if x is not None]
    return {"n": len(a), "median": float(np.median(a)) if a else None,
            "q25": float(np.percentile(a, 25)) if a else None,
            "q75": float(np.percentile(a, 75)) if a else None}


def mask(t, spans):
    return any((s["start"] <= t < s["end"]) if isinstance(s, dict) else s[0] <= t < s[1] for s in spans)


def freeze():
    assert not RUN.exists(), "Preserve previous run"
    assert read(OLD / "verification.json")["passed"]
    assert read(SOURCE / "verification.json")["passed"]
    internal = [r for r in rows(OLD / "targets.jsonl") if r["subset"] == "internal"]
    population = sorted({r["index"] for r in internal})
    assert len(population) == 150 and len(internal) == 300
    paths = [SOURCE / n for n in ("contract.json", "tracks.jsonl", "examples.jsonl", "recipe.json", "verification.json")]
    paths += [OLD / n for n in ("plan.json", "targets.jsonl", "acoustic.jsonl", "target-onsets.jsonl",
                               "verification.json", "descriptive-supplement.json")]
    paths += [HEAD / n for n in ("groups.jsonl", "verification.json")]
    paths += [PAIR / n for n in ("budget-recovery.pt", "budget_p1-recovery.pt")]
    paths += [DOC, Path(__file__).resolve(), ROOT / "scripts/verify-pitch-completion-v2-muted.py"]
    plan = {"kind": "palm-mute-temporal-acoustics-v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "indices": population, "arms": list(ARMS), "windows": WINDOWS,
            "envelope_centers": TIMES.tolist(), "envelope_window_seconds": .01,
            "onset_search": [-.06, .06], "peak_search": [0, .1],
            "decay_db": [12, 20], "decay_hold_seconds": .03,
            "band_cents": 35, "wide_band_cents": 100, "visibility_db": -30, "minimum_rms": 1e-5,
            "artifact_sha256": {str(p.relative_to(ROOT)): digests(p)["sha256"] for p in paths},
            "training": False, "inference": False, "threshold_selection": False,
            "independent_generalization": False, "production_admitted": False}
    RUN.mkdir(parents=True)
    write_json(RUN / "plan.json", plan)
    print(json.dumps({"frozen": True, "groups": len(population)}, ensure_ascii=False))


def check_plan():
    plan = read(RUN / "plan.json")
    for name, sha in plan["artifact_sha256"].items():
        assert digests(ROOT / name)["sha256"] == sha, name
    contract = read(SOURCE / "contract.json")
    for name, sha in contract["files"].items():
        assert digests(SOURCE / name)["sha256"] == sha, name
    assert plan["windows"] == WINDOWS and plan["envelope_centers"] == TIMES.tolist()
    return plan


def segment(values, rate, origin, anchor, left, right):
    first, last = round((anchor + left) * rate), round((anchor + right) * rate)
    a, b = max(0, first - origin), min(len(values), last - origin)
    available = b > a
    return (values[a:b] if available else np.array([], dtype=np.float64),
            not available or origin + a != first or origin + b != last)


def temporal(values, rate, origin, anchor):
    envelope, truncated = [], False
    for t in TIMES:
        v, bad = segment(values, rate, origin, anchor, t - .005, t + .005)
        assert len(v), "No available envelope samples"
        envelope.append(float(np.sqrt(np.mean(v ** 2))))
        truncated |= bad
    envelope = np.asarray(envelope)
    pre, bad = segment(values, rate, origin, anchor, -.16, -.02)
    baseline = float(np.sqrt(np.mean(pre ** 2)))
    truncated |= bad
    power = envelope ** 2
    search = np.flatnonzero((TIMES >= -.06 - 1e-10) & (TIMES <= .06 + 1e-10))
    increments = power[search] - power[search - 2]
    at = int(search[np.argmax(increments)])
    peaks = np.flatnonzero((TIMES >= 0) & (TIMES <= .1 + 1e-10))
    peak_at = int(peaks[np.argmax(envelope[peaks])])
    peak = float(envelope[peak_at])
    rise, from_pre = db(envelope[at], envelope[at - 2]), db(envelope[at], baseline)
    reliable = bool(power[at] > power[at - 2] and rise >= 3 and from_pre >= 6 and
                    db(envelope[at], peak) >= -12 and envelope[at] >= 1e-5 and not truncated)
    crossings = {}
    for level in (12, 20):
        crossing = None
        for k in range(peak_at + 1, len(envelope) - 6):
            if peak >= 1e-5 and np.all(envelope[k:k + 7] <= peak * 10 ** (-level / 20)):
                crossing = float(TIMES[k])
                break
        crossings[str(level)] = {"time_seconds": crossing,
                                 "duration_from_peak_seconds": None if crossing is None else crossing - float(TIMES[peak_at]),
                                 "censored": crossing is None}
    window_rms = {}
    for name, bounds in (("early", [.02, .16]), ("late", [.20, .34])):
        v, bad = segment(values, rate, origin, anchor, *bounds)
        window_rms[name] = float(np.sqrt(np.mean(v ** 2)))
        truncated |= bad
    fit = (TIMES >= .02 - 1e-10) & (TIMES <= .20 + 1e-10)
    slope = float(np.polyfit(TIMES[fit], 20 * np.log10(np.maximum(envelope[fit], 1e-12)), 1)[0])
    return {"centers_seconds": TIMES.tolist(), "rms": envelope.tolist(), "truncated": bool(truncated),
            "pre_rms": baseline, "attack_proxy_seconds": float(TIMES[at]),
            "attack_rise_10ms_db": rise, "attack_over_pre_db": from_pre, "attack_reliable": reliable,
            "peak_seconds": float(TIMES[peak_at]), "peak_rms": peak, "decay": crossings,
            "early_rms": window_rms["early"], "late_rms": window_rms["late"],
            "late_over_early_db": db(window_rms["late"], window_rms["early"]),
            "slope_db_per_second": slope}


def spectral(values, rate, origin, anchor, bounds, pitch):
    v, bad = segment(values, rate, origin, anchor, *bounds)
    assert len(v), "Unavailable spectrum"
    w = np.hanning(len(v))
    nfft = max(32768, 2 ** math.ceil(math.log2(len(v))))
    amplitude = np.abs(np.fft.rfft(v * w, nfft)) / max(float(w.sum()), 1e-12)
    hz = np.fft.rfftfreq(nfft, 1 / rate)
    broad = (hz >= 70) & (hz <= 2200)
    strongest = float(amplitude[broad].max())

    def band(center, cents):
        ix = np.flatnonzero((hz >= center * 2 ** (-cents / 1200)) &
                            (hz <= center * 2 ** (cents / 1200)))
        if not len(ix):
            return {"available": False}
        k = int(ix[np.argmax(amplitude[ix])])
        return {"available": True, "amplitude": float(amplitude[k]), "peak_hz": float(hz[k]),
                "relative_db": db(amplitude[k], strongest)}

    bands = [band(440 * 2 ** ((p - 69) / 12), 35) for p in range(40, 89)]
    assert all(b["available"] for b in bands)
    center = 440 * 2 ** ((pitch - 69) / 12)
    wide = band(center, 100)
    wide["peak_cents_from_nominal"] = float(1200 * math.log2(wide["peak_hz"] / center))
    harmonics = [band(h * center, 35) for h in range(2, 7)]
    power = amplitude ** 2
    low = float(power[broad].sum())
    high = float(power[(hz >= 3000) & (hz <= 8000)].sum())
    flatness = float(np.exp(np.mean(np.log(np.maximum(power[broad], 1e-24)))) /
                     max(float(np.mean(power[broad])), 1e-24))
    fundamental = bands[pitch - 40]["amplitude"]
    harmonic_ratio = db(math.sqrt(sum(b.get("amplitude", 0) ** 2 for b in harmonics)), fundamental)
    return {"truncated": bad, "samples": len(v), "sample_rate": rate, "nfft": nfft,
            "rms": float(np.sqrt(np.mean(v ** 2))), "bands": bands, "wide_target": wide,
            "harmonics": harmonics, "harmonic_over_fundamental_db": harmonic_ratio,
            "high_over_low_power_db": float(10 * np.log10(max(high, 1e-24) / max(low, 1e-24))),
            "high_band_truncated": rate / 2 < 8000, "spectral_flatness": flatness}


def visible(window, pitch):
    return bool(not window["truncated"] and window["rms"] >= 1e-5 and
                window["bands"][pitch - 40]["relative_db"] >= -30)


def acoustic_rank(window, pitch, candidate_pitches):
    absent = set(range(40, 89)) - set(candidate_pitches) - {pitch}
    value = window["bands"][pitch - 40]["amplitude"]
    return 1 + sum(window["bands"][p - 40]["amplitude"] > value for p in absent)


def aggregate(records, pairs):
    out = {}
    for label in sorted({r["technique"] for r in records} | {"all"}):
        rr = records if label == "all" else [r for r in records if r["technique"] == label]
        indices = {r["index"] for r in rr}
        state = {"targets": len(rr), "tracks": len({r["track_id"] for r in rr}),
                 "pitch": percentile([r["pitch"] for r in rr]),
                 "reference_group_delta_ms": percentile([r["reference_group_delta_seconds"] * 1000 for r in rr]),
                 "reliable_attack": sum(r["temporal"]["attack_reliable"] for r in rr),
                 "reliable_attack_abs_over_20ms": sum(r["temporal"]["attack_reliable"] and
                                                     abs(r["temporal"]["attack_proxy_seconds"]) > .020001 for r in rr),
                 "attack_ms": percentile([r["temporal"]["attack_proxy_seconds"] * 1000 for r in rr
                                          if r["temporal"]["attack_reliable"]]),
                 "late_over_early_db": percentile([r["temporal"]["late_over_early_db"] for r in rr]),
                 "slope_db_per_second": percentile([r["temporal"]["slope_db_per_second"] for r in rr]),
                 "decay": {str(level): {"observed": sum(not r["temporal"]["decay"][str(level)]["censored"] for r in rr),
                                       "time_ms_observed_only": percentile([None if r["temporal"]["decay"][str(level)][
                                           "time_seconds"] is None else 1000 * r["temporal"]["decay"][str(level)]["time_seconds"]
                                           for r in rr])} for level in (12, 20)},
                 "other_reference_attacks_post": sum(bool(r["other_reference_attacks_post"]) for r in rr),
                 "truncated": sum(r["temporal"]["truncated"] or any(w["truncated"] for a in r["spectra"].values()
                                                                  for w in a.values()) for r in rr),
                 "masked": sum(r["masked_window"] for r in rr),
                 "spectra": {}, "arms": {}}
        for anchor in ("group", "reference"):
            state["spectra"][anchor] = {}
            for window in WINDOWS:
                data = [r["spectra"][anchor][window] for r in rr]
                state["spectra"][anchor][window] = {
                    "target_visible": sum(visible(w, r["pitch"]) for r, w in zip(rr, data)),
                    "acoustic_top1": sum(acoustic_rank(w, r["pitch"], r["candidate_pitches"]) == 1 for r, w in zip(rr, data)),
                    "harmonic_over_fundamental_db": percentile([w["harmonic_over_fundamental_db"] for w in data]),
                    "high_over_low_power_db": percentile([w["high_over_low_power_db"] for w in data]),
                    "flatness": percentile([w["spectral_flatness"] for w in data]),
                    "wide_target_abs_cents": percentile([abs(w["wide_target"]["peak_cents_from_nominal"]) for w in data])}
        for arm in ARMS:
            pp = [p for p in pairs if p["arm"] == arm and p["index"] in indices]
            assert len(pp) == len(rr)
            state["arms"][arm] = {"blocked": sum(p["blocked"] for p in pp),
                                 "cached_local_top1": sum(p["cached_local_rank"] == 1 for p in pp),
                                 "cached_nearest_top1": sum(p["cached_nearest_rank"] == 1 for p in pp),
                                 "windows": {}}
            for anchor in ("group", "reference"):
                state["arms"][arm]["windows"][anchor] = {}
                for window in WINDOWS:
                    vv = [p["windows"][anchor][window] for p in pp]
                    state["arms"][arm]["windows"][anchor][window] = {
                        "competitor_visible": sum(v["competitor_visible"] for v in vv),
                        "blocked_target_stronger": sum(p["blocked"] and v["competitor_over_target_db"] < 0
                                                       for p, v in zip(pp, vv)),
                        "blocked_target_stronger_6db": sum(p["blocked"] and v["competitor_over_target_db"] <= -6
                                                           for p, v in zip(pp, vv)),
                        "competitor_over_target_db": percentile([v["competitor_over_target_db"] for v in vv])}
        out[label] = state
    strata = defaultdict(list)
    for r in records:
        if r["technique"] in ("palm-mute", "pick"):
            strata[tuple(r["match_key"])].append(r)
    matched = []
    for key, rr in sorted(strata.items()):
        by = {tech: [r for r in rr if r["technique"] == tech] for tech in ("palm-mute", "pick")}
        if all(by.values()):
            matched.append({"key": list(key), "groups": {t: len(v) for t, v in by.items()},
                            "late_over_early_db": {t: percentile([r["temporal"]["late_over_early_db"] for r in v])
                                                   for t, v in by.items()},
                            "early_target_visible": {t: sum(visible(r["spectra"]["reference"]["early"], r["pitch"]) for r in v)
                                                     for t, v in by.items()}})
    return {"techniques": out, "matched_strata": matched,
            "register_counts": {tech: dict(Counter(str((r["pitch"] - 40) // 12) for r in records
                                                   if r["technique"] == tech)) for tech in out if tech != "all"}}


def run():
    started = time.monotonic()
    plan = check_plan()
    assert not (RUN / "summary.json").exists(), "Preserve completed evidence"
    tracks = {t["track_id"]: t for t in rows(SOURCE / "tracks.jsonl")}
    examples = rows(SOURCE / "examples.jsonl")
    old = {(r["index"], r["arm"]): r for r in rows(OLD / "targets.jsonl") if r["subset"] == "internal"}
    cached = {(r["index"], r["arm"]): r for r in rows(HEAD / "groups.jsonl")
              if r["subset"] == "internal" and r["index"] in plan["indices"]}
    acoustic, pairs, verified_audio, verified_candidates = [], [], set(), set()
    for index in plan["indices"]:
        ex = examples[index]
        track = tracks[ex["track_id"]]
        target = old[index, "budget"]
        assert len(ex["target_pitches"]) == 1
        ids = target["target_state"]["assigned_event_ids"]
        assert len(ids) == 1
        event = track["events"][ids[0]]
        pitch, anchor = ex["target_pitches"][0], event["onset"]
        assert pitch == event["sounding_pitch"] == target["pitch"]
        path = project_path(ROOT / track["audio"])
        tid = track["track_id"]
        if tid not in verified_audio:
            assert digests(path)["sha256"] == track["audio_sha256"]
            verified_audio.add(tid)
            if track["candidate_cache"]:
                assert digests(ROOT / track["candidate_cache"])["sha256"] == track["candidate_sha256"]
                verified_candidates.add(tid)
        info = sf.info(path)
        first = max(0, round((min(anchor, ex["onset"]) - .20) * info.samplerate))
        last = min(info.frames, round((max(anchor, ex["onset"]) + .50) * info.samplerate))
        data, rate = sf.read(path, start=first, frames=last - first, dtype="float32", always_2d=True)
        values = data.astype(np.float64).mean(axis=1)
        assert np.isfinite(values).all() and rate == info.samplerate
        spectra = {name: {w: spectral(values, rate, first, at, bounds, pitch) for w, bounds in WINDOWS.items()}
                   for name, at in (("group", ex["onset"]), ("reference", anchor))}
        provenance = track["provenance"]
        key = [str(provenance.get(n, "unknown")) for n in ("player_id", "guitar_id", "playing_intensity")]
        key += [str((pitch - 40) // 12)]
        lo, hi = min(anchor, ex["onset"]) - .20, max(anchor, ex["onset"]) + .50
        spans = track["excluded_ranges"] + track["unknown_string_intervals"]
        masked = any(mask(lo + k / rate, spans) for k in range(round((hi - lo) * rate))) if spans else False
        other = [i for i, e in enumerate(track["events"]) if i != ids[0] and
                 anchor < e["onset"] < anchor + .5 and e.get("positive_label_valid", True)]
        record = {"index": index, "track_id": tid, "source": track["source"], "label_policy": track["label_policy"],
                  "audio_sha256": track["audio_sha256"], "sample_rate": rate, "event_index": ids[0], "pitch": pitch,
                  "candidate_pitches": ex["candidate_pitches"], "technique": event.get("technique", "unknown"),
                  "match_key": key, "reference_onset": anchor, "group_onset": ex["onset"],
                  "reference_group_delta_seconds": anchor - ex["onset"],
                  "reference_duration_seconds": event["offset"] - anchor,
                  "masked_window": masked, "other_reference_attacks_post": other,
                  "temporal": temporal(values, rate, first, anchor), "spectra": spectra}
        acoustic.append(record)
        for arm in ARMS:
            old_r, score = old[index, arm], cached[index, arm]
            q = old_r["competitors"][0]["pitch"]
            assert old_r["score"] == score["dense_local"][pitch - 40]
            absent = set(range(40, 89)) - set(ex["candidate_pitches"]) - {pitch}
            near_rank = 1 + sum(score["dense_nearest"][p - 40] > score["dense_nearest"][pitch - 40] for p in absent)
            p = {"index": index, "arm": arm, "pitch": pitch, "competitor": q, "technique": record["technique"],
                 "competitor_reference_category": old_r["competitors"][0]["state"]["category"],
                 "blocked": old_r["blocked"], "cached_local_rank": old_r["rank"], "cached_nearest_rank": near_rank,
                 "windows": {}}
            for name, windows in spectra.items():
                p["windows"][name] = {
                    w: {"target_visible": visible(v, pitch), "competitor_visible": visible(v, q),
                        "competitor_over_target_db": db(v["bands"][q - 40]["amplitude"], v["bands"][pitch - 40]["amplitude"])}
                    for w, v in windows.items()}
            pairs.append(p)
    summary = aggregate(acoustic, pairs)
    summary |= {"audio_tracks_verified": len(verified_audio), "candidate_tracks_verified": len(verified_candidates),
                "groups": len(acoustic), "paired_records": len(pairs), "elapsed_seconds": time.monotonic() - started,
                "plan_sha256": digests(RUN / "plan.json")["sha256"],
                "independent_generalization": False, "training": False, "inference": False}
    write_lines(RUN / "acoustic.jsonl", acoustic)
    write_lines(RUN / "pairs.jsonl", pairs)
    summary["output_sha256"] = {n: digests(RUN / n)["sha256"] for n in ("acoustic.jsonl", "pairs.jsonl")}
    write_json(RUN / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("groups", "paired_records", "audio_tracks_verified", "elapsed_seconds")}))


def controls():
    assert not (RUN / "controls.json").exists()
    results = []
    for rate in (22050, 48000):
        origin = round(-.20 * rate)
        t = (np.arange(round(.71 * rate)) + origin) / rate
        frequency = 440 * 2 ** ((64 - 69) / 12)
        for kind in ("decay", "sustain", "silence"):
            age = t - .015
            env = (age >= 0).astype(float) * .3
            if kind == "decay":
                env *= np.exp(-np.maximum(age, 0) / .060)
            if kind == "silence":
                env *= 0
            signal = env * np.sin(2 * np.pi * frequency * t)
            temp = temporal(signal, rate, origin, 0)
            spec = spectral(signal, rate, origin, 0, WINDOWS["early"], 64)
            if kind == "silence":
                assert not temp["attack_reliable"] and temp["decay"]["20"]["censored"]
            else:
                assert temp["attack_reliable"] and abs(temp["attack_proxy_seconds"] - .015) <= .010001
                assert visible(spec, 64)
                assert spec["bands"][24]["amplitude"] > spec["bands"][12]["amplitude"]
                if kind == "decay":
                    assert .14 <= temp["decay"]["20"]["time_seconds"] <= .19
                    assert temp["late_over_early_db"] < -18
                else:
                    assert temp["decay"]["20"]["censored"] and abs(temp["late_over_early_db"]) < .5
            results.append({"sample_rate": rate, "kind": kind, "temporal": temp, "spectrum": spec})
    write_json(RUN / "controls.json", {"passed": True, "cases": results})
    print(json.dumps({"controls_passed": True, "cases": len(results)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "run", "controls"))
    args = parser.parse_args()
    {"freeze": freeze, "run": run, "controls": controls}[args.mode]()
