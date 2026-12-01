#!/usr/bin/env python3
"""Independent sample-domain recomputation; never import the producer."""
# ruff: noqa: E402
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import project_path, write_json

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-muted-v1"
SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
OLD = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
HEAD = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"


def read(path):
    return json.loads(project_path(path).read_text())


def lines(path):
    with project_path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with project_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for key in a:
            try:
                same(a[key], b[key])
            except AssertionError as error:
                raise AssertionError(f"{key}: {error}") from error
    elif isinstance(a, list):
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            try:
                same(x, y)
            except AssertionError as error:
                raise AssertionError(f"[{i}]: {error}") from error
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7), (a, b)
    else:
        assert a == b, (a, b)


def ratio(a, b):
    return 20 * math.log10(max(float(a), 1e-12) / max(float(b), 1e-12))


def stats(v):
    a = np.array([x for x in v if x is not None])
    if not len(a):
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q = np.quantile(a, [.25, .5, .75])
    return {"n": len(a), "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2])}


def crop(audio, rate, offset, t, a, b):
    start, end = round((t + a) * rate), round((t + b) * rate)
    left, right = max(start, offset), min(end, offset + len(audio))
    assert right > left
    return audio[left - offset:right - offset], left != start or right != end


def envelope(audio, rate, offset, t):
    times = [k / 200 for k in range(-38, 99)]
    energies = []
    clipped = False
    for center in times:
        v, bad = crop(audio, rate, offset, t, center - .005, center + .005)
        energies.append(float(np.mean(v * v)))
        clipped |= bad
    rms = np.sqrt(energies)
    pre, bad = crop(audio, rate, offset, t, -.16, -.02)
    clipped |= bad
    baseline = float(np.linalg.norm(pre) / math.sqrt(len(pre)))
    attack_ids = [i for i, at in enumerate(times) if -.06000001 <= at <= .06000001]
    attack = max(attack_ids, key=lambda i: energies[i] - energies[i - 2])
    peak_ids = [i for i, at in enumerate(times) if 0 <= at <= .10000001]
    peak_id = max(peak_ids, key=lambda i: rms[i])
    peak = float(rms[peak_id])
    rise, over = ratio(rms[attack], rms[attack - 2]), ratio(rms[attack], baseline)
    reliable = bool(energies[attack] > energies[attack - 2] and rise >= 3 and over >= 6 and
                    ratio(rms[attack], peak) >= -12 and rms[attack] >= 1e-5 and not clipped)
    decay = {}
    for level in (12, 20):
        crossing = next((times[i] for i in range(peak_id + 1, len(times) - 6) if peak >= 1e-5 and
                         all(rms[j] <= peak * 10 ** (-level / 20) for j in range(i, i + 7))), None)
        decay[str(level)] = {"time_seconds": crossing,
                             "duration_from_peak_seconds": None if crossing is None else crossing - times[peak_id],
                             "censored": crossing is None}
    re = {}
    for name, a, b in (("early", .02, .16), ("late", .2, .34)):
        v, bad = crop(audio, rate, offset, t, a, b)
        re[name] = float(np.sqrt((v * v).sum() / len(v)))
        clipped |= bad
    fit_ids = [i for i, at in enumerate(times) if .01999999 <= at <= .20000001]
    x = np.array([times[i] for i in fit_ids])
    y = np.array([20 * math.log10(max(rms[i], 1e-12)) for i in fit_ids])
    slope = float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))
    return {"centers_seconds": times, "rms": rms.tolist(), "truncated": bool(clipped),
            "pre_rms": baseline, "attack_proxy_seconds": times[attack], "attack_rise_10ms_db": rise,
            "attack_over_pre_db": over, "attack_reliable": reliable, "peak_seconds": times[peak_id],
            "peak_rms": peak, "decay": decay, "early_rms": re["early"], "late_rms": re["late"],
            "late_over_early_db": ratio(re["late"], re["early"]), "slope_db_per_second": slope}


def spectrum(audio, rate, offset, t, bounds, p):
    a, truncated = crop(audio, rate, offset, t, *bounds)
    w = .5 - .5 * np.cos(2 * np.pi * np.arange(len(a)) / (len(a) - 1))
    n = 32768
    while n < len(a):
        n *= 2
    mag = np.abs(np.fft.rfft(a * w, n)) / w.sum()
    freq = np.arange(len(mag)) * rate / n
    lo = (freq >= 70) & (freq <= 2200)
    largest = float(mag[lo].max())

    def band(f, cents=35):
        valid = np.flatnonzero((freq >= f / 2 ** (cents / 1200)) & (freq <= f * 2 ** (cents / 1200)))
        if not len(valid):
            return {"available": False}
        at = int(valid[mag[valid].argmax()])
        return {"available": True, "amplitude": float(mag[at]), "peak_hz": float(freq[at]),
                "relative_db": ratio(mag[at], largest)}

    bands = [band(440 * 2 ** ((q - 69) / 12)) for q in range(40, 89)]
    f = 440 * 2 ** ((p - 69) / 12)
    wide = band(f, 100)
    wide["peak_cents_from_nominal"] = 1200 * math.log2(wide["peak_hz"] / f)
    harmonics = [band(f * h) for h in range(2, 7)]
    power = mag * mag
    hi = (freq >= 3000) & (freq <= 8000)
    high_db = 10 * math.log10(max(float(power[hi].sum()), 1e-24) / max(float(power[lo].sum()), 1e-24))
    flat = float(np.exp(np.log(np.clip(power[lo], 1e-24, None)).mean()) / max(float(power[lo].mean()), 1e-24))
    return {"truncated": truncated, "samples": len(a), "sample_rate": rate, "nfft": n,
            "rms": float(np.sqrt(np.dot(a, a) / len(a))), "bands": bands, "wide_target": wide,
            "harmonics": harmonics,
            "harmonic_over_fundamental_db": ratio(math.sqrt(sum(x.get("amplitude", 0) ** 2 for x in harmonics)),
                                                 bands[p - 40]["amplitude"]),
            "high_over_low_power_db": high_db, "high_band_truncated": rate / 2 < 8000, "spectral_flatness": flat}


def visible(v, p):
    return not v["truncated"] and v["rms"] >= 1e-5 and v["bands"][p - 40]["relative_db"] >= -30


def summarize(acoustic, pairs, windows):
    result = {}
    for tech in sorted(set(r["technique"] for r in acoustic) | {"all"}):
        rr = [r for r in acoustic if tech == "all" or r["technique"] == tech]
        selected = {r["index"] for r in rr}
        state = {
            "targets": len(rr), "tracks": len(set(r["track_id"] for r in rr)), "pitch": stats([r["pitch"] for r in rr]),
            "reference_group_delta_ms": stats([1000 * r["reference_group_delta_seconds"] for r in rr]),
            "reliable_attack": sum(r["temporal"]["attack_reliable"] for r in rr),
            "reliable_attack_abs_over_20ms": sum(r["temporal"]["attack_reliable"] and
                                                abs(r["temporal"]["attack_proxy_seconds"]) > .020001 for r in rr),
            "attack_ms": stats([r["temporal"]["attack_proxy_seconds"] * 1000 for r in rr if r["temporal"]["attack_reliable"]]),
            "late_over_early_db": stats([r["temporal"]["late_over_early_db"] for r in rr]),
            "slope_db_per_second": stats([r["temporal"]["slope_db_per_second"] for r in rr]),
            "decay": {},
            "other_reference_attacks_post": sum(len(r["other_reference_attacks_post"]) > 0 for r in rr),
            "truncated": sum(r["temporal"]["truncated"] or any(v["truncated"] for w in r["spectra"].values()
                                                             for v in w.values()) for r in rr),
            "masked": sum(r["masked_window"] for r in rr), "spectra": {}, "arms": {}}
        for level in ("12", "20"):
            times = [r["temporal"]["decay"][level]["time_seconds"] for r in rr]
            state["decay"][level] = {"observed": sum(t is not None for t in times),
                                    "time_ms_observed_only": stats([t * 1000 for t in times if t is not None])}
        for anchor in ("group", "reference"):
            state["spectra"][anchor] = {}
            for name in windows:
                vv = [r["spectra"][anchor][name] for r in rr]
                top1 = 0
                for r, v in zip(rr, vv):
                    options = set(range(40, 89)) - set(r["candidate_pitches"]) - {r["pitch"]}
                    top1 += all(v["bands"][r["pitch"] - 40]["amplitude"] >= v["bands"][p - 40]["amplitude"] for p in options)
                state["spectra"][anchor][name] = {
                    "target_visible": sum(visible(v, r["pitch"]) for r, v in zip(rr, vv)), "acoustic_top1": top1,
                    "harmonic_over_fundamental_db": stats([v["harmonic_over_fundamental_db"] for v in vv]),
                    "high_over_low_power_db": stats([v["high_over_low_power_db"] for v in vv]),
                    "flatness": stats([v["spectral_flatness"] for v in vv]),
                    "wide_target_abs_cents": stats([abs(v["wide_target"]["peak_cents_from_nominal"]) for v in vv])}
        for arm in ("budget", "budget_p1"):
            pp = [p for p in pairs if p["index"] in selected and p["arm"] == arm]
            assert len(pp) == len(rr)
            data = {"blocked": sum(p["blocked"] for p in pp),
                    "cached_local_top1": sum(p["cached_local_rank"] == 1 for p in pp),
                    "cached_nearest_top1": sum(p["cached_nearest_rank"] == 1 for p in pp), "windows": {}}
            for anchor in ("group", "reference"):
                data["windows"][anchor] = {}
                for name in windows:
                    vs = [p["windows"][anchor][name] for p in pp]
                    data["windows"][anchor][name] = {
                        "competitor_visible": sum(v["competitor_visible"] for v in vs),
                        "blocked_target_stronger": sum(p["blocked"] and v["competitor_over_target_db"] < 0 for p, v in zip(pp, vs)),
                        "blocked_target_stronger_6db": sum(p["blocked"] and v["competitor_over_target_db"] <= -6 for p, v in zip(pp, vs)),
                        "competitor_over_target_db": stats([v["competitor_over_target_db"] for v in vs])}
            state["arms"][arm] = data
        result[tech] = state
    bykey = defaultdict(list)
    for r in acoustic:
        if r["technique"] in ("pick", "palm-mute"):
            bykey[tuple(r["match_key"])].append(r)
    matched = []
    for key in sorted(bykey):
        by = {t: [r for r in bykey[key] if r["technique"] == t] for t in ("palm-mute", "pick")}
        if by["palm-mute"] and by["pick"]:
            matched.append({"key": list(key), "groups": {t: len(v) for t, v in by.items()},
                            "late_over_early_db": {t: stats([r["temporal"]["late_over_early_db"] for r in v]) for t, v in by.items()},
                            "early_target_visible": {t: sum(visible(r["spectra"]["reference"]["early"], r["pitch"]) for r in v)
                                                     for t, v in by.items()}})
    return {"techniques": result, "matched_strata": matched,
            "register_counts": {t: dict(Counter(str((r["pitch"] - 40) // 12) for r in acoustic if r["technique"] == t))
                                for t in result if t != "all"}}


def main():
    started = time.monotonic()
    assert not (RUN / "verification.json").exists()
    plan, summary = read(RUN / "plan.json"), read(RUN / "summary.json")
    for path, value in plan["artifact_sha256"].items():
        assert sha(ROOT / path) == value, path
    assert sha(RUN / "plan.json") == summary["plan_sha256"]
    for name, value in summary["output_sha256"].items():
        assert sha(RUN / name) == value
    for name, value in read(SOURCE / "contract.json")["files"].items():
        assert sha(SOURCE / name) == value
    tracks = {t["track_id"]: t for t in lines(SOURCE / "tracks.jsonl")}
    examples = lines(SOURCE / "examples.jsonl")
    old = {(r["index"], r["arm"]): r for r in lines(OLD / "targets.jsonl") if r["subset"] == "internal"}
    cached = {(r["index"], r["arm"]): r for r in lines(HEAD / "groups.jsonl") if r["subset"] == "internal"}
    acoustic, pairs = lines(RUN / "acoustic.jsonl"), lines(RUN / "pairs.jsonl")
    assert [r["index"] for r in acoustic] == plan["indices"]
    assert len(pairs) == len(set((p["index"], p["arm"]) for p in pairs)) == 300
    assert {p["arm"] for p in pairs} == set(plan["arms"])
    indexed = {r["index"]: r for r in acoustic}
    verified_audio, verified_candidates = set(), set()
    for record in acoustic:
        index = record["index"]
        track, ex = tracks[record["track_id"]], examples[index]
        event_ids = old[index, "budget"]["target_state"]["assigned_event_ids"]
        assert event_ids == [record["event_index"]]
        event = track["events"][event_ids[0]]
        assert event["sounding_pitch"] == record["pitch"] and ex["target_pitches"] == [record["pitch"]]
        assert record["technique"] == event.get("technique", "unknown")
        assert record["reference_onset"] == event["onset"] and record["group_onset"] == ex["onset"]
        assert record["candidate_pitches"] == ex["candidate_pitches"]
        assert record["source"] == track["source"] and record["label_policy"] == track["label_policy"]
        same(record["reference_group_delta_seconds"], event["onset"] - ex["onset"])
        same(record["reference_duration_seconds"], event["offset"] - event["onset"])
        prov = track["provenance"]
        assert record["match_key"] == [str(prov.get(k, "unknown")) for k in ("player_id", "guitar_id", "playing_intensity")] + [
            str((record["pitch"] - 40) // 12)]
        other = [i for i, e in enumerate(track["events"]) if i != record["event_index"] and
                 event["onset"] < e["onset"] < event["onset"] + .5 and e.get("positive_label_valid", True)]
        assert other == record["other_reference_attacks_post"]
        path = project_path(ROOT / track["audio"])
        tid = track["track_id"]
        assert record["audio_sha256"] == track["audio_sha256"]
        if tid not in verified_audio:
            assert sha(path) == track["audio_sha256"]
            verified_audio.add(tid)
            if track["candidate_cache"]:
                assert sha(ROOT / track["candidate_cache"]) == track["candidate_sha256"]
                verified_candidates.add(tid)
        # Read the full clip independently; producer reads only the required segment.
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = audio.astype(np.float64).sum(axis=1) / audio.shape[1]
        assert rate == record["sample_rate"]
        same(record["temporal"], envelope(mono, rate, 0, event["onset"]))
        for anchor, at in (("reference", event["onset"]), ("group", ex["onset"])):
            for window, bounds in plan["windows"].items():
                same(record["spectra"][anchor][window], spectrum(mono, rate, 0, at, bounds, record["pitch"]))
        spans = track["excluded_ranges"] + track["unknown_string_intervals"]
        start, end = min(event["onset"], ex["onset"]) - .20, max(event["onset"], ex["onset"]) + .50
        bad = False
        for s in spans:
            a, b = (s["start"], s["end"]) if isinstance(s, dict) else s
            bad |= a < end and b > start
        assert bool(bad) == record["masked_window"]
    for pair in pairs:
        r = indexed[pair["index"]]
        old_r, c = old[pair["index"], pair["arm"]], cached[pair["index"], pair["arm"]]
        assert pair["competitor"] == old_r["competitors"][0]["pitch"]
        assert pair["blocked"] == old_r["blocked"] and pair["cached_local_rank"] == old_r["rank"]
        assert pair["competitor_reference_category"] == old_r["competitors"][0]["state"]["category"]
        assert pair["pitch"] == r["pitch"] and pair["technique"] == r["technique"]
        options = set(range(40, 89)) - set(r["candidate_pitches"]) - {r["pitch"]}
        rank = 1 + sum(c["dense_nearest"][p - 40] > c["dense_nearest"][r["pitch"] - 40] for p in options)
        assert rank == pair["cached_nearest_rank"]
        for anchor, windows in r["spectra"].items():
            for w, v in windows.items():
                expected = {"target_visible": bool(visible(v, r["pitch"])),
                            "competitor_visible": bool(visible(v, pair["competitor"])),
                            "competitor_over_target_db": ratio(v["bands"][pair["competitor"] - 40]["amplitude"],
                                                              v["bands"][r["pitch"] - 40]["amplitude"])}
                same(pair["windows"][anchor][w], expected)
    expected_summary = summarize(acoustic, pairs, plan["windows"])
    for k, v in expected_summary.items():
        same(summary[k], v)
    assert summary["audio_tracks_verified"] == len(verified_audio)
    assert summary["candidate_tracks_verified"] == len(verified_candidates)
    controls = read(RUN / "controls.json")
    assert controls["passed"] and len(controls["cases"]) == 6
    for case in controls["cases"]:
        rate, kind = case["sample_rate"], case["kind"]
        origin = round(-.20 * rate)
        t = (np.arange(round(.71 * rate)) + origin) / rate
        age = t - .015
        amp = np.where(age >= 0, .3, 0.)
        if kind == "decay":
            amp = amp * np.exp(-np.maximum(age, 0) / .06)
        if kind == "silence":
            amp[:] = 0.
        audio = amp * np.sin(2 * np.pi * 440 * 2 ** (-5 / 12) * t)
        same(case["temporal"], envelope(audio, rate, origin, 0))
        same(case["spectrum"], spectrum(audio, rate, origin, 0, [0, .14], 64))
        temp = case["temporal"]
        if kind == "silence":
            assert not temp["attack_reliable"] and temp["decay"]["20"]["censored"]
        else:
            assert temp["attack_reliable"] and abs(temp["attack_proxy_seconds"] - .015) <= .010001
            if kind == "decay":
                assert .14 <= temp["decay"]["20"]["time_seconds"] <= .19 and temp["late_over_early_db"] < -18
            else:
                assert temp["decay"]["20"]["censored"] and abs(temp["late_over_early_db"]) < .5
    output = {"passed": True, "groups": len(acoustic), "paired_records": len(pairs),
              "spectral_windows_recomputed": len(acoustic) * 10, "envelope_samples_recomputed": len(acoustic) * 137,
              "audio_tracks_verified": len(verified_audio), "candidate_tracks_verified": len(verified_candidates),
              "synthetic_controls": 6, "elapsed_seconds": time.monotonic() - started,
              "output_sha256": {n: sha(RUN / n) for n in ("plan.json", "acoustic.jsonl", "pairs.jsonl", "summary.json", "controls.json")}}
    write_json(RUN / "verification.json", output)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
