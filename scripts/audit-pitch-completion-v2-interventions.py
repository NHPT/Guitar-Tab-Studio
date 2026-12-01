#!/usr/bin/env python3
"""Frozen-weight temporal input interventions with fixed normalization."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.pitch_completion_v2_model import V2Dataset, V2Model, audio_features, dense_targets
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

BASE = ROOT / "apps/api/data/training"
SOURCE = BASE / "pitch-completion-v2-sounding-v1-r2"
FRAME = BASE / "pitch-completion-v2-frames-v1"
MUTED = BASE / "pitch-completion-v2-muted-v1"
PAIR = BASE / "pitch-completion-v2-fit-transfer-resource-r1"
RUN = BASE / "pitch-completion-v2-intervention-v1"
DOC = ROOT / "pitch-completion-v2-intervention-preregistration.md"
VERIFIER = ROOT / "scripts/verify-pitch-completion-v2-interventions.py"
ARMS = ("budget", "budget_p1")
VARIANTS = ("pre_fixed", "attack_fixed", "decay_fixed", "attack_recomputed")
INTERVALS = {
    "pre_fixed": (-.16, -.02),
    "attack_fixed": (-.01, .08),
    "decay_fixed": (.08, .32),
    "attack_recomputed": (-.01, .08),
}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return digests(path)["sha256"]


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(plan):
    for path, expected in plan["artifact_sha256"].items():
        assert sha(ROOT / path) == expected, f"Frozen input changed: {path}"


def ordered(values, label, seed):
    return sorted(values, key=lambda value: stable_hash([seed, label, value]))


def freeze():
    assert not RUN.exists(), "Preserve existing intervention evidence"
    contract, recipe, tracks, examples, _ = verify_sounding_contract(SOURCE)
    frame_plan = read(FRAME / "plan.json")
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    track_map = {track["track_id"]: track for track in tracks}
    training_complete = [
        index for index in frame_plan["subsets"]["training"]
        if track_map[examples[index]["track_id"]]["label_policy"] == "complete"
        and examples[index]["completion_supervised"]
    ]
    control_ids = sorted(set(training_complete + frame_plan["subsets"]["internal_complete"]))
    target_ids = frame_plan["subsets"]["internal_targets"]
    reliable_ids = [index for index in target_ids if acoustic[index]["temporal"]["attack_reliable"]]
    candidate_ids = sorted(set(control_ids + target_ids))
    muted_reliable = [index for index in reliable_ids if acoustic[index]["technique"] == "palm-mute"]
    assert (len(training_complete), len(control_ids), len(target_ids), len(reliable_ids),
            len(candidate_ids), len(muted_reliable)) == (972, 1257, 150, 147, 1403, 109)
    assert all(examples[index]["completion_supervised"] for index in control_ids + target_ids)
    seed = 20261127
    identity_ids = ordered(candidate_ids, "identity", seed)[:32]
    paths = [
        DOC, Path(__file__).resolve(), VERIFIER,
        SOURCE / "contract.json", SOURCE / "verification.json",
        MUTED / "plan.json", MUTED / "acoustic.jsonl", MUTED / "pairs.jsonl",
        MUTED / "verification.json", FRAME / "plan.json", FRAME / "summary.json",
        FRAME / "verification.json", FRAME / "delivery-verification.json",
        FRAME / "budget.npz", FRAME / "budget_p1.npz",
        PAIR / "commitment.json", PAIR / "checkpoint-freeze.json",
        PAIR / "budget-recovery.pt", PAIR / "budget_p1-recovery.pt",
        ROOT / "services/worker/stringtrace_ml/pitch_completion_v2_model.py",
        ROOT / "services/worker/stringtrace_ml/pitch_completion_v2_sounding.py",
    ]
    paths += [SOURCE / name for name in contract["files"]]
    plan = {
        "kind": "fixed-weight-temporal-intervention-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "candidate_ids": candidate_ids,
        "control_ids": control_ids,
        "training_complete_ids": training_complete,
        "target_ids": target_ids,
        "reliable_target_ids": reliable_ids,
        "identity_ids": identity_ids,
        "variants": list(VARIANTS),
        "intervals_seconds": {key: list(value) for key, value in INTERVALS.items()},
        "gate_floor": .001,
        "gate_fade_seconds": .01,
        "recipe": recipe,
        "population_sha256": stable_hash({
            "candidate": candidate_ids, "control": control_ids, "target": target_ids,
            "reliable": reliable_ids, "identity": identity_ids,
        }),
        "artifact_sha256": {str(path.relative_to(ROOT)): sha(path) for path in paths},
        "score_windows": {"attack": [0, .08], "local": [0, .16], "onset": [-.05, .05]},
        "threshold": .5,
        "identity_tolerance": 5e-5,
        "replay_tolerance": 5e-5,
        "seed": seed,
        "threads": 4,
        "batch_size": 8,
        "feature_cache_mib": 64,
        "audio_cache_mib": 64,
        "maximum_seconds": 10800,
        "maximum_rss_gib": 6,
        "free_space_reserve_bytes": 1024**3,
        "training": False,
        "checkpoint_selection": False,
        "threshold_selection": False,
        "P2_audio_opened": False,
        "protected_assets_opened": False,
        "independent_generalization": False,
        "production_admitted": False,
    }
    RUN.mkdir()
    write_json(RUN / "plan.json", plan)
    print(json.dumps({
        "frozen": True, "candidate_groups": len(candidate_ids), "controls": len(control_ids),
        "reliable_targets": len(reliable_ids), "muted_targets": len(muted_reliable),
        "variant_features": len(candidate_ids) * len(VARIANTS) + len(reliable_ids) * len(VARIANTS),
    }), flush=True)


def fixed_audio_features(window, recipe, amplitude):
    normalized = np.asarray(window / amplitude, dtype=np.float32)
    channels = []
    hop, bins = recipe["hop"], recipe["frequency_bins"]
    for nfft in recipe["n_fft"]:
        padded = np.pad(normalized, (nfft // 2, nfft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::hop]
        hann = np.hanning(nfft + 1)[:-1].astype(np.float32)
        spectrum = np.fft.rfft(frames * hann, axis=1).T
        magnitude = np.log1p(np.abs(spectrum) / (nfft / 2) * recipe["magnitude_scale"])
        phase = np.zeros_like(magnitude)
        carrier = np.exp(-2j * np.pi * np.arange(spectrum.shape[0]) * hop / nfft)
        phase[:, 1:] = np.angle(spectrum[:, 1:] * spectrum[:, :-1].conj() * carrier[:, None]) / np.pi
        location = np.linspace(0, spectrum.shape[0] - 1, bins)
        lo, hi = np.floor(location).astype(int), np.ceil(location).astype(int)
        mix = (location - lo)[:, None]
        for values in (magnitude, phase):
            channels.append(values[lo] * (1 - mix) + values[hi] * mix)
    result = np.stack(channels).astype(np.float16)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite intervention features")
    return result


def rms(window):
    return float(np.sqrt(np.mean(window.astype(np.float64) ** 2)))


def raw_window(dataset, examples, index):
    example = examples[index]
    track = dataset.tracks[example["track_id"]]
    audio = dataset.audio(track)
    recipe = dataset.recipe
    size = int(round(recipe["window_seconds"] * recipe["sample_rate"]))
    start = int(round((example["onset"] - recipe["pre_onset_seconds"]) * recipe["sample_rate"]))
    window = np.zeros(size, dtype=np.float32)
    left, right = max(0, start), min(len(audio), start + size)
    if right > left:
        window[left - start:right - start] = audio[left:right]
    return window


def soft_gate(window, recipe, anchor, interval, floor, fade):
    relative = np.arange(len(window), dtype=np.float64) / recipe["sample_rate"]
    relative -= recipe["pre_onset_seconds"] + anchor
    start, stop = interval
    gain = np.ones(len(window), dtype=np.float32)
    inside = (relative >= start) & (relative <= stop)
    gain[inside] = floor
    rising = (relative >= start) & (relative < start + fade)
    phase = (relative[rising] - start) / fade
    gain[rising] = 1 - (1 - floor) * .5 * (1 - np.cos(np.pi * phase))
    falling = (relative > stop - fade) & (relative <= stop)
    phase = (relative[falling] - (stop - fade)) / fade
    gain[falling] = floor + (1 - floor) * .5 * (1 - np.cos(np.pi * phase))
    return np.asarray(window * gain, dtype=np.float32), gain


def intervention_feature(window, recipe, anchor, variant, plan):
    original_rms = rms(window)
    baseline_amplitude = max(.001, original_rms)
    gated, gain = soft_gate(
        window, recipe, anchor, INTERVALS[variant],
        plan["gate_floor"], plan["gate_fade_seconds"])
    gated_rms = rms(gated)
    amplitude = max(.001, gated_rms) if variant == "attack_recomputed" else baseline_amplitude
    feature = fixed_audio_features(gated, recipe, amplitude)
    return feature, {
        "original_rms": original_rms,
        "gated_rms": gated_rms,
        "normalization_amplitude": amplitude,
        "minimum_gain": float(gain.min()),
        "attenuated_samples": int((gain < 1).sum()),
        "rms_delta_db": 20 * math.log10(max(gated_rms, 1e-12) / max(original_rms, 1e-12)),
    }


def candidate_mask(example):
    import torch
    mask = torch.zeros(49)
    for pitch in example["candidate_pitches"]:
        if 40 <= pitch <= 88:
            mask[pitch - 40] = 1
    return mask


def windows(times, plan):
    return {
        name: np.flatnonzero((times >= bounds[0]) & (times <= bounds[1]))
        for name, bounds in plan["score_windows"].items()
    }


def infer():
    import torch
    plan = read(RUN / "plan.json")
    check(plan)
    assert not (RUN / "inference.json").exists(), "Preserve intervention inference"
    _, recipe, tracks, examples, _ = verify_sounding_contract(SOURCE)
    allowed = {examples[index]["track_id"] for index in plan["candidate_ids"]}
    dataset = V2Dataset([track for track in tracks if track["track_id"] in allowed],
                        examples, recipe, RUN, [])
    dataset.cache_budget = plan["feature_cache_mib"] * 1024**2
    dataset.audio_budget = plan["audio_cache_mib"] * 1024**2
    torch.set_num_threads(plan["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(plan["seed"])
    torch.use_deterministic_algorithms(True)
    models = {}
    for arm in ARMS:
        checkpoint = torch.load(PAIR / f"{arm}-recovery.pt", map_location="cpu", weights_only=True)
        assert checkpoint["epoch"] == 40 and checkpoint["optimizer_steps"] == 5120
        assert checkpoint["numeric_recipe"] == recipe and not checkpoint["production_admitted"]
        model = V2Model(recipe, reduced=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models[arm] = model.eval()
    baseline = {}
    for arm in ARMS:
        with np.load(FRAME / f"{arm}.npz", allow_pickle=False) as source:
            baseline[arm] = {key: np.asarray(source[key]) for key in
                             ("ids", "times", "pitch", "onset", "raw", "cardinality")}
    baseline_position = {int(index): pos for pos, index in enumerate(baseline["budget"]["ids"])}
    times = dataset.times - recipe["pre_onset_seconds"]
    assert all(np.array_equal(values["times"], times) for values in baseline.values())
    score_frames = windows(times, plan)
    # Exact feature implementation and frozen baseline output check before interventions.
    baseline_error = defaultdict(float)
    with torch.inference_mode():
        for index in plan["identity_ids"]:
            window = raw_window(dataset, examples, index)
            amplitude = max(.001, rms(window))
            original = audio_features(window, recipe)
            fixed = fixed_audio_features(window, recipe, amplitude)
            assert np.array_equal(original, fixed)
            feature = torch.from_numpy(fixed.astype(np.float32))[None]
            mask = candidate_mask(examples[index])[None]
            for arm, model in models.items():
                output = model(feature, mask)
                pos = baseline_position[index]
                actual = {
                    "pitch": output["pitch"].sigmoid().numpy()[0],
                    "onset": output["onset"].sigmoid().numpy()[0],
                    "raw": output["completion"].sigmoid().numpy()[0],
                    "cardinality": output["cardinality"].softmax(-1).numpy()[0],
                }
                for key, value in actual.items():
                    error = float(np.max(np.abs(value - baseline[arm][key][pos])))
                    baseline_error[f"{arm}/{key}"] = max(baseline_error[f"{arm}/{key}"], error)
                    assert error <= plan["identity_tolerance"]
    candidate_count, acoustic_count, variants = (
        len(plan["candidate_ids"]), len(plan["reliable_target_ids"]), len(VARIANTS))
    candidate_store = {
        arm: {
            "attack": np.empty((candidate_count, variants, 49), np.float32),
            "local": np.empty((candidate_count, variants, 49), np.float32),
            "onset": np.empty((candidate_count, variants, 49), np.float32),
        } for arm in ARMS
    }
    acoustic_store = {
        arm: {
            "pitch": np.empty((acoustic_count, variants, dataset.output_frames, 49), np.float32),
            "completion": np.empty((acoustic_count, variants, 49), np.float32),
            "cardinality": np.empty((acoustic_count, variants, 7), np.float32),
        } for arm in ARMS
    }
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    diagnostics = []
    started = time.monotonic()
    processed = 0

    def budget():
        assert time.monotonic() - started <= plan["maximum_seconds"]
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < plan["maximum_rss_gib"] * 1024**3
        assert shutil.disk_usage(RUN).free > plan["free_space_reserve_bytes"]

    def execute(records, kind):
        nonlocal processed
        for start in range(0, len(records), plan["batch_size"]):
            budget()
            chunk = records[start:start + plan["batch_size"]]
            features, masks = [], []
            for position, variant_position, index, anchor in chunk:
                window = raw_window(dataset, examples, index)
                variant = VARIANTS[variant_position]
                feature, audit = intervention_feature(window, recipe, anchor, variant, plan)
                features.append(torch.from_numpy(feature.astype(np.float32)))
                masks.append(candidate_mask(examples[index]))
                diagnostics.append({
                    "alignment": kind, "position": position, "variant": variant,
                    "index": index, "anchor_seconds": anchor, **audit,
                })
            feature_batch = torch.stack(features)
            mask_batch = torch.stack(masks)
            with torch.inference_mode():
                for arm, model in models.items():
                    output = model(feature_batch, mask_batch)
                    pitch = output["pitch"].sigmoid().numpy()
                    onset = output["onset"].sigmoid().numpy()
                    completion = output["completion"].sigmoid().numpy()
                    cardinality = output["cardinality"].softmax(-1).numpy()
                    assert all(np.isfinite(value).all() for value in
                               (pitch, onset, completion, cardinality))
                    for row, (position, variant_position, _, _) in enumerate(chunk):
                        if kind == "candidate":
                            candidate_store[arm]["attack"][position, variant_position] = (
                                pitch[row, score_frames["attack"]].mean(0))
                            candidate_store[arm]["local"][position, variant_position] = (
                                pitch[row, score_frames["local"]].mean(0))
                            candidate_store[arm]["onset"][position, variant_position] = (
                                onset[row, score_frames["onset"]].max(0))
                        else:
                            acoustic_store[arm]["pitch"][position, variant_position] = pitch[row]
                            acoustic_store[arm]["completion"][position, variant_position] = completion[row]
                            acoustic_store[arm]["cardinality"][position, variant_position] = cardinality[row]
            processed += len(chunk)
            if processed % 200 < len(chunk):
                print(json.dumps({"variant_features": processed,
                                  "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)

    candidate_records = [
        (position, variant_position, index, 0.)
        for position, index in enumerate(plan["candidate_ids"])
        for variant_position in range(len(VARIANTS))
    ]
    execute(candidate_records, "candidate")
    acoustic_records = [
        (position, variant_position, index,
         acoustic[index]["reference_group_delta_seconds"] +
         acoustic[index]["temporal"]["attack_proxy_seconds"])
        for position, index in enumerate(plan["reliable_target_ids"])
        for variant_position in range(len(VARIANTS))
    ]
    execute(acoustic_records, "acoustic")
    for arm in ARMS:
        with (RUN / f"{arm}.npz").open("xb") as stream:
            np.savez(
                stream,
                variants=np.asarray(VARIANTS),
                candidate_ids=np.asarray(plan["candidate_ids"]),
                reliable_target_ids=np.asarray(plan["reliable_target_ids"]),
                times=times,
                **{f"candidate_{key}": value for key, value in candidate_store[arm].items()},
                **{f"acoustic_{key}": value for key, value in acoustic_store[arm].items()},
            )
    with (RUN / "diagnostics.jsonl").open("x") as stream:
        for row in diagnostics:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    assert len(diagnostics) == len(candidate_records) + len(acoustic_records)
    check(plan)
    write_json(RUN / "inference.json", {
        "passed": True,
        "variant_features": processed,
        "model_records": processed * len(ARMS),
        "identity_groups": len(plan["identity_ids"]),
        "identity_max_error": baseline_error,
        "audio_tracks_verified": len(dataset.verified),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
        "output_sha256": {
            "budget.npz": sha(RUN / "budget.npz"),
            "budget_p1.npz": sha(RUN / "budget_p1.npz"),
            "diagnostics.jsonl": sha(RUN / "diagnostics.jsonl"),
        },
    })
    if not list(dataset.feature_directory.iterdir()):
        dataset.feature_directory.rmdir()
    print(json.dumps(read(RUN / "inference.json")), flush=True)


def rank(values, example, target):
    permitted = [
        pitch for pitch in range(40, 89)
        if pitch not in example["candidate_pitches"]
        and (pitch == target or pitch not in example["target_pitches"])
    ]
    return sorted(permitted, key=lambda pitch: (-float(values[pitch - 40]), pitch)).index(target) + 1


def distribution(values):
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=float)
    return {
        "n": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
        "p10": float(np.quantile(array, .1)), "p25": float(np.quantile(array, .25)),
        "p75": float(np.quantile(array, .75)), "p90": float(np.quantile(array, .9)),
    }


def metric(predicted, truth, mask):
    return {
        "tp": int((predicted & truth & mask).sum()),
        "fp": int((predicted & ~truth & mask).sum()),
        "fn": int((~predicted & truth & mask).sum()),
        "tn": int((~predicted & ~truth & mask).sum()),
    }


def decode(raw, cardinality, example, threshold):
    count = int(np.argmax(cardinality))
    joint = raw * (1 - cardinality[0])
    available = [pitch for pitch in range(40, 89) if pitch not in example["candidate_pitches"]]
    ordered_pitches = sorted(available, key=lambda pitch: (-float(joint[pitch - 40]), pitch))
    return [pitch for pitch in ordered_pitches[:count] if joint[pitch - 40] >= threshold]


def analyze():
    plan = read(RUN / "plan.json")
    check(plan)
    inference = read(RUN / "inference.json")
    assert inference["passed"]
    assert not (RUN / "summary.json").exists(), "Preserve intervention summary"
    _, recipe, track_rows, examples, _ = verify_sounding_contract(SOURCE)
    tracks = {track["track_id"]: track for track in track_rows}
    variants = {name: pos for pos, name in enumerate(VARIANTS)}
    output = {}
    baseline = {}
    for arm in ARMS:
        with np.load(RUN / f"{arm}.npz", allow_pickle=False) as source:
            output[arm] = {key: np.asarray(source[key]) for key in source.files}
        with np.load(FRAME / f"{arm}.npz", allow_pickle=False) as source:
            baseline[arm] = {key: np.asarray(source[key]) for key in source.files}
        assert output[arm]["variants"].tolist() == list(VARIANTS)
    candidate_position = {index: pos for pos, index in enumerate(plan["candidate_ids"])}
    reliable_position = {index: pos for pos, index in enumerate(plan["reliable_target_ids"])}
    baseline_position = {int(index): pos for pos, index in enumerate(baseline["budget"]["ids"])}
    times = baseline["budget"]["times"]
    score_frames = windows(times, plan)
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    fixed = {(row["arm"], row["index"]): row["competitor"]
             for row in rows(MUTED / "pairs.jsonl")}
    target_records = []
    for index in plan["reliable_target_ids"]:
        example = examples[index]
        assert len(example["target_pitches"]) == 1
        target = example["target_pitches"][0]
        anchor = (acoustic[index]["reference_group_delta_seconds"] +
                  acoustic[index]["temporal"]["attack_proxy_seconds"])
        frames = np.flatnonzero((times - anchor >= 0) & (times - anchor <= .08))
        assert len(frames)
        for arm in ARMS:
            competitor = fixed[(arm, index)]
            base_pos, out_pos = baseline_position[index], reliable_position[index]
            base_score = baseline[arm]["pitch"][base_pos, frames].mean(0)
            base_completion = baseline[arm]["raw"][base_pos]
            base_cardinality = baseline[arm]["cardinality"][base_pos]
            base_decoded = decode(base_completion, base_cardinality, example, plan["threshold"])
            for variant, variant_pos in variants.items():
                changed_score = output[arm]["acoustic_pitch"][out_pos, variant_pos, frames].mean(0)
                completion = output[arm]["acoustic_completion"][out_pos, variant_pos]
                cardinality = output[arm]["acoustic_cardinality"][out_pos, variant_pos]
                decoded = decode(completion, cardinality, example, plan["threshold"])
                target_delta = float(changed_score[target - 40] - base_score[target - 40])
                competitor_delta = float(changed_score[competitor - 40] -
                                         base_score[competitor - 40])
                target_records.append({
                    "index": index, "arm": arm, "variant": variant,
                    "technique": acoustic[index]["technique"],
                    "target": target, "competitor": competitor,
                    "anchor_seconds": anchor, "frames": frames.tolist(),
                    "baseline_target": float(base_score[target - 40]),
                    "variant_target": float(changed_score[target - 40]),
                    "target_delta": target_delta,
                    "baseline_competitor": float(base_score[competitor - 40]),
                    "variant_competitor": float(changed_score[competitor - 40]),
                    "competitor_delta": competitor_delta,
                    "specificity_delta": target_delta - competitor_delta,
                    "baseline_rank": rank(base_score, example, target),
                    "variant_rank": rank(changed_score, example, target),
                    "baseline_completion_target": float(base_completion[target - 40]),
                    "variant_completion_target": float(completion[target - 40]),
                    "completion_target_delta": float(completion[target - 40] -
                                                     base_completion[target - 40]),
                    "baseline_completion_competitor": float(base_completion[competitor - 40]),
                    "variant_completion_competitor": float(completion[competitor - 40]),
                    "completion_competitor_delta": float(completion[competitor - 40] -
                                                         base_completion[competitor - 40]),
                    "baseline_count": int(np.argmax(base_cardinality)),
                    "variant_count": int(np.argmax(cardinality)),
                    "baseline_decoded": base_decoded,
                    "variant_decoded": decoded,
                    "baseline_target_decoded": target in base_decoded,
                    "variant_target_decoded": target in decoded,
                })
    with (RUN / "targets.jsonl").open("x") as stream:
        for row in target_records:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    target_summary = {}
    for arm in ARMS:
        target_summary[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            target_summary[arm][technique] = {}
            for variant in VARIANTS:
                selected = [
                    row for row in target_records
                    if row["arm"] == arm and row["variant"] == variant
                    and (technique == "all" or row["technique"] == technique)
                ]
                target_summary[arm][technique][variant] = {
                    "targets": len(selected),
                    "target_delta": distribution([row["target_delta"] for row in selected]),
                    "competitor_delta": distribution([row["competitor_delta"] for row in selected]),
                    "specificity_delta": distribution([row["specificity_delta"] for row in selected]),
                    "target_decreased": sum(row["target_delta"] < 0 for row in selected),
                    "competitor_decreased": sum(row["competitor_delta"] < 0 for row in selected),
                    "target_decreased_more": sum(row["specificity_delta"] < 0 for row in selected),
                    "target_abs_change_ge_005": sum(abs(row["target_delta"]) >= .05
                                                    for row in selected),
                    "competitor_abs_change_ge_005": sum(abs(row["competitor_delta"]) >= .05
                                                        for row in selected),
                    "rank_improved": sum(row["variant_rank"] < row["baseline_rank"]
                                         for row in selected),
                    "rank_worsened": sum(row["variant_rank"] > row["baseline_rank"]
                                         for row in selected),
                    "baseline_top1": sum(row["baseline_rank"] == 1 for row in selected),
                    "variant_top1": sum(row["variant_rank"] == 1 for row in selected),
                    "baseline_target_decoded": sum(row["baseline_target_decoded"] for row in selected),
                    "variant_target_decoded": sum(row["variant_target_decoded"] for row in selected),
                    "count_changed": sum(row["baseline_count"] != row["variant_count"]
                                         for row in selected),
                    "completion_target_delta": distribution(
                        [row["completion_target_delta"] for row in selected]),
                    "completion_competitor_delta": distribution(
                        [row["completion_competitor_delta"] for row in selected]),
                }
    # Candidate-aligned complete-label control with unchanged labels and masks.
    controls = {}
    baseline_frame_summary = read(FRAME / "summary.json")["controls"]
    control_records = []
    for subset, ids in (
        ("training", plan["training_complete_ids"]),
        ("internal", sorted(set(plan["control_ids"]) - set(plan["training_complete_ids"]))),
    ):
        controls[subset] = {}
        for arm in ARMS:
            controls[subset][arm] = {}
            base_pos = [baseline_position[index] for index in ids]
            for score_name in ("attack", "local"):
                if score_name == "attack":
                    base_scores = baseline[arm]["pitch"][base_pos][:, score_frames["attack"]].mean(1)
                    legacy_name = "attack_mean"
                else:
                    base_scores = baseline[arm]["pitch"][base_pos][:, score_frames["local"]].mean(1)
                    legacy_name = "local_mean"
                variant_scores = output[arm][f"candidate_{score_name}"][
                    [candidate_position[index] for index in ids]]
                truth_rows, mask_rows = [], []
                for index in ids:
                    example = examples[index]
                    dense = dense_targets(
                        tracks[example["track_id"]], example["onset"],
                        times + recipe["pre_onset_seconds"], recipe)
                    truth = dense["dense_pitch"][score_frames["local"]].numpy().astype(bool).any(0)
                    mask = dense["pitch_mask"][score_frames["local"]].numpy().all(0)
                    mask[np.asarray(example["candidate_pitches"], int) - 40] = False
                    truth_rows.append(truth)
                    mask_rows.append(mask)
                truth = np.asarray(truth_rows)
                mask = np.asarray(mask_rows)
                base_metric = metric(base_scores >= .5, truth, mask)
                for key in ("tp", "fp", "fn", "tn"):
                    assert base_metric[key] == baseline_frame_summary[subset][arm][legacy_name][
                        "activity"][key]
                controls[subset][arm][score_name] = {"baseline": base_metric}
                for variant, variant_pos in variants.items():
                    value = metric(variant_scores[:, variant_pos] >= .5, truth, mask)
                    controls[subset][arm][score_name][variant] = value
                    control_records.append({
                        "subset": subset, "arm": arm, "score": score_name,
                        "variant": variant, "counts": value,
                    })
    with (RUN / "controls.jsonl").open("x") as stream:
        for row in control_records:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    diagnostics = rows(RUN / "diagnostics.jsonl")
    diagnostic_summary = {}
    for alignment in ("candidate", "acoustic"):
        diagnostic_summary[alignment] = {}
        for variant in VARIANTS:
            selected = [row for row in diagnostics
                        if row["alignment"] == alignment and row["variant"] == variant]
            diagnostic_summary[alignment][variant] = {
                "records": len(selected),
                "rms_delta_db": distribution([row["rms_delta_db"] for row in selected]),
                "normalization_changed": sum(
                    abs(row["normalization_amplitude"] -
                        max(.001, row["original_rms"])) > 1e-12 for row in selected),
                "minimum_gain": sorted({row["minimum_gain"] for row in selected}),
                "attenuated_samples": distribution([row["attenuated_samples"] for row in selected]),
            }
    for alignment in ("candidate", "acoustic"):
        assert diagnostic_summary[alignment]["pre_fixed"]["normalization_changed"] == 0
        assert diagnostic_summary[alignment]["attack_fixed"]["normalization_changed"] == 0
        assert diagnostic_summary[alignment]["decay_fixed"]["normalization_changed"] == 0
        assert diagnostic_summary[alignment]["attack_recomputed"]["normalization_changed"] > 0
    summary = {
        "plan_sha256": sha(RUN / "plan.json"),
        "inference": inference,
        "target_summary": target_summary,
        "controls": controls,
        "diagnostics": diagnostic_summary,
        "target_records": len(target_records),
        "control_records": len(control_records),
        "training": False,
        "independent_generalization": False,
        "output_sha256": {
            "targets.jsonl": sha(RUN / "targets.jsonl"),
            "controls.jsonl": sha(RUN / "controls.jsonl"),
        },
    }
    check(plan)
    write_json(RUN / "summary.json", summary)
    print(json.dumps({
        "muted": {arm: target_summary[arm]["palm-mute"] for arm in ARMS},
        "controls": controls,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "infer", "analyze"))
    args = parser.parse_args()
    {"freeze": freeze, "infer": infer, "analyze": analyze}[args.action]()
