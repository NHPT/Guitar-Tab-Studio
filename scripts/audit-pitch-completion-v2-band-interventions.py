#!/usr/bin/env python3
"""Frozen-weight target/competitor fundamental and harmonic band masks."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.pitch_completion_v2_model import V2Dataset, V2Model, audio_features
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

BASE = ROOT / "apps/api/data/training"
SOURCE = BASE / "pitch-completion-v2-sounding-v1-r2"
FRAME = BASE / "pitch-completion-v2-frames-v1"
MUTED = BASE / "pitch-completion-v2-muted-v1"
TEMPORAL = BASE / "pitch-completion-v2-intervention-v1"
PAIR = BASE / "pitch-completion-v2-fit-transfer-resource-r1"
RUN = BASE / "pitch-completion-v2-band-intervention-v1"
DOC = ROOT / "pitch-completion-v2-band-intervention-preregistration.md"
VERIFIER = ROOT / "scripts/verify-pitch-completion-v2-band-interventions.py"
ARMS = ("budget", "budget_p1")
VARIANTS = (
    "target_fundamental", "target_harmonics", "target_all",
    "competitor_fundamental", "competitor_harmonics", "competitor_all",
    "target_unique", "competitor_unique", "shared",
    "target_all_pre", "competitor_all_pre",
)
ATTACK_WINDOW = (-.01, .08)
PRE_WINDOW = (-.16, -.07)
HARMONICS = (1, 2, 3, 4, 5, 6)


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
        assert sha(ROOT / path) == expected, path


def ordered(values, label, seed):
    return sorted(values, key=lambda value: stable_hash([seed, label, value]))


def freeze():
    assert not RUN.exists(), "Preserve existing band intervention"
    contract, recipe, _, examples, _ = verify_sounding_contract(SOURCE)
    temporal_plan = read(TEMPORAL / "plan.json")
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    reliable_ids = temporal_plan["reliable_target_ids"]
    muted_ids = [index for index in reliable_ids if acoustic[index]["technique"] == "palm-mute"]
    assert len(reliable_ids) == 147 and len(muted_ids) == 109
    assert all(len(examples[index]["target_pitches"]) == 1 for index in reliable_ids)
    fixed = {(row["arm"], row["index"]): row["competitor"]
             for row in rows(MUTED / "pairs.jsonl")}
    assert len(fixed) == 300
    assert all(fixed[(arm, index)] not in examples[index]["candidate_pitches"] +
               examples[index]["target_pitches"]
               for index in reliable_ids for arm in ARMS)
    seed = 20261127
    identity_ids = ordered(reliable_ids, "band-identity", seed)[:32]
    paths = [
        DOC, Path(__file__).resolve(), VERIFIER,
        SOURCE / "contract.json", SOURCE / "verification.json",
        FRAME / "plan.json", FRAME / "verification.json",
        FRAME / "budget.npz", FRAME / "budget_p1.npz",
        MUTED / "plan.json", MUTED / "acoustic.jsonl", MUTED / "pairs.jsonl",
        MUTED / "verification.json",
        TEMPORAL / "plan.json", TEMPORAL / "summary.json",
        TEMPORAL / "verification.json", TEMPORAL / "targets.jsonl",
        PAIR / "commitment.json", PAIR / "checkpoint-freeze.json",
        PAIR / "budget-recovery.pt", PAIR / "budget_p1-recovery.pt",
        ROOT / "services/worker/stringtrace_ml/pitch_completion_v2_model.py",
        ROOT / "services/worker/stringtrace_ml/pitch_completion_v2_sounding.py",
    ]
    paths += [SOURCE / name for name in contract["files"]]
    plan = {
        "kind": "fixed-weight-pitch-band-intervention-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reliable_target_ids": reliable_ids,
        "muted_target_ids": muted_ids,
        "identity_ids": identity_ids,
        "variants": list(VARIANTS),
        "harmonics": list(HARMONICS),
        "band_cents": 35,
        "attack_window_seconds": list(ATTACK_WINDOW),
        "pre_window_seconds": list(PRE_WINDOW),
        "score_window_seconds": [0, .08],
        "recipe": recipe,
        "population_sha256": stable_hash({
            "reliable": reliable_ids, "muted": muted_ids, "identity": identity_ids,
        }),
        "artifact_sha256": {str(path.relative_to(ROOT)): sha(path) for path in paths},
        "threshold": .5,
        "identity_tolerance": 5e-5,
        "replay_tolerance": 5e-5,
        "seed": seed,
        "threads": 4,
        "batch_size": 8,
        "feature_cache_mib": 64,
        "audio_cache_mib": 64,
        "maximum_seconds": 7200,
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
        "frozen": True, "reliable_targets": len(reliable_ids),
        "muted_targets": len(muted_ids), "variants": len(VARIANTS),
        "variant_features": len(reliable_ids) * len(VARIANTS),
    }), flush=True)


def raw_window(dataset, examples, index):
    example = examples[index]
    audio = dataset.audio(dataset.tracks[example["track_id"]])
    recipe = dataset.recipe
    size = int(round(recipe["window_seconds"] * recipe["sample_rate"]))
    start = int(round((example["onset"] - recipe["pre_onset_seconds"]) * recipe["sample_rate"]))
    window = np.zeros(size, dtype=np.float32)
    left, right = max(0, start), min(len(audio), start + size)
    if right > left:
        window[left - start:right - start] = audio[left:right]
    return window


def pitch_frequency(pitch):
    return 440. * 2 ** ((pitch - 69) / 12)


def harmonic_mask(frequencies, pitch, harmonics, cents):
    result = np.zeros(len(frequencies), dtype=bool)
    fallback = 0
    centers = []
    nyquist = frequencies[-1]
    for harmonic in harmonics:
        center = pitch_frequency(pitch) * harmonic
        if center > nyquist:
            continue
        lower, upper = center * 2 ** (-cents / 1200), center * 2 ** (cents / 1200)
        selected = np.flatnonzero((frequencies >= lower) & (frequencies <= upper))
        selected = selected[selected > 0]
        if not len(selected):
            selected = np.asarray([max(1, int(np.abs(frequencies - center).argmin()))])
            fallback += 1
        result[selected] = True
        centers.append(center)
    return result, fallback, centers


def masks_for(frequencies, target, competitor, plan):
    target_fundamental, target_fallback_1, _ = harmonic_mask(
        frequencies, target, (1,), plan["band_cents"])
    target_harmonics, target_fallback_h, _ = harmonic_mask(
        frequencies, target, (2, 3, 4, 5, 6), plan["band_cents"])
    competitor_fundamental, competitor_fallback_1, _ = harmonic_mask(
        frequencies, competitor, (1,), plan["band_cents"])
    competitor_harmonics, competitor_fallback_h, _ = harmonic_mask(
        frequencies, competitor, (2, 3, 4, 5, 6), plan["band_cents"])
    target_all = target_fundamental | target_harmonics
    competitor_all = competitor_fundamental | competitor_harmonics
    shared = target_all & competitor_all
    return {
        "target_fundamental": target_fundamental,
        "target_harmonics": target_harmonics,
        "target_all": target_all,
        "competitor_fundamental": competitor_fundamental,
        "competitor_harmonics": competitor_harmonics,
        "competitor_all": competitor_all,
        "target_unique": target_all & ~competitor_all,
        "competitor_unique": competitor_all & ~target_all,
        "shared": shared,
        "target_all_pre": target_all,
        "competitor_all_pre": competitor_all,
    }, {
        "target_fundamental": target_fallback_1,
        "target_harmonics": target_fallback_h,
        "target_all": target_fallback_1 + target_fallback_h,
        "competitor_fundamental": competitor_fallback_1,
        "competitor_harmonics": competitor_fallback_h,
        "competitor_all": competitor_fallback_1 + competitor_fallback_h,
        "target_unique": target_fallback_1 + target_fallback_h,
        "competitor_unique": competitor_fallback_1 + competitor_fallback_h,
        "shared": 0,
        "target_all_pre": target_fallback_1 + target_fallback_h,
        "competitor_all_pre": competitor_fallback_1 + competitor_fallback_h,
    }


def masked_features(window, recipe, anchor, target, competitor, variant, plan):
    amplitude = max(.001, float(np.sqrt(np.mean(window.astype(np.float64) ** 2))))
    normalized = np.asarray(window / amplitude, dtype=np.float32)
    channels = []
    diagnostics = {
        "masked_frequency_bins": [], "time_frames": [], "complex_cells": [],
        "fallback_harmonics": [], "removed_power_fraction": [],
    }
    time_bounds = PRE_WINDOW if variant is not None and variant.endswith("_pre") else ATTACK_WINDOW
    for nfft in recipe["n_fft"]:
        padded = np.pad(normalized, (nfft // 2, nfft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::recipe["hop"]]
        hann = np.hanning(nfft + 1)[:-1].astype(np.float32)
        spectrum = np.fft.rfft(frames * hann, axis=1).T
        frequencies = np.fft.rfftfreq(nfft, 1 / recipe["sample_rate"])
        masks, fallbacks = masks_for(frequencies, target, competitor, plan)
        frequency_mask = (np.zeros(len(frequencies), dtype=bool)
                          if variant is None else masks[variant])
        frame_times = np.arange(spectrum.shape[1]) * recipe["hop"] / recipe["sample_rate"]
        frame_times -= recipe["pre_onset_seconds"] + anchor
        time_mask = (frame_times >= time_bounds[0]) & (frame_times <= time_bounds[1])
        baseline_power = float(np.square(np.abs(spectrum[:, time_mask])).sum())
        removed_power = float(np.square(np.abs(spectrum[np.ix_(frequency_mask, time_mask)])).sum())
        changed = spectrum.copy()
        changed[np.ix_(frequency_mask, time_mask)] = 0
        magnitude = np.log1p(np.abs(changed) / (nfft / 2) * recipe["magnitude_scale"])
        phase = np.zeros_like(magnitude)
        carrier = np.exp(-2j * np.pi * np.arange(changed.shape[0]) * recipe["hop"] / nfft)
        phase[:, 1:] = np.angle(
            changed[:, 1:] * changed[:, :-1].conj() * carrier[:, None]) / np.pi
        location = np.linspace(0, changed.shape[0] - 1, recipe["frequency_bins"])
        lo, hi = np.floor(location).astype(int), np.ceil(location).astype(int)
        mix = (location - lo)[:, None]
        for values in (magnitude, phase):
            channels.append(values[lo] * (1 - mix) + values[hi] * mix)
        diagnostics["masked_frequency_bins"].append(int(frequency_mask.sum()))
        diagnostics["time_frames"].append(int(time_mask.sum()))
        diagnostics["complex_cells"].append(int(frequency_mask.sum() * time_mask.sum()))
        diagnostics["fallback_harmonics"].append(
            0 if variant is None else int(fallbacks[variant]))
        diagnostics["removed_power_fraction"].append(
            removed_power / baseline_power if baseline_power else 0.)
    result = np.stack(channels).astype(np.float16)
    assert np.isfinite(result).all()
    baseline = audio_features(window, recipe)
    diagnostics["feature_mean_abs_change"] = float(
        np.mean(np.abs(result.astype(np.float32) - baseline.astype(np.float32))))
    diagnostics["feature_max_abs_change"] = float(
        np.max(np.abs(result.astype(np.float32) - baseline.astype(np.float32))))
    diagnostics["empty_mask"] = sum(diagnostics["complex_cells"]) == 0
    return result, diagnostics


def candidate_mask(example):
    import torch
    mask = torch.zeros(49)
    for pitch in example["candidate_pitches"]:
        if 40 <= pitch <= 88:
            mask[pitch - 40] = 1
    return mask


def infer():
    import torch
    plan = read(RUN / "plan.json")
    check(plan)
    assert not (RUN / "inference.json").exists()
    _, recipe, tracks, examples, _ = verify_sounding_contract(SOURCE)
    allowed = {examples[index]["track_id"] for index in plan["reliable_target_ids"]}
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
            baseline[arm] = {key: np.asarray(source[key]) for key in source.files}
    baseline_position = {int(index): pos for pos, index in enumerate(baseline["budget"]["ids"])}
    times = dataset.times - recipe["pre_onset_seconds"]
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    competitors = {(row["arm"], row["index"]): row["competitor"]
                   for row in rows(MUTED / "pairs.jsonl")}
    identity_error = defaultdict(float)
    with torch.inference_mode():
        for index in plan["identity_ids"]:
            window = raw_window(dataset, examples, index)
            for arm, model in models.items():
                target = examples[index]["target_pitches"][0]
                competitor = competitors[(arm, index)]
                copied, audit = masked_features(
                    window, recipe, 0., target, competitor, None, plan)
                feature = audio_features(window, recipe)
                assert np.array_equal(copied, feature)
                assert audit["empty_mask"] and audit["feature_mean_abs_change"] == 0
                mask = candidate_mask(examples[index])[None]
                tensor = torch.from_numpy(copied.astype(np.float32))[None]
                output = model(tensor, mask)
                pos = baseline_position[index]
                actual = {
                    "pitch": output["pitch"].sigmoid().numpy()[0],
                    "raw": output["completion"].sigmoid().numpy()[0],
                    "cardinality": output["cardinality"].softmax(-1).numpy()[0],
                }
                for key, value in actual.items():
                    error = float(np.max(np.abs(value - baseline[arm][key][pos])))
                    identity_error[f"{arm}/{key}"] = max(identity_error[f"{arm}/{key}"], error)
                    assert error <= plan["identity_tolerance"]
    count, variants = len(plan["reliable_target_ids"]), len(VARIANTS)
    store = {
        arm: {
            "pitch": np.empty((count, variants, dataset.output_frames, 49), np.float32),
            "completion": np.empty((count, variants, 49), np.float32),
            "cardinality": np.empty((count, variants, 7), np.float32),
        } for arm in ARMS
    }
    diagnostics = []
    records = []
    for position, index in enumerate(plan["reliable_target_ids"]):
        target = examples[index]["target_pitches"][0]
        anchor = (acoustic[index]["reference_group_delta_seconds"] +
                  acoustic[index]["temporal"]["attack_proxy_seconds"])
        for arm_position, arm in enumerate(ARMS):
            competitor = competitors[(arm, index)]
            for variant_position, variant in enumerate(VARIANTS):
                records.append((position, variant_position, index, target, competitor,
                                anchor, arm_position, variant))
    # Features depend on competitor, so each arm is a distinct model record.
    started = time.monotonic()
    processed = 0
    for start in range(0, len(records), plan["batch_size"]):
        assert time.monotonic() - started <= plan["maximum_seconds"]
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < plan["maximum_rss_gib"] * 1024**3
        assert shutil.disk_usage(RUN).free > plan["free_space_reserve_bytes"]
        chunk = records[start:start + plan["batch_size"]]
        feature_rows, masks = [], []
        for position, variant_position, index, target, competitor, anchor, arm_position, variant in chunk:
            window = raw_window(dataset, examples, index)
            feature, audit = masked_features(
                window, recipe, anchor, target, competitor, variant, plan)
            feature_rows.append(torch.from_numpy(feature.astype(np.float32)))
            masks.append(candidate_mask(examples[index]))
            diagnostics.append({
                "position": position, "variant_position": variant_position,
                "index": index, "target": target, "competitor": competitor,
                "anchor_seconds": anchor, "arm": ARMS[arm_position],
                "variant": variant, **audit,
            })
        features = torch.stack(feature_rows)
        candidate_masks = torch.stack(masks)
        with torch.inference_mode():
            for arm_position, arm in enumerate(ARMS):
                selected = [row for row, item in enumerate(chunk) if item[6] == arm_position]
                if not selected:
                    continue
                output = models[arm](features[selected], candidate_masks[selected])
                pitch = output["pitch"].sigmoid().numpy()
                completion = output["completion"].sigmoid().numpy()
                cardinality = output["cardinality"].softmax(-1).numpy()
                for output_row, chunk_row in enumerate(selected):
                    position, variant_position = chunk[chunk_row][:2]
                    store[arm]["pitch"][position, variant_position] = pitch[output_row]
                    store[arm]["completion"][position, variant_position] = completion[output_row]
                    store[arm]["cardinality"][position, variant_position] = cardinality[output_row]
        processed += len(chunk)
        if processed % 200 < len(chunk):
            print(json.dumps({"model_variant_features": processed,
                              "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    for arm in ARMS:
        with (RUN / f"{arm}.npz").open("xb") as stream:
            np.savez(
                stream, ids=np.asarray(plan["reliable_target_ids"]),
                variants=np.asarray(VARIANTS), times=times, **store[arm])
    with (RUN / "diagnostics.jsonl").open("x") as stream:
        for row in diagnostics:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    assert processed == count * variants * len(ARMS)
    check(plan)
    write_json(RUN / "inference.json", {
        "passed": True,
        "unique_feature_variants": count * variants,
        "model_variant_features": processed,
        "identity_groups": len(plan["identity_ids"]),
        "identity_max_error": identity_error,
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
    permitted = [pitch for pitch in range(40, 89)
                 if pitch not in example["candidate_pitches"]
                 and (pitch == target or pitch not in example["target_pitches"])]
    return sorted(permitted, key=lambda pitch: (-float(values[pitch - 40]), pitch)).index(target) + 1


def decode(raw, cardinality, example, threshold):
    count = int(np.argmax(cardinality))
    joint = raw * (1 - cardinality[0])
    available = [pitch for pitch in range(40, 89)
                 if pitch not in example["candidate_pitches"]]
    order = sorted(available, key=lambda pitch: (-float(joint[pitch - 40]), pitch))
    return [pitch for pitch in order[:count] if joint[pitch - 40] >= threshold]


def distribution(values):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"n": 0}
    return {
        "n": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
        "p10": float(np.quantile(array, .1)), "p25": float(np.quantile(array, .25)),
        "p75": float(np.quantile(array, .75)), "p90": float(np.quantile(array, .9)),
    }


def analyze():
    plan = read(RUN / "plan.json")
    check(plan)
    inference = read(RUN / "inference.json")
    assert inference["passed"] and not (RUN / "summary.json").exists()
    _, _, _, examples, _ = verify_sounding_contract(SOURCE)
    output, baseline = {}, {}
    for arm in ARMS:
        with np.load(RUN / f"{arm}.npz", allow_pickle=False) as source:
            output[arm] = {key: np.asarray(source[key]) for key in source.files}
        with np.load(FRAME / f"{arm}.npz", allow_pickle=False) as source:
            baseline[arm] = {key: np.asarray(source[key]) for key in source.files}
    baseline_position = {int(index): pos for pos, index in enumerate(baseline["budget"]["ids"])}
    output_position = {index: pos for pos, index in enumerate(plan["reliable_target_ids"])}
    variant_position = {name: pos for pos, name in enumerate(VARIANTS)}
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    competitors = {(row["arm"], row["index"]): row["competitor"]
                   for row in rows(MUTED / "pairs.jsonl")}
    times = baseline["budget"]["times"]
    target_records = []
    for index in plan["reliable_target_ids"]:
        example = examples[index]
        target = example["target_pitches"][0]
        anchor = (acoustic[index]["reference_group_delta_seconds"] +
                  acoustic[index]["temporal"]["attack_proxy_seconds"])
        frames = np.flatnonzero((times - anchor >= 0) & (times - anchor <= .08))
        for arm in ARMS:
            competitor = competitors[(arm, index)]
            base_pos, out_pos = baseline_position[index], output_position[index]
            base_score = baseline[arm]["pitch"][base_pos, frames].mean(0)
            base_completion = baseline[arm]["raw"][base_pos]
            base_cardinality = baseline[arm]["cardinality"][base_pos]
            base_decoded = decode(base_completion, base_cardinality, example, plan["threshold"])
            for variant in VARIANTS:
                pos = variant_position[variant]
                changed_score = output[arm]["pitch"][out_pos, pos, frames].mean(0)
                completion = output[arm]["completion"][out_pos, pos]
                cardinality = output[arm]["cardinality"][out_pos, pos]
                decoded = decode(completion, cardinality, example, plan["threshold"])
                target_delta = float(changed_score[target - 40] - base_score[target - 40])
                competitor_delta = float(
                    changed_score[competitor - 40] - base_score[competitor - 40])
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
                    "completion_target_delta": float(
                        completion[target - 40] - base_completion[target - 40]),
                    "completion_competitor_delta": float(
                        completion[competitor - 40] - base_completion[competitor - 40]),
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
                selected = [row for row in target_records
                            if row["arm"] == arm and row["variant"] == variant
                            and (technique == "all" or row["technique"] == technique)]
                target_summary[arm][technique][variant] = {
                    "targets": len(selected),
                    "target_delta": distribution([row["target_delta"] for row in selected]),
                    "competitor_delta": distribution(
                        [row["competitor_delta"] for row in selected]),
                    "specificity_delta": distribution(
                        [row["specificity_delta"] for row in selected]),
                    "target_decreased_more": sum(
                        row["specificity_delta"] < 0 for row in selected),
                    "target_abs_change_ge_005": sum(
                        abs(row["target_delta"]) >= .05 for row in selected),
                    "competitor_abs_change_ge_005": sum(
                        abs(row["competitor_delta"]) >= .05 for row in selected),
                    "rank_improved": sum(
                        row["variant_rank"] < row["baseline_rank"] for row in selected),
                    "rank_worsened": sum(
                        row["variant_rank"] > row["baseline_rank"] for row in selected),
                    "baseline_top1": sum(row["baseline_rank"] == 1 for row in selected),
                    "variant_top1": sum(row["variant_rank"] == 1 for row in selected),
                    "baseline_target_decoded": sum(
                        row["baseline_target_decoded"] for row in selected),
                    "variant_target_decoded": sum(
                        row["variant_target_decoded"] for row in selected),
                    "count_changed": sum(
                        row["baseline_count"] != row["variant_count"] for row in selected),
                    "completion_target_delta": distribution(
                        [row["completion_target_delta"] for row in selected]),
                    "completion_competitor_delta": distribution(
                        [row["completion_competitor_delta"] for row in selected]),
                }
    diagnostics = rows(RUN / "diagnostics.jsonl")
    diagnostic_summary = {}
    for arm in ARMS:
        diagnostic_summary[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            diagnostic_summary[arm][technique] = {}
            ids = {index for index in plan["reliable_target_ids"]
                   if technique == "all" or acoustic[index]["technique"] == technique}
            for variant in VARIANTS:
                selected = [row for row in diagnostics
                            if row["arm"] == arm and row["variant"] == variant
                            and row["index"] in ids]
                diagnostic_summary[arm][technique][variant] = {
                    "records": len(selected),
                    "empty_masks": sum(row["empty_mask"] for row in selected),
                    "frequency_bins": distribution(
                        [sum(row["masked_frequency_bins"]) for row in selected]),
                    "complex_cells": distribution(
                        [sum(row["complex_cells"]) for row in selected]),
                    "fallback_harmonics": distribution(
                        [sum(row["fallback_harmonics"]) for row in selected]),
                    "removed_power_fraction_mean": distribution(
                        [float(np.mean(row["removed_power_fraction"])) for row in selected]),
                    "feature_mean_abs_change": distribution(
                        [row["feature_mean_abs_change"] for row in selected]),
                    "feature_max_abs_change": distribution(
                        [row["feature_max_abs_change"] for row in selected]),
                }
    contrasts = {}
    for arm in ARMS:
        contrasts[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            selected = [row for row in target_records
                        if row["arm"] == arm
                        and (technique == "all" or row["technique"] == technique)]
            by_key = {(row["index"], row["variant"]): row for row in selected}
            ids = sorted({row["index"] for row in selected})
            values = [
                by_key[(index, "target_all")]["specificity_delta"] -
                by_key[(index, "competitor_all")]["specificity_delta"]
                for index in ids
            ]
            attack_pre_target = [
                by_key[(index, "target_all")]["specificity_delta"] -
                by_key[(index, "target_all_pre")]["specificity_delta"]
                for index in ids
            ]
            attack_pre_competitor = [
                by_key[(index, "competitor_all")]["specificity_delta"] -
                by_key[(index, "competitor_all_pre")]["specificity_delta"]
                for index in ids
            ]
            contrasts[arm][technique] = {
                "target_minus_competitor_selectivity": distribution(values),
                "correct_direction": sum(value < 0 for value in values),
                "target_attack_minus_pre": distribution(attack_pre_target),
                "competitor_attack_minus_pre": distribution(attack_pre_competitor),
            }
    summary = {
        "plan_sha256": sha(RUN / "plan.json"),
        "inference": inference,
        "target_summary": target_summary,
        "diagnostics": diagnostic_summary,
        "contrasts": contrasts,
        "target_records": len(target_records),
        "diagnostic_records": len(diagnostics),
        "training": False,
        "independent_generalization": False,
        "output_sha256": {"targets.jsonl": sha(RUN / "targets.jsonl")},
    }
    check(plan)
    write_json(RUN / "summary.json", summary)
    print(json.dumps({
        "muted": {arm: target_summary[arm]["palm-mute"] for arm in ARMS},
        "contrasts": {arm: contrasts[arm]["palm-mute"] for arm in ARMS},
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "infer", "analyze"))
    args = parser.parse_args()
    {"freeze": freeze, "infer": infer, "analyze": analyze}[args.action]()
