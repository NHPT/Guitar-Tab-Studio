#!/usr/bin/env python3
"""Independent replay of pitch-band feature masks."""
# ruff: noqa: E402
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.pitch_completion_v2_model import V2Dataset, V2Model, audio_features
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

BASE = ROOT / "apps/api/data/training"
SOURCE = BASE / "pitch-completion-v2-sounding-v1-r2"
MUTED = BASE / "pitch-completion-v2-muted-v1"
PAIR = BASE / "pitch-completion-v2-fit-transfer-resource-r1"
RUN = BASE / "pitch-completion-v2-band-intervention-v1"
ARMS = ("budget", "budget_p1")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frozen(plan):
    for path, expected in plan["artifact_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected, path


def window_for(dataset, examples, index):
    example = examples[index]
    audio = dataset.audio(dataset.tracks[example["track_id"]])
    recipe = dataset.recipe
    size = round(recipe["window_seconds"] * recipe["sample_rate"])
    start = round((example["onset"] - recipe["pre_onset_seconds"]) * recipe["sample_rate"])
    result = np.zeros(size, dtype=np.float32)
    left, right = max(0, start), min(len(audio), start + size)
    if right > left:
        result[left - start:right - start] = audio[left:right]
    return result


def frequency(pitch):
    return 440. * 2 ** ((pitch - 69) / 12)


def pitch_mask(frequencies, pitch, harmonics, cents):
    result = np.zeros(len(frequencies), dtype=bool)
    fallback = 0
    for harmonic in harmonics:
        center = frequency(pitch) * harmonic
        if center > frequencies[-1]:
            continue
        lower = center * 2 ** (-cents / 1200)
        upper = center * 2 ** (cents / 1200)
        ids = np.flatnonzero((frequencies >= lower) & (frequencies <= upper))
        ids = ids[ids != 0]
        if not len(ids):
            ids = np.asarray([max(1, int(np.abs(frequencies - center).argmin()))])
            fallback += 1
        result[ids] = True
    return result, fallback


def all_masks(frequencies, target, competitor, plan):
    target_f, tf = pitch_mask(frequencies, target, (1,), plan["band_cents"])
    target_h, th = pitch_mask(frequencies, target, (2, 3, 4, 5, 6), plan["band_cents"])
    competitor_f, cf = pitch_mask(frequencies, competitor, (1,), plan["band_cents"])
    competitor_h, ch = pitch_mask(
        frequencies, competitor, (2, 3, 4, 5, 6), plan["band_cents"])
    target_all, competitor_all = target_f | target_h, competitor_f | competitor_h
    shared = target_all & competitor_all
    return {
        "target_fundamental": target_f, "target_harmonics": target_h,
        "target_all": target_all, "competitor_fundamental": competitor_f,
        "competitor_harmonics": competitor_h, "competitor_all": competitor_all,
        "target_unique": target_all & ~competitor_all,
        "competitor_unique": competitor_all & ~target_all,
        "shared": shared, "target_all_pre": target_all,
        "competitor_all_pre": competitor_all,
    }, {
        "target_fundamental": tf, "target_harmonics": th, "target_all": tf + th,
        "competitor_fundamental": cf, "competitor_harmonics": ch,
        "competitor_all": cf + ch, "target_unique": tf + th,
        "competitor_unique": cf + ch, "shared": 0,
        "target_all_pre": tf + th, "competitor_all_pre": cf + ch,
    }


def transform(window, recipe, anchor, target, competitor, variant, plan):
    amplitude = max(.001, float(np.sqrt(np.mean(window.astype(np.float64) ** 2))))
    normalized = np.asarray(window / amplitude, dtype=np.float32)
    channels = []
    audit = {"masked_frequency_bins": [], "time_frames": [], "complex_cells": [],
             "fallback_harmonics": [], "removed_power_fraction": []}
    bounds = plan["pre_window_seconds"] if variant is not None and variant.endswith("_pre") \
        else plan["attack_window_seconds"]
    for nfft in recipe["n_fft"]:
        padded = np.pad(normalized, (nfft // 2, nfft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::recipe["hop"]]
        hann = np.hanning(nfft + 1)[:-1].astype(np.float32)
        spectrum = np.fft.rfft(frames * hann, axis=1).T
        frequencies = np.fft.rfftfreq(nfft, 1 / recipe["sample_rate"])
        masks, fallback = all_masks(frequencies, target, competitor, plan)
        frequency_ids = (np.zeros(len(frequencies), dtype=bool)
                         if variant is None else masks[variant])
        frame_times = np.arange(spectrum.shape[1]) * recipe["hop"] / recipe["sample_rate"]
        frame_times -= recipe["pre_onset_seconds"] + anchor
        time_ids = (frame_times >= bounds[0]) & (frame_times <= bounds[1])
        total_power = float(np.square(np.abs(spectrum[:, time_ids])).sum())
        removed_power = float(np.square(
            np.abs(spectrum[np.ix_(frequency_ids, time_ids)])).sum())
        spectrum = spectrum.copy()
        spectrum[np.ix_(frequency_ids, time_ids)] = 0
        magnitude = np.log1p(np.abs(spectrum) / (nfft / 2) * recipe["magnitude_scale"])
        phase = np.zeros_like(magnitude)
        carrier = np.exp(-2j * np.pi * np.arange(spectrum.shape[0]) * recipe["hop"] / nfft)
        phase[:, 1:] = np.angle(
            spectrum[:, 1:] * spectrum[:, :-1].conj() * carrier[:, None]) / np.pi
        locations = np.linspace(0, spectrum.shape[0] - 1, recipe["frequency_bins"])
        lower, upper = np.floor(locations).astype(int), np.ceil(locations).astype(int)
        weight = (locations - lower)[:, None]
        for values in (magnitude, phase):
            channels.append(values[lower] * (1 - weight) + values[upper] * weight)
        audit["masked_frequency_bins"].append(int(frequency_ids.sum()))
        audit["time_frames"].append(int(time_ids.sum()))
        audit["complex_cells"].append(int(frequency_ids.sum() * time_ids.sum()))
        audit["fallback_harmonics"].append(
            0 if variant is None else int(fallback[variant]))
        audit["removed_power_fraction"].append(
            removed_power / total_power if total_power else 0.)
    result = np.stack(channels).astype(np.float16)
    baseline = audio_features(window, recipe)
    audit["feature_mean_abs_change"] = float(
        np.mean(np.abs(result.astype(np.float32) - baseline.astype(np.float32))))
    audit["feature_max_abs_change"] = float(
        np.max(np.abs(result.astype(np.float32) - baseline.astype(np.float32))))
    audit["empty_mask"] = sum(audit["complex_cells"]) == 0
    return result, audit


def candidate_mask(example):
    result = torch.zeros(49)
    for pitch in example["candidate_pitches"]:
        if 40 <= pitch <= 88:
            result[pitch - 40] = 1
    return result


def main():
    assert not (RUN / "verification.json").exists()
    plan, inference = read(RUN / "plan.json"), read(RUN / "inference.json")
    frozen(plan)
    assert inference["passed"]
    for name, expected_hash in inference["output_sha256"].items():
        assert digests(RUN / name)["sha256"] == expected_hash
    _, recipe, tracks, examples, _ = verify_sounding_contract(SOURCE)
    allowed = {examples[index]["track_id"] for index in plan["reliable_target_ids"]}
    replay = RUN / "independent-replay"
    assert not replay.exists()
    replay.mkdir()
    dataset = V2Dataset([track for track in tracks if track["track_id"] in allowed],
                        examples, recipe, replay, [])
    dataset.cache_budget = plan["feature_cache_mib"] * 1024**2
    dataset.audio_budget = plan["audio_cache_mib"] * 1024**2
    expected = {}
    for arm in ARMS:
        with np.load(RUN / f"{arm}.npz", allow_pickle=False) as source:
            expected[arm] = {key: np.asarray(source[key]) for key in source.files}
    diagnostics = {(row["arm"], row["position"], row["variant"]): row
                   for row in rows(RUN / "diagnostics.jsonl")}
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    competitors = {(row["arm"], row["index"]): row["competitor"]
                   for row in rows(MUTED / "pairs.jsonl")}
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
    for index in plan["identity_ids"]:
        window = window_for(dataset, examples, index)
        target = examples[index]["target_pitches"][0]
        for arm in ARMS:
            competitor = competitors[(arm, index)]
            copied, audit = transform(
                window, recipe, 0., target, competitor, None, plan)
            assert np.array_equal(copied, audio_features(window, recipe))
            assert audit["empty_mask"] and audit["feature_mean_abs_change"] == 0
    max_error, flips, diagnostic_error = defaultdict(float), defaultdict(int), defaultdict(float)
    started = time.monotonic()
    processed = 0
    records = []
    for position, index in enumerate(plan["reliable_target_ids"]):
        target = examples[index]["target_pitches"][0]
        anchor = acoustic[index]["reference_group_delta_seconds"] + \
            acoustic[index]["temporal"]["attack_proxy_seconds"]
        for arm_position, arm in enumerate(ARMS):
            competitor = competitors[(arm, index)]
            for variant_position, variant in enumerate(plan["variants"]):
                records.append((position, variant_position, index, target, competitor,
                                anchor, arm_position, variant))
    for start in range(0, len(records), plan["batch_size"]):
        assert time.monotonic() - started <= plan["maximum_seconds"]
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < plan["maximum_rss_gib"] * 1024**3
        assert shutil.disk_usage(RUN).free > plan["free_space_reserve_bytes"]
        chunk = records[start:start + plan["batch_size"]]
        feature_rows, masks = [], []
        for position, _, index, target, competitor, anchor, arm_position, variant in chunk:
            window = window_for(dataset, examples, index)
            feature, audit = transform(
                window, recipe, anchor, target, competitor, variant, plan)
            feature_rows.append(torch.from_numpy(feature.astype(np.float32)))
            masks.append(candidate_mask(examples[index]))
            expected_audit = diagnostics[(ARMS[arm_position], position, variant)]
            for key, value in audit.items():
                expected_value = expected_audit[key]
                if isinstance(value, float):
                    error = abs(value - expected_value)
                    diagnostic_error[key] = max(diagnostic_error[key], error)
                    assert error < 1e-12
                else:
                    assert value == expected_value
        features, candidate_masks = torch.stack(feature_rows), torch.stack(masks)
        with torch.inference_mode():
            for arm_position, arm in enumerate(ARMS):
                selected = [row for row, item in enumerate(chunk) if item[6] == arm_position]
                if not selected:
                    continue
                output = models[arm](features[selected], candidate_masks[selected])
                actual = {
                    "pitch": output["pitch"].sigmoid().numpy(),
                    "completion": output["completion"].sigmoid().numpy(),
                    "cardinality": output["cardinality"].softmax(-1).numpy(),
                }
                for output_row, chunk_row in enumerate(selected):
                    position, variant_position = chunk[chunk_row][:2]
                    for key, values in actual.items():
                        frozen_value = expected[arm][key][position, variant_position]
                        error = float(np.max(np.abs(values[output_row] - frozen_value)))
                        label = f"{arm}/{key}"
                        max_error[label] = max(max_error[label], error)
                        flips[label] += int(np.count_nonzero(
                            (values[output_row] >= .5) != (frozen_value >= .5)))
                        assert error <= plan["replay_tolerance"]
        processed += len(chunk)
        if processed % 200 < len(chunk):
            print(json.dumps({"replayed_model_variants": processed,
                              "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    assert processed == inference["model_variant_features"]
    assert len(diagnostics) == processed
    frozen(plan)
    result = {
        "passed": True,
        "model_variant_features_replayed": processed,
        "max_error": max_error,
        "threshold_flips": flips,
        "diagnostic_max_error": diagnostic_error,
        "audio_tracks_verified": len(dataset.verified),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
        "plan_sha256": digests(RUN / "plan.json")["sha256"],
        "inference_sha256": digests(RUN / "inference.json")["sha256"],
    }
    write_json(RUN / "verification.json", result)
    feature_directory = replay / "diagnostic-features"
    assert not list(feature_directory.iterdir())
    feature_directory.rmdir()
    replay.rmdir()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
