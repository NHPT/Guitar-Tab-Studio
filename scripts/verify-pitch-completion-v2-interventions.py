#!/usr/bin/env python3
"""Independent full replay of fixed-weight temporal interventions."""
# ruff: noqa: E402
from __future__ import annotations

from collections import defaultdict
import json
import math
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
FRAME = BASE / "pitch-completion-v2-frames-v1"
MUTED = BASE / "pitch-completion-v2-muted-v1"
PAIR = BASE / "pitch-completion-v2-fit-transfer-resource-r1"
RUN = BASE / "pitch-completion-v2-intervention-v1"
ARMS = ("budget", "budget_p1")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frozen(plan):
    for path, expected in plan["artifact_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected, path


def feature_transform(window, recipe, amplitude):
    normalized = np.asarray(window / amplitude, dtype=np.float32)
    channels = []
    for nfft in recipe["n_fft"]:
        padded = np.pad(normalized, (nfft // 2, nfft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::recipe["hop"]]
        hann = np.hanning(nfft + 1)[:-1].astype(np.float32)
        spectrum = np.fft.rfft(frames * hann, axis=1).T
        magnitude = np.log1p(np.abs(spectrum) / (nfft / 2) * recipe["magnitude_scale"])
        phase_values = np.zeros_like(magnitude)
        carrier = np.exp(-2j * np.pi * np.arange(spectrum.shape[0]) * recipe["hop"] / nfft)
        phase_values[:, 1:] = np.angle(
            spectrum[:, 1:] * spectrum[:, :-1].conj() * carrier[:, None]) / np.pi
        locations = np.linspace(0, spectrum.shape[0] - 1, recipe["frequency_bins"])
        lower, upper = np.floor(locations).astype(int), np.ceil(locations).astype(int)
        weight = (locations - lower)[:, None]
        for values in (magnitude, phase_values):
            channels.append(values[lower] * (1 - weight) + values[upper] * weight)
    result = np.stack(channels).astype(np.float16)
    assert np.isfinite(result).all()
    return result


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


def gate(window, recipe, anchor, bounds, floor, fade):
    relative = np.arange(len(window), dtype=np.float64) / recipe["sample_rate"]
    relative -= recipe["pre_onset_seconds"] + anchor
    start, stop = bounds
    gain = np.ones(len(window), dtype=np.float32)
    gain[(relative >= start) & (relative <= stop)] = floor
    ids = (relative >= start) & (relative < start + fade)
    x = (relative[ids] - start) / fade
    gain[ids] = 1 - (1 - floor) * .5 * (1 - np.cos(np.pi * x))
    ids = (relative > stop - fade) & (relative <= stop)
    x = (relative[ids] - (stop - fade)) / fade
    gain[ids] = floor + (1 - floor) * .5 * (1 - np.cos(np.pi * x))
    return np.asarray(window * gain, dtype=np.float32), gain


def make_feature(window, recipe, anchor, variant, plan):
    original_rms = float(np.sqrt(np.mean(window.astype(np.float64) ** 2)))
    gated, gain = gate(
        window, recipe, anchor, plan["intervals_seconds"][variant],
        plan["gate_floor"], plan["gate_fade_seconds"])
    gated_rms = float(np.sqrt(np.mean(gated.astype(np.float64) ** 2)))
    amplitude = max(.001, gated_rms) if variant == "attack_recomputed" else max(.001, original_rms)
    return feature_transform(gated, recipe, amplitude), {
        "original_rms": original_rms, "gated_rms": gated_rms,
        "normalization_amplitude": amplitude, "minimum_gain": float(gain.min()),
        "attenuated_samples": int((gain < 1).sum()),
        "rms_delta_db": 20 * math.log10(max(gated_rms, 1e-12) / max(original_rms, 1e-12)),
    }


def mask_for(example):
    result = torch.zeros(49)
    for pitch in example["candidate_pitches"]:
        if 40 <= pitch <= 88:
            result[pitch - 40] = 1
    return result


def main():
    assert not (RUN / "verification.json").exists(), "Preserve intervention verification"
    plan, inference = read(RUN / "plan.json"), read(RUN / "inference.json")
    frozen(plan)
    assert inference["passed"]
    for name, expected in inference["output_sha256"].items():
        assert digests(RUN / name)["sha256"] == expected
    _, recipe, tracks, examples, _ = verify_sounding_contract(SOURCE)
    allowed = {examples[index]["track_id"] for index in plan["candidate_ids"]}
    replay = RUN / "independent-replay"
    assert not replay.exists()
    replay.mkdir()
    dataset = V2Dataset(
        [track for track in tracks if track["track_id"] in allowed],
        examples, recipe, replay, [])
    dataset.cache_budget = plan["feature_cache_mib"] * 1024**2
    dataset.audio_budget = plan["audio_cache_mib"] * 1024**2
    expected = {}
    for arm in ARMS:
        with np.load(RUN / f"{arm}.npz", allow_pickle=False) as source:
            expected[arm] = {key: np.asarray(source[key]) for key in source.files}
    variants = plan["variants"]
    assert all(expected[arm]["variants"].tolist() == variants for arm in ARMS)
    diagnostics = {
        (row["alignment"], row["position"], row["variant"]): row
        for row in rows(RUN / "diagnostics.jsonl")
    }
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
    times = dataset.times - recipe["pre_onset_seconds"]
    frame_ids = {
        name: np.flatnonzero((times >= bounds[0]) & (times <= bounds[1]))
        for name, bounds in plan["score_windows"].items()
    }
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    max_error = defaultdict(float)
    flips = defaultdict(int)
    diagnostic_error = defaultdict(float)
    started = time.monotonic()
    processed = 0
    # Verify the copied feature transform independently before any intervention comparisons.
    for index in plan["identity_ids"]:
        window = window_for(dataset, examples, index)
        amplitude = max(.001, float(np.sqrt(np.mean(window.astype(np.float64) ** 2))))
        assert np.array_equal(feature_transform(window, recipe, amplitude),
                              audio_features(window, recipe))

    def execute(records, alignment):
        nonlocal processed
        for start in range(0, len(records), plan["batch_size"]):
            assert time.monotonic() - started <= plan["maximum_seconds"]
            assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < plan["maximum_rss_gib"] * 1024**3
            assert shutil.disk_usage(RUN).free > plan["free_space_reserve_bytes"]
            chunk = records[start:start + plan["batch_size"]]
            feature_rows, masks = [], []
            for position, variant_position, index, anchor in chunk:
                window = window_for(dataset, examples, index)
                variant = variants[variant_position]
                feature, audit = make_feature(window, recipe, anchor, variant, plan)
                feature_rows.append(torch.from_numpy(feature.astype(np.float32)))
                masks.append(mask_for(examples[index]))
                expected_audit = diagnostics[(alignment, position, variant)]
                for key, value in audit.items():
                    if isinstance(value, float):
                        error = abs(value - expected_audit[key])
                        diagnostic_error[key] = max(diagnostic_error[key], error)
                        assert error < 1e-12
                    else:
                        assert value == expected_audit[key]
                assert anchor == expected_audit["anchor_seconds"]
                assert index == expected_audit["index"]
            features = torch.stack(feature_rows)
            candidate_masks = torch.stack(masks)
            with torch.inference_mode():
                for arm, model in models.items():
                    output = model(features, candidate_masks)
                    pitch = output["pitch"].sigmoid().numpy()
                    onset = output["onset"].sigmoid().numpy()
                    completion = output["completion"].sigmoid().numpy()
                    cardinality = output["cardinality"].softmax(-1).numpy()
                    for row, (position, variant_position, _, _) in enumerate(chunk):
                        if alignment == "candidate":
                            actual = {
                                "candidate_attack": pitch[row, frame_ids["attack"]].mean(0),
                                "candidate_local": pitch[row, frame_ids["local"]].mean(0),
                                "candidate_onset": onset[row, frame_ids["onset"]].max(0),
                            }
                        else:
                            actual = {
                                "acoustic_pitch": pitch[row],
                                "acoustic_completion": completion[row],
                                "acoustic_cardinality": cardinality[row],
                            }
                        for key, value in actual.items():
                            frozen_value = expected[arm][key][position, variant_position]
                            error = float(np.max(np.abs(value - frozen_value)))
                            label = f"{arm}/{key}"
                            max_error[label] = max(max_error[label], error)
                            flips[label] += int(np.count_nonzero(
                                (value >= .5) != (frozen_value >= .5)))
                            assert error <= plan["replay_tolerance"]
            processed += len(chunk)
            if processed % 200 < len(chunk):
                print(json.dumps({"replayed_features": processed,
                                  "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)

    candidate_records = [
        (position, variant_position, index, 0.)
        for position, index in enumerate(plan["candidate_ids"])
        for variant_position in range(len(variants))
    ]
    execute(candidate_records, "candidate")
    acoustic_records = [
        (position, variant_position, index,
         acoustic[index]["reference_group_delta_seconds"] +
         acoustic[index]["temporal"]["attack_proxy_seconds"])
        for position, index in enumerate(plan["reliable_target_ids"])
        for variant_position in range(len(variants))
    ]
    execute(acoustic_records, "acoustic")
    assert processed == inference["variant_features"]
    assert len(diagnostics) == processed
    frozen(plan)
    result = {
        "passed": True,
        "variant_features_replayed": processed,
        "model_records_replayed": processed * len(ARMS),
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
