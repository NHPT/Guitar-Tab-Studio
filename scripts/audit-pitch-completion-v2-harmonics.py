#!/usr/bin/env python3
"""Exploratory spectral verification of a frozen harmonic-label semantic issue."""
# ruff: noqa: E402
from collections import Counter
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import verify_commitment, DEFAULT_RUN

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
_, recipe, tracks, examples, _ = verify_commitment(ROOT / DEFAULT_RUN)
primary = json.loads((RUN / "plan.json").read_text())
tracks = {t["track_id"]: t for t in tracks}
selected = []
for index in primary["subsets"]["internal"]:
    e = examples[index]
    if not e["target_pitches"] or "naturalharmonics" not in e["track_id"]:
        continue
    t = tracks[e["track_id"]]
    for pitch in e["target_pitches"]:
        events = [v for v in t["events"] if v["pitch"] == pitch and abs(v["onset"] - e["onset"]) <= .095]
        if not events:
            raise ValueError("Harmonic target lacks its reference")
        event = min(events, key=lambda v: abs(v["onset"] - e["onset"]))
        assert event["fret"] in (5, 7, 12) and event["technique"] == "harmonic"
        selected.append((index, event))
assert len(selected) == 222
doc = ROOT / "pitch-completion-v2-harmonic-label-audit.md"
script = Path(__file__).resolve()
plan = {"kind": "exploratory-harmonic-label-audit", "target_ids": [i for i, _ in selected],
        "primary_plan_sha256": digests(RUN / "plan.json")["sha256"],
        "document_sha256": digests(doc)["sha256"], "script_sha256": digests(script)["sha256"],
        "time_window_after_reference_onset": [.08, .28], "band_cents": 35,
        "primary_labels_unchanged": True, "model_inference": False}
if (RUN / "harmonic-audit-plan.json").exists():
    raise FileExistsError("Preserve existing exploratory audit")
write_json(RUN / "harmonic-audit-plan.json", plan)
assert "start" in inspect.signature(sf.read).parameters and "frames" in inspect.signature(sf.read).parameters
verified, rows = set(), []
for index, event in selected:
    example = examples[index]
    track = tracks[example["track_id"]]
    path = project_path(ROOT / track["audio"])
    if track["track_id"] not in verified:
        assert digests(path)["sha256"] == track["audio_sha256"]
        verified.add(track["track_id"])
    info = sf.info(path)
    start = round((event["onset"] + .08) * info.samplerate)
    available = min(round(.2 * info.samplerate), info.frames - start)
    assert available > 0
    values, rate = sf.read(path, start=start, frames=available, dtype="float32", always_2d=True)
    assert values.ndim == 2 and len(values) == available and rate == info.samplerate
    mono = values.mean(1)
    nfft = max(32768, 2 ** int(np.ceil(np.log2(len(mono)))))
    magnitude = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=nfft))
    frequencies = np.fft.rfftfreq(nfft, 1 / rate)
    sounding = track["tuning"][event["string"] - 1] + {5: 24, 7: 19, 12: 12}[event["fret"]]
    label = event["pitch"]
    peaks = {}
    for name, pitch in (("label", label), ("node_harmonic", sounding)):
        hz = 440 * 2 ** ((pitch - 69) / 12)
        mask = (frequencies >= hz * 2 ** (-35 / 1200)) & (frequencies <= hz * 2 ** (35 / 1200))
        assert mask.any()
        candidates = np.flatnonzero(mask)
        k = candidates[magnitude[candidates].argmax()]
        peaks[name] = {"peak_hz": float(frequencies[k]), "amplitude": float(magnitude[k])}
    candidates = np.flatnonzero((frequencies >= 70) & (frequencies <= 2000))
    k = candidates[magnitude[candidates].argmax()]
    peak_midi = 69 + 12 * np.log2(frequencies[k] / 440)
    row = {
        "index": index, "string": event["string"], "node_position": event["fret"],
        "original_target": label, "theoretical_sounding_pitch": sounding,
        "theoretical_pitch_already_candidate": sounding in example["candidate_pitches"],
        "label_differs_from_theoretical": label != sounding, "bands": peaks,
        "node_to_label_peak_db": float(20 * np.log10(max(peaks["node_harmonic"]["amplitude"], 1e-12) / max(peaks["label"]["amplitude"], 1e-12))),
        "strongest_peak_hz_70_2000": float(frequencies[k]), "strongest_peak_midi": float(peak_midi),
        "strongest_peak_rounded_midi": int(round(peak_midi)), "read_samples": len(mono), "sample_rate": rate,
    }
    rows.append(row)
different = [r for r in rows if r["label_differs_from_theoretical"]]
db = np.asarray([r["node_to_label_peak_db"] for r in different])
result = {
    "completed": True, "targets": len(rows), "different_target_pitch": len(different),
    "different_targets_with_theoretical_pitch_already_candidate": sum(r["theoretical_pitch_already_candidate"] for r in different),
    "theoretical_band_stronger_than_label": int((db > 0).sum()),
    "median_theoretical_to_label_peak_db": float(np.median(db)),
    "strongest_peak_equals_theoretical_pitch": sum(r["strongest_peak_rounded_midi"] == r["theoretical_sounding_pitch"] for r in different),
    "strongest_peak_equals_original_target": sum(r["strongest_peak_rounded_midi"] == r["original_target"] for r in different),
    "node_positions": dict(Counter(r["node_position"] for r in rows)),
    "audio_tracks_verified": len(verified), "primary_labels_unchanged": True,
    "exploratory_not_primary_preregistered": True,
}
assert digests(doc)["sha256"] == plan["document_sha256"] and digests(script)["sha256"] == plan["script_sha256"]
verify_commitment(ROOT / DEFAULT_RUN)
with (RUN / "harmonic-audit-targets.jsonl").open("x") as stream:
    for row in rows:
        stream.write(json.dumps(row) + "\n")
write_json(RUN / "harmonic-audit-summary.json", result)
print(json.dumps(result, indent=2))
