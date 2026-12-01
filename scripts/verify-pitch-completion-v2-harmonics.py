#!/usr/bin/env python3
"""Reconcile harmonic audit spectra, candidates and frozen target identities."""
# ruff: noqa: E402
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
plan = json.loads((RUN / "harmonic-audit-plan.json").read_text())
summary = json.loads((RUN / "harmonic-audit-summary.json").read_text())
rows = [json.loads(line) for line in (RUN / "harmonic-audit-targets.jsonl").read_text().splitlines()]
_, _, tracks, examples, _ = verify_commitment(ROOT / DEFAULT_RUN)
tracks = {t["track_id"]: t for t in tracks}
assert len(rows) == len({r["index"] for r in rows}) == 222
assert {r["index"] for r in rows} == set(plan["target_ids"])
assert plan["document_sha256"] == digests(ROOT / "pitch-completion-v2-harmonic-label-audit.md")["sha256"]
assert plan["script_sha256"] == digests(ROOT / "scripts/audit-pitch-completion-v2-harmonics.py")["sha256"]
assert plan["primary_plan_sha256"] == digests(RUN / "plan.json")["sha256"]
dbs, present, peak_match, label_match = [], 0, 0, 0
for r in rows:
    e, t = examples[r["index"]], tracks[examples[r["index"]]["track_id"]]
    assert e["role"] == "internal" and e["source"] == "AG-PT-set"
    assert e["target_pitches"] == [r["original_target"]]
    expected = t["tuning"][r["string"] - 1] + {5: 24, 7: 19, 12: 12}[r["node_position"]]
    assert expected == r["theoretical_sounding_pitch"]
    assert r["theoretical_pitch_already_candidate"] == (expected in e["candidate_pitches"])
    amplitude_ratio = r["bands"]["node_harmonic"]["amplitude"] / r["bands"]["label"]["amplitude"]
    assert abs(20 * math.log10(amplitude_ratio) - r["node_to_label_peak_db"]) < 1e-10
    expected_midi = 69 + 12 * math.log2(r["strongest_peak_hz_70_2000"] / 440)
    assert abs(expected_midi - r["strongest_peak_midi"]) < 1e-10
    if r["original_target"] != expected:
        dbs.append(r["node_to_label_peak_db"])
        present += r["theoretical_pitch_already_candidate"]
        peak_match += r["strongest_peak_rounded_midi"] == expected
        label_match += r["strongest_peak_rounded_midi"] == r["original_target"]
assert len(dbs) == summary["different_target_pitch"] == 221
assert present == summary["different_targets_with_theoretical_pitch_already_candidate"] == 220
assert peak_match == summary["strongest_peak_equals_theoretical_pitch"] == 217
assert label_match == summary["strongest_peak_equals_original_target"] == 0
assert sum(x > 0 for x in dbs) == summary["theoretical_band_stronger_than_label"] == 221
assert abs(sorted(dbs)[110] - summary["median_theoretical_to_label_peak_db"]) < 1e-10
result = {
    "passed": True, "targets_reconciled": 222, "mismatched_targets": 221,
    "theoretical_pitch_already_candidate": 220, "spectral_ratios_recomputed": True,
    "primary_inputs_unchanged": True, "model_training": False, "audio_loaded_by_verifier": False,
    "output_sha256": {name: digests(RUN / name)["sha256"] for name in (
        "harmonic-audit-plan.json", "harmonic-audit-targets.jsonl", "harmonic-audit-summary.json")},
}
assert not (RUN / "harmonic-audit-verification.json").exists()
write_json(RUN / "harmonic-audit-verification.json", result)
print(json.dumps(result, indent=2))
