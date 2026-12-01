from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from stringtrace_ml.pitch_completion_v2_preflight import (
    alignment_contract_audit, launch_blockers, p2_structural_inventory,
    verify_source_ancestors,
)
from stringtrace_ml.pitch_completion_v2_data import FORMAL_SHA256


def source_fixture():
    raw = [
        {"raw_onset": 1.0, "raw_offset": 1.2, "pitch": 64, "string": 1, "fret": 0, "position_valid": True},
        {"raw_onset": 1.3, "raw_offset": 1.5, "pitch": 64, "string": 1, "fret": 0, "position_valid": True},
    ]
    recording = {
        "recording_id": "synthetic-fixture", "proposed_role": "P2-unread-gate",
        "content_id": "fixture-exercise", "midi_sha256": "fixture-midi", "raw_events": raw,
        "views": [
            {"modality": "directinput", "audio_sha256": "fixture-di"},
            {"modality": "micamp", "audio_sha256": "fixture-mic"},
        ],
    }
    corrections = [
        {
            "recording_id": "synthetic-fixture", "modality": view["modality"],
            "method": "onset-strength-grid-search-v1", "step_seconds": .005,
            "maximum_offset_seconds": .15, "raw_timestamps_immutable": True,
            "source_audio_sha256": view["audio_sha256"], "source_midi_sha256": "fixture-midi",
            "offset_seconds": -.075,
            "effective_events": [
                {
                    "raw_event_index": index,
                    "onset": event["raw_onset"] - .075,
                    "offset": event["raw_offset"] - .075,
                    "pitch": event["pitch"], "string": event["string"], "fret": event["fret"],
                } for index, event in enumerate(raw)
            ],
        } for view in recording["views"]
    ]
    return [recording], corrections


class AlignmentContractTest(unittest.TestCase):
    def test_all_paired_views_and_repeated_attacks_are_preserved(self):
        recordings, corrections = source_fixture()
        result = alignment_contract_audit(recordings, corrections)
        self.assertTrue(result["deterministic_correction_contract_passed"])
        self.assertEqual(result["required_audio_midi_pairs"], 2)
        self.assertFalse(result["manual_alignment_accuracy_proven"])

    def test_missing_duplicate_and_changed_raw_population_fail(self):
        recordings, corrections = source_fixture()
        for changed in (corrections[:1], corrections + corrections[:1]):
            self.assertFalse(alignment_contract_audit(recordings, changed)["deterministic_correction_contract_passed"])
        changed = copy.deepcopy(corrections)
        changed[0]["effective_events"].pop()
        self.assertFalse(alignment_contract_audit(recordings, changed)["deterministic_correction_contract_passed"])

    def test_nonfinite_excessive_and_undeclared_corrections_fail(self):
        recordings, corrections = source_fixture()
        for value in (float("nan"), float("inf"), .151, True):
            changed = copy.deepcopy(corrections)
            changed[0]["offset_seconds"] = value
            self.assertFalse(alignment_contract_audit(recordings, changed)["deterministic_correction_contract_passed"])
        changed = copy.deepcopy(corrections)
        changed[0]["effective_events"][1]["onset"] += .01
        self.assertFalse(alignment_contract_audit(recordings, changed)["deterministic_correction_contract_passed"])

    def test_source_hash_and_physical_fret_identity_are_required(self):
        recordings, corrections = source_fixture()
        changed = copy.deepcopy(corrections)
        changed[0]["source_audio_sha256"] = "different"
        self.assertFalse(alignment_contract_audit(recordings, changed)["deterministic_correction_contract_passed"])
        changed = copy.deepcopy(corrections)
        changed[0]["effective_events"][0]["fret"] = 1
        self.assertFalse(alignment_contract_audit(recordings, changed)["deterministic_correction_contract_passed"])


class TrainingPreflightTest(unittest.TestCase):
    def test_reference_notes_and_paired_views_do_not_prove_completion_population(self):
        recordings, _ = source_fixture()
        result = p2_structural_inventory(recordings)
        self.assertEqual(result["recordings"], 1)
        self.assertEqual(result["audio_views"], 2)
        self.assertEqual(result["raw_reference_events_per_underlying_recording"], 2)
        self.assertIsNone(result["eligible_missing_pitch_targets"])
        self.assertFalse(result["minimum_missing_pitch_population_proven"])
        self.assertFalse(result["P2_quality_metrics_observed"])

    def test_manual_review_and_p2_population_do_not_block_authorized_research_training(self):
        blockers = launch_blockers(
            {"manual_alignment_gate_passed": False},
            {"annotation_completeness_gate_passed": False},
            {"deterministic_correction_contract_passed": True},
            {"identity_gate_passed": True},
            {"unresolved_derivative_source_audio": 0},
            {"minimum_missing_pitch_population_proven": False},
            {"lineage_gate_passed": False},
            partition_frozen=False, cpu_recipe_frozen=False,
        )
        self.assertNotIn("P1_human_onset_review_incomplete_or_failed", blockers)
        self.assertNotIn("P1_full_audio_annotation_review_incomplete_or_failed", blockers)
        self.assertNotIn("isolated_P2_missing_pitch_population_not_proven", blockers)
        self.assertNotIn("unverified_training_source_ancestor_audio", blockers)
        self.assertIn("final_partition_and_input_hashes_not_frozen", blockers)

    def test_each_missing_gate_remains_explicit(self):
        names = launch_blockers(
            {}, {}, {}, {}, {}, {}, {}, partition_frozen=False, cpu_recipe_frozen=False,
        )
        self.assertEqual(len(names), 5)
        self.assertIn("final_partition_and_input_hashes_not_frozen", names)


class SourceAncestorTest(unittest.TestCase):
    def test_only_the_declared_original_train_audio_is_hashed(self):
        manifest = Path("manifest-fixture.jsonl")
        train = {
            "split": "train", "track_id": "consumed-train-parent", "audio": "train-parent.wav",
            "provenance": {"dataset": "GuitarSet", "audio_sha256": "parent-hash"},
            "events": [{"not_an_audio_or_model_observation": True}],
        }
        held = copy.deepcopy(train)
        held.update({"split": "test", "track_id": "protected-test", "audio": "never-open.wav"})
        lines = json.dumps(held) + "\n" + json.dumps(train) + "\n"
        child = {
            "track_id": "eligible-child",
            "provenance": {"dataset": "GuitarSet", "derived_from_audio_sha256": "parent-hash"},
        }
        observed = []

        def digest(path):
            observed.append(path)
            if path == manifest:
                return {"sha256": FORMAL_SHA256}
            if path == Path("train-parent.wav"):
                return {"sha256": "parent-hash"}
            self.fail("Unexpected source read")

        with (
            patch("stringtrace_ml.pitch_completion_v2_preflight.project_path", side_effect=lambda path: path),
            patch("stringtrace_ml.pitch_completion_v2_preflight.digests", side_effect=digest),
            patch.object(Path, "open", return_value=io.StringIO(lines)),
        ):
            result, details = verify_source_ancestors([child], manifest)
        self.assertEqual(result["derivatives_with_verified_source_audio"], 1)
        self.assertEqual(result["consumed_original_source_records_rehashed"], 1)
        self.assertFalse(result["consumed_records_used_for_model_training"])
        self.assertEqual(details[0]["verified_parent_audio"][0]["observation"], "audio-bytes-hash-only")
        self.assertNotIn(Path("never-open.wav"), observed)

    def test_parent_hash_mismatch_is_not_admitted(self):
        manifest = Path("manifest-fixture.jsonl")
        row = {
            "split": "train", "track_id": "parent", "audio": "bad-parent.wav",
            "provenance": {"dataset": "GuitarSet", "audio_sha256": "parent-hash"},
        }
        child = {"track_id": "child", "provenance": {
            "dataset": "GuitarSet", "derived_from_audio_sha256": "parent-hash",
        }}
        with (
            patch("stringtrace_ml.pitch_completion_v2_preflight.project_path", side_effect=lambda path: path),
            patch("stringtrace_ml.pitch_completion_v2_preflight.digests", side_effect=lambda path: {
                "sha256": FORMAL_SHA256 if path == manifest else "different-source-audio",
            }),
            patch.object(Path, "open", return_value=io.StringIO(json.dumps(row) + "\n")),
        ):
            with self.assertRaisesRegex(ValueError, "differs from"):
                verify_source_ancestors([child], manifest)

    def test_changed_formal_manifest_stops_before_any_parent_read(self):
        with (
            patch("stringtrace_ml.pitch_completion_v2_preflight.project_path", side_effect=lambda path: path),
            patch("stringtrace_ml.pitch_completion_v2_preflight.digests", return_value={"sha256": "changed"}),
            patch.object(Path, "open") as open_path,
        ):
            with self.assertRaisesRegex(ValueError, "frozen formal manifest"):
                verify_source_ancestors([], Path("changed-manifest.jsonl"))
            open_path.assert_not_called()


if __name__ == "__main__":
    unittest.main()
