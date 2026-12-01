from __future__ import annotations

import copy
import unittest

from stringtrace_ml.pitch_completion_v2_data import value_digest
from stringtrace_ml.pitch_completion_v2_gate_audit import (
    COMPLETENESS_CHECKS, COMPLETENESS_EVIDENCE_FIELDS, IMMUTABLE_REVIEW_FIELDS,
    evaluate_completeness, evaluate_manual_review, synthetic_recipe_evidence,
    validate_mixture_metadata,
)


class LineageEvidenceTests(unittest.TestCase):
    def synthetic(self):
        recipe = {
            "format_version": 1, "generator": "physical-fret-training-v1",
            "index": 2, "sample_rate": 22050, "event_specs": [[0.18, 1, 0], [0.43, 2, 7]],
        }
        return {
            "events": [
                {"onset": 0.18, "string": 1, "fret": 0},
                {"onset": 0.43, "string": 2, "fret": 7},
            ],
            "provenance": {
                "rights_basis": "original", "generator": "physical-fret-training-v1",
                "generator_recipe": recipe, "generator_recipe_sha256": value_digest(recipe),
            },
        }

    def test_verified_original_synthesis_has_no_invented_human_or_session(self):
        evidence = synthetic_recipe_evidence(self.synthetic())
        self.assertEqual(evidence["performer"], "not-applicable-original-synthesis")
        self.assertEqual(evidence["session"], "not-applicable-original-synthesis")
        self.assertEqual(evidence["generator_random_state"], "historical-rng-state-not-recorded-in-recipe")

    def test_unknown_rights_recipe_tampering_and_symbolic_mismatch_are_rejected(self):
        for mutation in ("rights", "hash", "note", "time", "nonfinite"):
            row = self.synthetic()
            if mutation == "rights":
                row["provenance"]["rights_basis"] = "unverified"
            elif mutation == "hash":
                row["provenance"]["generator_recipe"]["index"] = 999
            elif mutation == "note":
                row["events"][0]["fret"] = 1
            elif mutation == "time":
                row["events"][0]["onset"] = 0.3
            else:
                row["events"][0]["onset"] = float("nan")
            with self.assertRaises(ValueError):
                synthetic_recipe_evidence(row)

    def test_mixture_chain_parameters_and_output_identity_must_match(self):
        provenance = {
            "mixture_generator": "procedural-accompaniment-v1", "mixture_seed": 17,
            "target_snr_db": 3, "derived_from_audio_sha256": "parent",
            "mixture_sha256": "mixture", "separation_model": "declared-model",
        }
        metadata = {
            "generator": "procedural-accompaniment-v1", "seed": 17, "target_snr_db": 3,
            "source_audio_sha256": "parent", "mixture_sha256": "mixture",
            "separation_model": "declared-model", "stem_sha256": "output",
        }
        validate_mixture_metadata(provenance, metadata, "output")
        for field in metadata:
            changed = {**metadata, field: "changed"}
            with self.assertRaises(ValueError):
                validate_mixture_metadata(provenance, changed, "output")


class HumanReviewGateTests(unittest.TestCase):
    def rows(self):
        result = []
        for index in range(3):
            row = {key: f"frozen-{key}-{index}" for key in IMMUTABLE_REVIEW_FIELDS}
            row.update({
                "sample_id": str(index), "clip_start_seconds": "0",
                "estimated_onset_seconds": "0.5", "reviewed_audio_onset_seconds": "",
                "reviewer": "", "decision": "", "notes": "",
            })
            result.append(row)
        return result

    def completed(self, offsets=(0.01, 0.01, 0.02)):
        rows = self.rows()
        for row, offset in zip(rows, offsets, strict=True):
            row.update({
                "reviewed_audio_onset_seconds": str(0.5 + offset),
                "reviewer": "fixture-human-reviewer", "decision": "approve",
            })
        return rows

    def attestation(self):
        return {
            "method": "human-audio-and-waveform-review", "human_observations_confirmed": True,
            "review_csv_sha256": "completed-csv-hash", "reviewers": ["fixture-human-reviewer"],
        }

    def gate(self, completed, attestation=None):
        return evaluate_manual_review(
            self.rows(), completed, {str(index): 1 for index in range(3)},
            attestation, "completed-csv-hash",
        )

    def test_blank_ledger_remains_pending_without_manufactured_residuals(self):
        result = self.gate(self.rows())
        self.assertEqual(result["pending"], 3)
        self.assertIsNone(result["median_absolute_residual_seconds"])
        self.assertFalse(result["manual_alignment_gate_passed"])

    def test_observations_without_bound_human_attestation_do_not_pass(self):
        for attestation in (None, {}, {**self.attestation(), "review_csv_sha256": "other-hash"}):
            result = self.gate(self.completed(), attestation)
            self.assertFalse(result["manual_review_complete"])
            self.assertIsNone(result["p95_absolute_residual_seconds"])

    def test_attested_observations_pass_only_with_both_residual_thresholds(self):
        result = self.gate(self.completed(), self.attestation())
        self.assertTrue(result["manual_alignment_gate_passed"])
        result = self.gate(self.completed((0.01, 0.01, 0.08)), self.attestation())
        self.assertTrue(result["manual_review_complete"])
        self.assertFalse(result["manual_alignment_gate_passed"])

    def test_changed_sample_membership_and_source_identities_are_rejected(self):
        for changed in (self.completed()[:-1], self.completed() + [self.completed()[0]]):
            with self.assertRaises(ValueError):
                self.gate(changed, self.attestation())
        changed = self.completed()
        changed[0]["source_audio_sha256"] = "changed"
        with self.assertRaises(ValueError):
            self.gate(changed, self.attestation())

    def test_nonfinite_and_outside_clip_onsets_are_rejected(self):
        for value in ("nan", "inf", "-0.01", "1.01"):
            changed = self.completed()
            changed[0]["reviewed_audio_onset_seconds"] = value
            with self.assertRaises(ValueError):
                self.gate(changed, self.attestation())

    def test_rejected_or_unresolved_samples_never_disappear_from_population(self):
        for decision in ("reject", "unresolved"):
            changed = copy.deepcopy(self.completed())
            changed[0]["decision"] = decision
            result = self.gate(changed, self.attestation())
            self.assertEqual(result["samples"], 3)
            self.assertEqual(result["rejected_or_unresolved"], 1)
            self.assertFalse(result["manual_alignment_gate_passed"])
            self.assertIsNone(result["median_absolute_residual_seconds"])


class CompletenessGateTests(unittest.TestCase):
    def baseline(self):
        row = {field: "frozen-" + field for field in COMPLETENESS_EVIDENCE_FIELDS}
        row.update({
            "scope": "entire-source-audio-view", "human_audio_review_confirmed": False,
            **{check: False for check in COMPLETENESS_CHECKS},
            "reviewer": "", "decision": "", "issues": [],
        })
        return [row]

    def test_blank_and_partial_reviews_remain_closed(self):
        baseline = self.baseline()
        result = evaluate_completeness(baseline, baseline)
        self.assertEqual(result["pending"], 1)
        self.assertFalse(result["annotation_completeness_gate_passed"])
        completed = copy.deepcopy(baseline)
        completed[0].update({"reviewer": "fixture-human", "decision": "approve"})
        with self.assertRaises(ValueError):
            evaluate_completeness(baseline, completed)

    def test_full_human_review_requires_source_integrity_and_no_open_issues(self):
        baseline = self.baseline()
        completed = copy.deepcopy(baseline)
        completed[0].update({
            "reviewer": "fixture-human", "decision": "approve",
            "human_audio_review_confirmed": True, **{check: True for check in COMPLETENESS_CHECKS},
        })
        self.assertTrue(evaluate_completeness(baseline, completed)["annotation_completeness_gate_passed"])
        for field in ("issues", "source_audio_sha256", "scope"):
            changed = copy.deepcopy(completed)
            changed[0][field] = ["unresolved-defect"] if field == "issues" else "changed"
            with self.assertRaises(ValueError):
                evaluate_completeness(baseline, changed)


if __name__ == "__main__":
    unittest.main()
