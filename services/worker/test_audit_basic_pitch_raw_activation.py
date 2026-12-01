from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stringtrace_ml.audit_basic_pitch_raw_activation import (
    ACTIVATION_NAMES,
    PITCH_COUNT,
    CandidateGroups,
    _cache_metadata,
    _reference_targets,
    _verify_unique_annotations,
    evaluate_score_grid,
    load_raw_activation_cache,
    raw_activation_cache_path,
    sample_local_activations,
    write_raw_activation_cache,
)
from stringtrace_ml.schema import (
    ExcludedRange,
    LabeledEvent,
    TrackAnnotation,
)


class BasicPitchRawActivationAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def candidate_groups(
        self,
        *,
        onsets: tuple[float, ...] = (0.1, 0.4),
    ) -> CandidateGroups:
        cache_path = self.root / "candidate.json"
        cache_path.write_text("{}\n", encoding="utf-8")
        masks = np.zeros((len(onsets), PITCH_COUNT), dtype=np.uint8)
        if len(onsets):
            masks[0, 24] = 1
        return CandidateGroups(
            cache_path=cache_path,
            cache_sha256="a" * 64,
            onsets=np.asarray(onsets, dtype=np.float64),
            masks=masks,
            events=len(onsets),
            excluded_events=0,
        )

    def test_samples_fixed_midi_and_contour_bins(self) -> None:
        times = np.asarray([0.00, 0.04, 0.08, 0.12, 0.16])
        onset = np.zeros((5, 88), dtype=np.float32)
        note = np.zeros((5, 88), dtype=np.float32)
        contour = np.zeros((5, 264), dtype=np.float32)
        midi_40_index = 40 - 21
        midi_88_index = 88 - 21
        onset[1, midi_40_index] = 0.7
        onset[4, midi_40_index] = 0.99
        note[3, midi_40_index] = 0.8
        contour[3, midi_40_index * 3 + 1] = 0.9
        onset[2, midi_88_index] = 0.4
        note[2, midi_88_index] = 0.5
        contour[2, midi_88_index * 3 + 2] = 0.6

        sampled = sample_local_activations(
            {
                "onset": onset,
                "note": note,
                "contour": contour,
            },
            np.asarray([0.08]),
            model_times=times,
        )

        self.assertEqual(sampled.shape, (1, PITCH_COUNT, 3))
        np.testing.assert_allclose(sampled[0, 0], [0.7, 0.8, 0.9])
        np.testing.assert_allclose(sampled[0, -1], [0.4, 0.5, 0.6])

    def test_sampling_uses_nearest_frame_when_window_is_empty(self) -> None:
        output = {
            "onset": np.zeros((2, 88), dtype=np.float32),
            "note": np.zeros((2, 88), dtype=np.float32),
            "contour": np.zeros((2, 264), dtype=np.float32),
        }
        output["onset"][1, 19] = 0.6
        output["note"][1, 19] = 0.7
        output["contour"][1, 57] = 0.8

        sampled = sample_local_activations(
            output,
            np.asarray([1.0]),
            model_times=np.asarray([0.0, 0.1]),
        )

        np.testing.assert_allclose(sampled[0, 0], [0.6, 0.7, 0.8])

    def test_sampling_rejects_malformed_raw_output(self) -> None:
        with self.assertRaisesRegex(ValueError, "shapes"):
            sample_local_activations(
                {
                    "onset": np.zeros((2, 88), dtype=np.float32),
                    "note": np.zeros((2, 87), dtype=np.float32),
                    "contour": np.zeros((2, 264), dtype=np.float32),
                },
                np.asarray([0.1]),
                model_times=np.asarray([0.0, 0.1]),
            )

    def test_raw_cache_round_trip_and_semantic_hash_are_deterministic(
        self,
    ) -> None:
        groups = self.candidate_groups()
        activations = np.linspace(
            0,
            1,
            num=len(groups.onsets) * PITCH_COUNT * len(ACTIVATION_NAMES),
            dtype=np.float32,
        ).reshape(len(groups.onsets), PITCH_COUNT, len(ACTIVATION_NAMES))
        first_path = raw_activation_cache_path(groups, self.root / "raw")
        second_path = self.root / "raw/copy.npz"

        write_raw_activation_cache(first_path, groups, activations)
        write_raw_activation_cache(second_path, groups, activations)
        first, first_sha256 = load_raw_activation_cache(first_path, groups)
        second, second_sha256 = load_raw_activation_cache(
            second_path,
            groups,
        )

        np.testing.assert_array_equal(first, activations)
        np.testing.assert_array_equal(second, activations)
        self.assertEqual(first_sha256, second_sha256)
        metadata = _cache_metadata(groups)
        self.assertNotIn("track_id", metadata)
        self.assertNotIn("audio", metadata)
        self.assertNotIn("path", metadata)

    def test_raw_cache_rejects_missing_malformed_and_mismatched_input(
        self,
    ) -> None:
        groups = self.candidate_groups()
        missing = self.root / "missing.npz"
        with self.assertRaises(FileNotFoundError):
            load_raw_activation_cache(missing, groups)

        malformed = self.root / "malformed.npz"
        malformed.write_bytes(b"not an npz")
        with self.assertRaisesRegex(ValueError, "malformed"):
            load_raw_activation_cache(malformed, groups)

        activations = np.zeros(
            (len(groups.onsets), PITCH_COUNT, len(ACTIVATION_NAMES)),
            dtype=np.float32,
        )
        valid = self.root / "valid.npz"
        write_raw_activation_cache(valid, groups, activations)
        changed_masks = groups.masks.copy()
        changed_masks[0, 0] = 1
        changed = CandidateGroups(
            cache_path=groups.cache_path,
            cache_sha256=groups.cache_sha256,
            onsets=groups.onsets,
            masks=changed_masks,
            events=groups.events,
            excluded_events=groups.excluded_events,
        )
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_raw_activation_cache(valid, changed)

    def test_targets_use_annotation_tuning_and_exclusions(self) -> None:
        groups = self.candidate_groups(onsets=(0.11, 0.41))
        groups.masks[0, 64 - 40] = 1
        groups.masks[1, 61 - 40] = 1
        annotation = TrackAnnotation(
            track_id="track-a",
            group_id="group-a",
            audio="source.wav",
            split="train",
            duration=2.0,
            tuning=[65, 59, 55, 50, 45, 40],
            events=[
                LabeledEvent(0.10, 0.20, 1, 0),
                LabeledEvent(0.40, 0.50, 2, 1),
                LabeledEvent(0.80, 0.90, 3, 0),
                LabeledEvent(1.20, 1.30, 4, 0),
            ],
            excluded_ranges=[
                ExcludedRange(0.75, 0.85, "inaudible"),
            ],
        )

        labels, counts = _reference_targets(annotation, groups)

        self.assertEqual(labels.shape[0], len(groups.onsets))
        self.assertTrue(labels[0, 65 - 40])
        self.assertTrue(labels[1, 60 - 40])
        self.assertEqual(int(labels.sum()), 2)
        self.assertEqual(counts.excluded_reference_events, 1)
        self.assertEqual(counts.missing_onset_reference_groups, 1)
        self.assertEqual(counts.matched_reference_groups, 2)

    def test_score_grid_preserves_all_negatives_and_passes_gate(self) -> None:
        activations = np.full(
            (2, PITCH_COUNT, len(ACTIVATION_NAMES)),
            0.01,
            dtype=np.float32,
        )
        labels = np.zeros((2, PITCH_COUNT), dtype=np.bool_)
        masks = np.zeros((2, PITCH_COUNT), dtype=np.uint8)
        labels[0, 0] = True
        labels[1, 1] = True
        activations[0, 0, :] = 0.95
        activations[1, 1, :] = 0.95

        records, selected = evaluate_score_grid(
            activations,
            labels,
            masks,
        )

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertGreaterEqual(float(selected["precision"]), 0.75)
        self.assertGreaterEqual(float(selected["recall"]), 0.10)
        representative = next(
            record
            for record in records
            if record["score"] == "onset"
            and record["threshold"] == 0.90
            and record["pitch_cap"] is None
        )
        self.assertEqual(representative["true_positive"], 2)
        self.assertEqual(
            representative["true_negative"],
            2 * PITCH_COUNT - 2,
        )

    def test_score_grid_ties_prefer_lower_midi_pitch(self) -> None:
        activations = np.zeros(
            (1, PITCH_COUNT, len(ACTIVATION_NAMES)),
            dtype=np.float32,
        )
        labels = np.zeros((1, PITCH_COUNT), dtype=np.bool_)
        masks = np.zeros((1, PITCH_COUNT), dtype=np.uint8)
        activations[0, 0, :] = 0.95
        activations[0, 1, :] = 0.95
        labels[0, 0] = True

        records, _selected = evaluate_score_grid(
            activations,
            labels,
            masks,
        )

        record = next(
            value
            for value in records
            if value["score"] == "onset"
            and value["threshold"] == 0.90
            and value["pitch_cap"] == 1
        )
        self.assertEqual(record["true_positive"], 1)
        self.assertEqual(record["false_positive"], 0)

    def test_score_grid_rejects_when_precision_recall_gate_fails(
        self,
    ) -> None:
        activations = np.full(
            (2, PITCH_COUNT, len(ACTIVATION_NAMES)),
            0.9,
            dtype=np.float32,
        )
        labels = np.zeros((2, PITCH_COUNT), dtype=np.bool_)
        masks = np.zeros((2, PITCH_COUNT), dtype=np.uint8)
        labels[:, -1] = True

        _records, selected = evaluate_score_grid(
            activations,
            labels,
            masks,
        )

        self.assertIsNone(selected)

    def test_duplicate_audio_identity_is_rejected(self) -> None:
        audio = self.root / "source.wav"
        audio.touch()
        manifest = self.root / "manifest.jsonl"
        annotations = [
            TrackAnnotation(
                track_id=f"track-{index}",
                group_id=f"group-{index}",
                audio=audio.name,
                split="train",
                duration=1.0,
                events=[],
            )
            for index in range(2)
        ]

        with self.assertRaisesRegex(ValueError, "Duplicate audio"):
            _verify_unique_annotations(
                annotations,
                manifest_path=manifest,
                training_root=self.root.resolve(),
            )

    def test_raw_cache_metadata_is_json_scalar_without_identity(self) -> None:
        groups = self.candidate_groups()
        path = self.root / "raw.npz"
        activations = np.zeros(
            (len(groups.onsets), PITCH_COUNT, len(ACTIVATION_NAMES)),
            dtype=np.float32,
        )
        write_raw_activation_cache(path, groups, activations)

        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))

        serialized = json.dumps(metadata, sort_keys=True)
        self.assertNotIn("track-a", serialized)
        self.assertNotIn("source.wav", serialized)
        self.assertNotIn(str(self.root), serialized)


if __name__ == "__main__":
    unittest.main()
