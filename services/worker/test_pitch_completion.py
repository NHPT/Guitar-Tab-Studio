from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from stringtrace_ml.model import PITCH_COUNT
from stringtrace_ml.onset_position import basic_pitch_cache_path
from stringtrace_ml.pitch_completion import (
    PitchCompletionDataset,
    PitchCompletionHead,
    completion_metrics,
    pitch_completion_loss,
    positive_weights,
    select_completion_candidate,
)
from stringtrace_ml.schema import (
    ExcludedRange,
    LabeledEvent,
    TrackAnnotation,
    write_manifest,
)


class PitchCompletionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "candidate-cache"
        self.cache.mkdir()
        self.features = self.root / "feature-cache"

    def write_dataset(self) -> tuple[Path, Path]:
        audio_path = self.root / "source.wav"
        audio_path.touch()
        manifest_path = self.root / "manifest.jsonl"
        write_manifest(
            manifest_path,
            [
                TrackAnnotation(
                    track_id="track-a",
                    group_id="group-a",
                    audio=audio_path.name,
                    split="train",
                    duration=2.0,
                    events=[
                        LabeledEvent(0.10, 0.20, 1, 0),
                        LabeledEvent(0.40, 0.50, 2, 1),
                        LabeledEvent(0.80, 0.90, 3, 0),
                    ],
                    excluded_ranges=[
                        ExcludedRange(0.75, 0.85, "inaudible"),
                    ],
                    tuning=[65, 59, 55, 50, 45, 40],
                )
            ],
        )
        cache_path = basic_pitch_cache_path(
            audio_path,
            self.cache,
            onset_threshold=0.35,
            frame_threshold=0.25,
            minimum_note_length=70.0,
        )
        cache_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "events": [
                        {
                            "onset": 0.11,
                            "offset": 0.21,
                            "pitch": 64,
                            "confidence": 0.9,
                        },
                        {
                            "onset": 0.12,
                            "offset": 0.24,
                            "pitch": 65,
                            "confidence": 0.8,
                        },
                        {
                            "onset": 0.41,
                            "offset": 0.51,
                            "pitch": 61,
                            "confidence": 0.7,
                        },
                        {
                            "onset": 0.80,
                            "offset": 0.90,
                            "pitch": 55,
                            "confidence": 0.6,
                        },
                    ],
                    "dropped": 0,
                }
            ),
            encoding="utf-8",
        )
        return manifest_path, audio_path

    def test_dataset_targets_only_missing_physical_pitches(self) -> None:
        manifest_path, _audio_path = self.write_dataset()
        dataset = PitchCompletionDataset(
            manifest_path,
            split="train",
            candidate_cache_directory=self.cache,
            feature_cache_directory=self.features,
        )

        self.assertEqual(len(dataset.groups), 2)
        self.assertEqual(dataset.groups[0].candidate_pitches, (64, 65))
        self.assertEqual(dataset.groups[0].target_pitches, ())
        self.assertEqual(dataset.groups[1].candidate_pitches, (61,))
        self.assertEqual(dataset.groups[1].target_pitches, (60,))
        self.assertEqual(dataset.excluded_reference_events, 1)
        self.assertEqual(dataset.excluded_candidate_events, 1)
        self.assertEqual(
            dataset.audit_counts()["positive_pitch_targets"],
            1,
        )

    def test_head_has_frozen_shape_and_parameter_count(self) -> None:
        head = PitchCompletionHead(256)
        logits = head(
            torch.zeros((3, 256)),
            torch.zeros((3, PITCH_COUNT)),
        )

        self.assertEqual(logits.shape, (3, PITCH_COUNT))
        self.assertEqual(
            sum(parameter.numel() for parameter in head.parameters()),
            50_609,
        )

    def test_loss_masks_existing_and_unsupported_pitches(self) -> None:
        positives = np.zeros(PITCH_COUNT, dtype=np.int64)
        negatives = np.ones(PITCH_COUNT, dtype=np.int64)
        positives[2] = 1
        weights, supported = positive_weights(positives, negatives)
        logits = torch.zeros((1, PITCH_COUNT), requires_grad=True)
        targets = torch.zeros((1, PITCH_COUNT))
        targets[0, 2] = 1
        eligible = torch.ones((1, PITCH_COUNT))
        eligible[0, 2] = 0

        loss = pitch_completion_loss(
            logits,
            targets,
            eligible,
            weights,
            supported,
        )

        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_metrics_and_selection_apply_frozen_gates(self) -> None:
        logits = torch.full((1, PITCH_COUNT), -10.0)
        targets = torch.zeros((1, PITCH_COUNT))
        eligible = torch.ones((1, PITCH_COUNT))
        supported = torch.zeros(PITCH_COUNT, dtype=torch.bool)
        supported[:3] = True
        targets[0, :2] = 1
        logits[0, 0] = 10
        logits[0, 2] = 10

        metrics = completion_metrics(
            logits,
            targets,
            eligible,
            supported,
            threshold=0.5,
        )
        selected = select_completion_candidate(
            [
                {
                    "epoch": 1,
                    "threshold": 0.8,
                    "precision": 0.8,
                    "recall": 0.2,
                    "f1": 0.32,
                },
                {
                    "epoch": 2,
                    "threshold": 0.9,
                    "precision": 0.7,
                    "recall": 0.5,
                    "f1": 0.58,
                },
            ]
        )

        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(selected["epoch"], 1)


if __name__ == "__main__":
    unittest.main()
