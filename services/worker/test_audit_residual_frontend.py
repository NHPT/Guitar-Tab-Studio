from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stringtrace_ml.audit_residual_frontend import (
    audit_residual_frontend,
    write_report,
)
from stringtrace_ml.onset_position import basic_pitch_cache_path
from stringtrace_ml.schema import (
    ExcludedRange,
    LabeledEvent,
    TrackAnnotation,
    write_manifest,
)


class ResidualFrontendAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.governed = self.root / "governed-v1"
        self.governed.mkdir()
        self.cache = self.governed / ".basic-pitch-cache"
        self.cache.mkdir()

    def write_source(
        self,
        *,
        label: str = "source-a",
        track_id: str = "private-track-01",
        audio_name: str = "private-audio.wav",
        events: list[LabeledEvent] | None = None,
        excluded_ranges: list[ExcludedRange] | None = None,
        tuning: list[int] | None = None,
        candidates: list[dict[str, float | int]] | None = None,
        dropped: int = 0,
    ) -> tuple[str, Path, Path]:
        audio_path = self.governed / audio_name
        audio_path.touch()
        annotation = TrackAnnotation(
            track_id=track_id,
            group_id=track_id,
            audio=audio_name,
            split="validation",
            duration=2.0,
            events=events or [LabeledEvent(0.1, 0.2, 1, 0)],
            excluded_ranges=excluded_ranges or [],
            tuning=tuning or [64, 59, 55, 50, 45, 40],
            provenance={"dataset": label},
        )
        manifest_path = self.governed / f"{label}.jsonl"
        write_manifest(manifest_path, [annotation])
        cache_path = basic_pitch_cache_path(
            audio_path,
            self.cache,
            onset_threshold=0.35,
            frame_threshold=0.25,
            minimum_note_length=70.0,
        )
        if candidates is not None:
            cache_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "events": candidates,
                        "dropped": dropped,
                    }
                ),
                encoding="utf-8",
            )
        return label, manifest_path, cache_path

    def audit(
        self,
        sources: list[tuple[str, Path]],
    ) -> dict[str, object]:
        return audit_residual_frontend(
            sources,
            candidate_cache_directory=self.cache,
            allowed_root=self.root,
        )

    def test_decomposes_coverage_repeats_exclusions_and_candidates(self) -> None:
        source = self.write_source(
            events=[
                LabeledEvent(0.10, 0.20, 1, 0),
                LabeledEvent(0.40, 0.50, 2, 1),
                LabeledEvent(0.70, 0.80, 3, 0),
                LabeledEvent(1.00, 1.10, 3, 0),
                LabeledEvent(1.20, 1.30, 4, 0),
            ],
            excluded_ranges=[
                ExcludedRange(1.15, 1.25, "inaudible"),
            ],
            tuning=[65, 59, 55, 50, 45, 40],
            candidates=[
                {
                    "onset": 0.11,
                    "offset": 0.20,
                    "pitch": 65,
                    "confidence": 0.9,
                },
                {
                    "onset": 0.41,
                    "offset": 0.50,
                    "pitch": 61,
                    "confidence": 0.8,
                },
                {
                    "onset": 0.99,
                    "offset": 1.10,
                    "pitch": 55,
                    "confidence": 0.7,
                },
                {
                    "onset": 1.20,
                    "offset": 1.30,
                    "pitch": 50,
                    "confidence": 0.6,
                },
                {
                    "onset": 1.60,
                    "offset": 1.70,
                    "pitch": 70,
                    "confidence": 0.5,
                },
            ],
            dropped=2,
        )

        report = self.audit([(source[0], source[1])])
        metrics = report["totals"]
        references = metrics["references"]
        candidates = metrics["candidates"]

        self.assertEqual(references["events"], 4)
        self.assertEqual(references["excluded_events"], 1)
        self.assertEqual(
            references["coverage"],
            {
                "missing_onset_group": 1,
                "onset_group_missing_pitch": 1,
                "onset_and_pitch_covered": 2,
            },
        )
        self.assertEqual(references["repeated_events"], 1)
        self.assertEqual(
            references["repeated_coverage"]["onset_and_pitch_covered"],
            1,
        )
        self.assertEqual(candidates["events"], 4)
        self.assertEqual(candidates["excluded_events"], 1)
        self.assertEqual(candidates["groups"], 4)
        self.assertEqual(candidates["active_groups"], 3)
        self.assertEqual(candidates["inactive_groups"], 1)
        self.assertEqual(candidates["active_events"], 2)
        self.assertEqual(candidates["inactive_events"], 2)
        self.assertEqual(candidates["frontend_dropped_events"], 2)

    def test_report_is_deterministic_and_aggregate_only(self) -> None:
        source = self.write_source(
            candidates=[
                {
                    "onset": 0.1,
                    "offset": 0.2,
                    "pitch": 64,
                    "confidence": 0.9,
                }
            ],
        )

        first = self.audit([(source[0], source[1])])
        second = self.audit([(source[0], source[1])])
        output = self.root / "reports" / "audit.json"
        write_report(output, first)
        rendered = output.read_text(encoding="utf-8")

        self.assertEqual(first, second)
        self.assertTrue(first["aggregate_only"])
        self.assertNotIn("private-track-01", rendered)
        self.assertNotIn("private-audio.wav", rendered)
        self.assertTrue(rendered.endswith("\n"))

    def test_rejects_missing_and_malformed_candidate_cache(self) -> None:
        source = self.write_source(candidates=None)
        with self.assertRaisesRegex(FileNotFoundError, "Missing Basic Pitch"):
            self.audit([(source[0], source[1])])

        source[2].write_text(
            json.dumps(
                {
                    "version": 1,
                    "events": [
                        {
                            "onset": 0.1,
                            "offset": 0.2,
                            "pitch": 64,
                            "confidence": 2.0,
                        }
                    ],
                    "dropped": 0,
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.audit([(source[0], source[1])])

    def test_rejects_duplicate_track_and_audio_identities(self) -> None:
        first = self.write_source(
            label="source-a",
            track_id="duplicate-track",
            audio_name="first.wav",
            candidates=[],
        )
        second = self.write_source(
            label="source-b",
            track_id="duplicate-track",
            audio_name="second.wav",
            candidates=[],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate track identity"):
            self.audit(
                [
                    (first[0], first[1]),
                    (second[0], second[1]),
                ]
            )

        second = self.write_source(
            label="source-b",
            track_id="different-track",
            audio_name="first.wav",
            candidates=[],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate audio identity"):
            self.audit(
                [
                    (first[0], first[1]),
                    (second[0], second[1]),
                ]
            )

    def test_rejects_review_or_sealed_paths(self) -> None:
        source = self.write_source(candidates=[])
        reviews = self.root / "reviews"
        reviews.mkdir()
        protected_manifest = reviews / "source.jsonl"
        protected_manifest.write_text(
            source[1].read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "protected review/sealed"):
            self.audit([("protected", protected_manifest)])


if __name__ == "__main__":
    unittest.main()
