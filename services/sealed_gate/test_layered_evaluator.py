from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from catalog import canonical_json
from layered_evaluator import (
    ReferenceItem,
    _review_content_digest,
    build_public_commitment,
    evaluate,
    load_references,
    sha256_file,
)


class LayeredEvaluatorTest(unittest.TestCase):
    def references(self) -> list[ReferenceItem]:
        return [
            ReferenceItem(
                blind_id="blind-a-" + "a" * 24,
                layer="a",
                events=[
                    {"onset": 0.1, "pitch": 64},
                    {"onset": 0.3, "pitch": 64},
                ],
            ),
            ReferenceItem(
                blind_id="blind-b-" + "b" * 24,
                layer="b",
                events=[
                    {
                        "event_id": "member:0",
                        "pitch": 64,
                        "positions": [
                            {"string": 1, "fret": 0},
                            {"string": 2, "fret": 5},
                        ],
                    }
                ],
                excluded_events=1,
            ),
            ReferenceItem(
                blind_id="blind-c-" + "c" * 24,
                layer="c",
                events=[
                    {
                        "onset": 0.1,
                        "offset": 0.2,
                        "string": 1,
                        "fret": 0,
                    },
                    {
                        "onset": 0.3,
                        "offset": 0.4,
                        "string": 1,
                        "fret": 0,
                    },
                ],
            ),
        ]

    def predictions(self) -> dict[str, dict]:
        references = self.references()
        return {
            references[0].blind_id: {
                "layer": "a",
                "events": [
                    {"onset": 0.1, "pitch": 64},
                    {"onset": 0.3, "pitch": 64},
                ],
            },
            references[1].blind_id: {
                "layer": "b",
                "events": [
                    {
                        "event_id": "member:0",
                        "pitch": 64,
                        "string": 1,
                        "fret": 0,
                    }
                ],
            },
            references[2].blind_id: {
                "layer": "c",
                "events": [
                    {"onset": 0.1, "string": 1, "fret": 0},
                    {"onset": 0.3, "string": 1, "fret": 0},
                ],
            },
        }

    def evaluate(self, predictions: dict[str, dict]) -> dict:
        return evaluate(
            self.references(),
            predictions,
            model_version="candidate-v1",
            reference_manifest_name="references.json",
            reference_manifest_sha256="a" * 64,
            prediction_manifest_name="predictions.json",
            prediction_manifest_sha256="b" * 64,
            coverage_requirements={"a": 1, "b": 1, "c": 1},
        )

    def test_passes_all_layers_for_exact_predictions(self) -> None:
        report = self.evaluate(self.predictions())

        self.assertTrue(report["gate"]["passed"])
        self.assertEqual(report["layers"]["layer_a"]["onset"]["f1"], 1)
        self.assertEqual(report["layers"]["layer_a"]["pitch"]["f1"], 1)
        self.assertEqual(
            report["layers"]["layer_b"]["position"]["f1"],
            1,
        )
        self.assertEqual(report["layers"]["layer_c"]["tab"]["f1"], 1)
        self.assertEqual(
            report["layers"]["layer_c"]["repeated_note_recall"],
            1,
        )

    def test_fails_position_gate_and_hides_private_identities(self) -> None:
        predictions = self.predictions()
        layer_b_id = self.references()[1].blind_id
        predictions[layer_b_id]["events"][0]["string"] = 6
        predictions[layer_b_id]["events"][0]["fret"] = 24

        report = self.evaluate(predictions)
        self.assertFalse(report["gate"]["passed"])
        self.assertFalse(report["gate"]["checks"]["layer_b_position_f1"])
        commitment = build_public_commitment(
            report,
            report_name="report.json",
            report_sha256="c" * 64,
            forbidden_identities=predictions,
        )
        rendered = canonical_json(commitment)
        for blind_id in predictions:
            self.assertNotIn(blind_id.encode("utf-8"), rendered)

    def test_loads_approved_reference_hash_chain(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "reviews" / "layer-a").mkdir(parents=True)
            (root / "reviews" / "layer-b").mkdir(parents=True)
            (root / "reviews" / "layer-c").mkdir(parents=True)
            (root / "references" / "layer-a").mkdir(parents=True)
            (root / "references" / "layer-c").mkdir(parents=True)
            references = self.references()
            plan_path = root / "plan.json"
            acquisition_path = root / "acquisition.json"
            plan_path.write_text("{}", encoding="utf-8")
            acquisition_path.write_text("{}", encoding="utf-8")
            lattice_path = root / "lattice.json"
            lattice_path.write_text(
                json.dumps(
                    {
                        "scores": [
                            {
                                "blind_id": references[1].blind_id,
                                "members": [
                                    {
                                        "member_id": "member",
                                        "events": [
                                            {
                                                "pitch": 64,
                                                "positions": [
                                                    {"string": 1, "fret": 0}
                                                ],
                                            },
                                            {
                                                "pitch": 20,
                                                "positions": [],
                                            },
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            layers = {"layer_a": [], "layer_b": [], "layer_c": []}
            for reference in references:
                review_path = (
                    root
                    / "reviews"
                    / f"layer-{reference.layer}"
                    / f"{reference.blind_id}.json"
                )
                review = {
                    "schema_version": 1,
                    "kind": "sealed-evaluation-reference-review",
                    "blind_id": reference.blind_id,
                    "layer": reference.layer,
                    "revision": 1,
                    "status": "approved",
                    "checks": {"complete": True},
                    "notes": "",
                    "exception_resolution": "resolved",
                    "reference_path": None,
                    "reference_sha256": None,
                    "reference_events": 0,
                    "rejection_reason": None,
                    "primary_review": None,
                    "secondary_review": None,
                    "approval": {"reviewer_alias": "reviewer"},
                    "updated_at": "2026-01-01T00:00:00Z",
                    "history": [],
                }
                entry = {
                    "blind_id": reference.blind_id,
                    "review_path": review_path.relative_to(root).as_posix(),
                }
                if reference.layer in {"a", "c"}:
                    reference_path = (
                        root
                        / "references"
                        / f"layer-{reference.layer}"
                        / f"{reference.blind_id}.json"
                    )
                    document = {
                        "schema_version": 1,
                        "kind": (
                            "sealed-evaluation-layer-a-reference"
                            if reference.layer == "a"
                            else "sealed-evaluation-layer-c-reference"
                        ),
                        "blind_id": reference.blind_id,
                        "events": reference.events,
                    }
                    reference_path.write_text(
                        json.dumps(document),
                        encoding="utf-8",
                    )
                    review["reference_path"] = (
                        reference_path.relative_to(root).as_posix()
                    )
                    review["reference_sha256"] = sha256_file(reference_path)
                    review["reference_events"] = len(reference.events)
                    entry.update(
                        {
                            "reference_path": review["reference_path"],
                            "reference_sha256": review["reference_sha256"],
                            "reference_events": len(reference.events),
                        }
                    )
                else:
                    entry.update(
                        {
                            "reference_path": None,
                            "reference_sha256": None,
                            "reference_events": 0,
                        }
                    )
                review_path.write_text(
                    json.dumps(review),
                    encoding="utf-8",
                )
                entry["review_file_sha256"] = sha256_file(review_path)
                entry["review_content_sha256"] = _review_content_digest(review)
                layers[f"layer_{reference.layer}"].append(entry)
            manifest_path = root / "reviews.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "sealed-evaluation-reviewed-references",
                        "sources": {
                            "private_plan": {
                                "name": plan_path.name,
                                "sha256": sha256_file(plan_path),
                            },
                            "acquisition": {
                                "name": acquisition_path.name,
                                "sha256": sha256_file(acquisition_path),
                            },
                            "lattice": {
                                "name": lattice_path.name,
                                "sha256": sha256_file(lattice_path),
                            }
                        },
                        "layers": layers,
                    }
                ),
                encoding="utf-8",
            )

            loaded, _manifest = load_references(manifest_path)

            self.assertEqual(len(loaded), 3)
            layer_b = next(item for item in loaded if item.layer == "b")
            self.assertEqual(layer_b.excluded_events, 1)
            self.assertEqual(layer_b.events[0]["event_id"], "member:0")


if __name__ == "__main__":
    unittest.main()
