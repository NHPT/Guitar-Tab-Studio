from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    from .catalog import canonical_json
except ImportError:
    from catalog import canonical_json


SCHEMA_VERSION = 1
REFERENCE_MANIFEST_KIND = "sealed-evaluation-reviewed-references"
PREDICTION_KIND = "sealed-evaluation-layered-predictions"
REPORT_KIND = "sealed-evaluation-layered-report"
COMMITMENT_KIND = "sealed-evaluation-layered-report-commitment"
ONSET_TOLERANCE_SECONDS = 0.05
REPEATED_NOTE_WINDOW_SECONDS = 1.0
COVERAGE_REQUIREMENTS = {"a": 100, "b": 100, "c": 20}
THRESHOLDS = {
    "layer_a_onset_f1": 0.80,
    "layer_a_pitch_f1": 0.80,
    "layer_a_repeated_note_recall": 0.85,
    "layer_b_position_f1": 0.75,
    "layer_b_event_coverage": 0.95,
    "layer_c_tab_f1": 0.75,
    "layer_c_repeated_note_recall": 0.85,
}


@dataclass(frozen=True)
class ReferenceItem:
    blind_id: str
    layer: str
    events: list[dict[str, Any]]
    excluded_events: int = 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} cannot be read") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _safe_relative_file(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{label} path is invalid")
    candidate = root / value
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{label} does not exist")
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(f"{label} escapes the sealed root") from error
    return resolved


def _review_content_digest(review: dict[str, Any]) -> str:
    excluded = {
        "revision",
        "status",
        "updated_at",
        "history",
        "primary_review",
        "secondary_review",
        "approval",
    }
    content = {
        key: value for key, value in review.items() if key not in excluded
    }
    return hashlib.sha256(canonical_json(content)).hexdigest()


def _validate_reference_events(
    layer: str,
    blind_id: str,
    value: dict[str, Any],
) -> list[dict[str, Any]]:
    expected_kind = (
        "sealed-evaluation-layer-a-reference"
        if layer == "a"
        else "sealed-evaluation-layer-c-reference"
    )
    events = value.get("events")
    if (
        value.get("schema_version") != SCHEMA_VERSION
        or value.get("kind") != expected_kind
        or value.get("blind_id") != blind_id
        or not isinstance(events, list)
        or not events
    ):
        raise ValueError(f"Layer {layer} reference is invalid")
    rendered = []
    previous_onset = -1.0
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"Reference event {index + 1} is invalid")
        onset = event.get("onset")
        if (
            not isinstance(onset, (int, float))
            or isinstance(onset, bool)
            or not float(onset) >= previous_onset
        ):
            raise ValueError(f"Reference onset {index + 1} is invalid")
        previous_onset = float(onset)
        if layer == "a":
            pitch = event.get("pitch")
            if (
                not isinstance(pitch, int)
                or isinstance(pitch, bool)
                or not 0 <= pitch <= 127
            ):
                raise ValueError(f"Reference pitch {index + 1} is invalid")
        else:
            string = event.get("string")
            fret = event.get("fret")
            offset = event.get("offset")
            if (
                not isinstance(string, int)
                or isinstance(string, bool)
                or not 1 <= string <= 6
                or not isinstance(fret, int)
                or isinstance(fret, bool)
                or not 0 <= fret <= 24
                or not isinstance(offset, (int, float))
                or isinstance(offset, bool)
                or float(offset) <= float(onset)
            ):
                raise ValueError(
                    f"Reference string/fret event {index + 1} is invalid"
                )
        rendered.append(dict(event))
    return rendered


def _lattice_items(
    lattice: dict[str, Any],
) -> dict[str, ReferenceItem]:
    scores = lattice.get("scores")
    if not isinstance(scores, list):
        raise ValueError("Lattice scores are missing")
    items = {}
    for score in scores:
        if not isinstance(score, dict):
            raise ValueError("Lattice score is invalid")
        blind_id = score.get("blind_id")
        members = score.get("members")
        if not isinstance(blind_id, str) or not isinstance(members, list):
            raise ValueError("Lattice score identity is invalid")
        events = []
        excluded = 0
        for member in members:
            if not isinstance(member, dict):
                raise ValueError("Lattice member is invalid")
            member_id = member.get("member_id")
            member_events = member.get("events")
            if not isinstance(member_id, str) or not isinstance(
                member_events,
                list,
            ):
                raise ValueError("Lattice member events are invalid")
            for index, event in enumerate(member_events):
                if not isinstance(event, dict):
                    raise ValueError("Lattice event is invalid")
                positions = event.get("positions")
                if not isinstance(positions, list):
                    raise ValueError("Lattice positions are invalid")
                if not positions:
                    excluded += 1
                    continue
                events.append(
                    {
                        "event_id": f"{member_id}:{index}",
                        "pitch": event.get("pitch"),
                        "positions": positions,
                    }
                )
        items[blind_id] = ReferenceItem(
            blind_id=blind_id,
            layer="b",
            events=events,
            excluded_events=excluded,
        )
    return items


def load_references(
    manifest_path: Path,
) -> tuple[list[ReferenceItem], dict[str, Any]]:
    manifest = _read_object(manifest_path, "Review manifest")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("kind") != REFERENCE_MANIFEST_KIND
        or not isinstance(manifest.get("layers"), dict)
        or not isinstance(manifest.get("sources"), dict)
    ):
        raise ValueError("Unsupported review manifest")
    root = manifest_path.parent
    sources = manifest["sources"]
    source_paths = {}
    for source_name in ("private_plan", "acquisition", "lattice"):
        source = sources.get(source_name)
        if not isinstance(source, dict):
            raise ValueError(
                f"Review manifest {source_name} source is missing"
            )
        source_path = _safe_relative_file(
            root,
            source.get("name"),
            source_name,
        )
        if sha256_file(source_path) != source.get("sha256"):
            raise ValueError(f"{source_name} SHA-256 mismatch")
        source_paths[source_name] = source_path
    lattice_source = sources.get("lattice")
    assert isinstance(lattice_source, dict)
    lattice_path = source_paths["lattice"]
    lattice = _read_object(lattice_path, "Lattice")
    lattice_by_id = _lattice_items(lattice)
    references = []
    for layer in ("a", "b", "c"):
        entries = manifest["layers"].get(f"layer_{layer}")
        if not isinstance(entries, list):
            raise ValueError(f"Layer {layer} review entries are missing")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Layer {layer} review entry is invalid")
            blind_id = entry.get("blind_id")
            if not isinstance(blind_id, str):
                raise ValueError(f"Layer {layer} blind identity is invalid")
            review_path = _safe_relative_file(
                root,
                entry.get("review_path"),
                "Review",
            )
            if sha256_file(review_path) != entry.get("review_file_sha256"):
                raise ValueError("Review file SHA-256 mismatch")
            review = _read_object(review_path, "Review")
            if (
                review.get("status") != "approved"
                or review.get("blind_id") != blind_id
                or review.get("layer") != layer
                or _review_content_digest(review)
                != entry.get("review_content_sha256")
            ):
                raise ValueError("Approved review content mismatch")
            if layer == "b":
                lattice_item = lattice_by_id.get(blind_id)
                if lattice_item is None:
                    raise ValueError("Reviewed Layer B item is absent from lattice")
                references.append(lattice_item)
                continue
            reference_path = _safe_relative_file(
                root,
                entry.get("reference_path"),
                f"Layer {layer} reference",
            )
            if sha256_file(reference_path) != entry.get("reference_sha256"):
                raise ValueError(f"Layer {layer} reference SHA-256 mismatch")
            document = _read_object(reference_path, "Reference")
            events = _validate_reference_events(layer, blind_id, document)
            if len(events) != entry.get("reference_events"):
                raise ValueError(f"Layer {layer} reference event count mismatch")
            references.append(
                ReferenceItem(
                    blind_id=blind_id,
                    layer=layer,
                    events=events,
                )
            )
    identities = [reference.blind_id for reference in references]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate reviewed blind identity")
    return references, manifest


def load_predictions(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    value = _read_object(path, "Prediction manifest")
    items = value.get("items")
    model_version = value.get("model_version")
    if (
        value.get("schema_version") != SCHEMA_VERSION
        or value.get("kind") != PREDICTION_KIND
        or not isinstance(model_version, str)
        or not model_version.strip()
        or not isinstance(items, list)
    ):
        raise ValueError("Unsupported prediction manifest")
    predictions = {}
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("blind_id"), str)
            or item.get("layer") not in {"a", "b", "c"}
            or not isinstance(item.get("events"), list)
        ):
            raise ValueError("Prediction item is invalid")
        blind_id = item["blind_id"]
        if blind_id in predictions:
            raise ValueError(f"Duplicate prediction identity: {blind_id}")
        predictions[blind_id] = item
    return predictions, model_version.strip()


def _metric(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _time_matches(
    references: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any], dict[str, Any]], bool],
) -> list[tuple[int, int]]:
    candidates = []
    for reference_index, reference in enumerate(references):
        onset = reference.get("onset")
        if not isinstance(onset, (int, float)) or isinstance(onset, bool):
            raise ValueError("Reference onset is invalid")
        for prediction_index, prediction in enumerate(predictions):
            predicted_onset = prediction.get("onset")
            if (
                not isinstance(predicted_onset, (int, float))
                or isinstance(predicted_onset, bool)
            ):
                raise ValueError("Prediction onset is invalid")
            distance = abs(float(onset) - float(predicted_onset))
            if distance <= ONSET_TOLERANCE_SECONDS and predicate(
                reference,
                prediction,
            ):
                candidates.append(
                    (distance, reference_index, prediction_index)
                )
    matched_references = set()
    matched_predictions = set()
    matches = []
    for _distance, reference_index, prediction_index in sorted(candidates):
        if (
            reference_index in matched_references
            or prediction_index in matched_predictions
        ):
            continue
        matched_references.add(reference_index)
        matched_predictions.add(prediction_index)
        matches.append((reference_index, prediction_index))
    return matches


def _repeated_indices(
    events: list[dict[str, Any]],
    identity: Callable[[dict[str, Any]], object],
) -> set[int]:
    repeated = set()
    for index in range(1, len(events)):
        gap = float(events[index]["onset"]) - float(events[index - 1]["onset"])
        if (
            0 <= gap <= REPEATED_NOTE_WINDOW_SECONDS
            and identity(events[index]) == identity(events[index - 1])
        ):
            repeated.add(index)
    return repeated


def _layer_a(
    references: Iterable[ReferenceItem],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    reference_events = []
    predicted_events = []
    onset_matches = []
    pitch_matches = []
    repeated_total = 0
    repeated_matched = 0
    item_count = 0
    predicted_items = 0
    for reference in references:
        item_count += 1
        prediction = predictions.get(reference.blind_id)
        item_predictions = (
            prediction["events"] if prediction is not None else []
        )
        if prediction is not None:
            predicted_items += 1
        if not all(isinstance(event, dict) for event in item_predictions):
            raise ValueError("Layer A prediction event is invalid")
        onset = _time_matches(
            reference.events,
            item_predictions,
            lambda _reference, _prediction: True,
        )
        pitch = _time_matches(
            reference.events,
            item_predictions,
            lambda expected, actual: expected.get("pitch")
            == actual.get("pitch"),
        )
        offset_reference = len(reference_events)
        offset_prediction = len(predicted_events)
        onset_matches.extend(
            (
                reference_index + offset_reference,
                prediction_index + offset_prediction,
            )
            for reference_index, prediction_index in onset
        )
        pitch_matches.extend(
            (
                reference_index + offset_reference,
                prediction_index + offset_prediction,
            )
            for reference_index, prediction_index in pitch
        )
        repeated = _repeated_indices(
            reference.events,
            lambda event: event.get("pitch"),
        )
        matched_reference_indices = {
            reference_index for reference_index, _prediction_index in pitch
        }
        repeated_total += len(repeated)
        repeated_matched += len(repeated & matched_reference_indices)
        reference_events.extend(reference.events)
        predicted_events.extend(item_predictions)
    onset_metric = _metric(
        len(onset_matches),
        len(predicted_events) - len(onset_matches),
        len(reference_events) - len(onset_matches),
    )
    pitch_metric = _metric(
        len(pitch_matches),
        len(predicted_events) - len(pitch_matches),
        len(reference_events) - len(pitch_matches),
    )
    repeated_recall = (
        repeated_matched / repeated_total if repeated_total else None
    )
    return {
        "items": item_count,
        "predicted_items": predicted_items,
        "reference_events": len(reference_events),
        "predicted_events": len(predicted_events),
        "onset": onset_metric,
        "pitch": pitch_metric,
        "repeated_reference_events": repeated_total,
        "repeated_note_recall": repeated_recall,
    }


def _layer_b(
    references: Iterable[ReferenceItem],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    item_count = 0
    predicted_items = 0
    reference_events = 0
    predicted_events = 0
    correct = 0
    covered = 0
    excluded = 0
    for reference in references:
        item_count += 1
        excluded += reference.excluded_events
        expected = {
            event["event_id"]: event for event in reference.events
        }
        reference_events += len(expected)
        prediction = predictions.get(reference.blind_id)
        events = prediction["events"] if prediction is not None else []
        if prediction is not None:
            predicted_items += 1
        actual = {}
        for event in events:
            if not isinstance(event, dict) or not isinstance(
                event.get("event_id"),
                str,
            ):
                raise ValueError("Layer B prediction event is invalid")
            event_id = event["event_id"]
            if event_id in actual:
                raise ValueError("Duplicate Layer B event identity")
            actual[event_id] = event
        predicted_events += len(actual)
        for event_id, reference_event in expected.items():
            prediction_event = actual.get(event_id)
            if prediction_event is None:
                continue
            covered += 1
            positions = reference_event["positions"]
            position = {
                "string": prediction_event.get("string"),
                "fret": prediction_event.get("fret"),
            }
            if (
                prediction_event.get("pitch") == reference_event.get("pitch")
                and position in positions
            ):
                correct += 1
    metric = _metric(
        correct,
        predicted_events - correct,
        reference_events - correct,
    )
    return {
        "items": item_count,
        "predicted_items": predicted_items,
        "reference_events": reference_events,
        "predicted_events": predicted_events,
        "excluded_unplayable_events": excluded,
        "event_coverage": covered / reference_events if reference_events else 0,
        "position": metric,
    }


def _layer_c(
    references: Iterable[ReferenceItem],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    item_count = 0
    predicted_items = 0
    reference_events = []
    predicted_events = []
    matches = []
    repeated_total = 0
    repeated_matched = 0
    for reference in references:
        item_count += 1
        prediction = predictions.get(reference.blind_id)
        events = prediction["events"] if prediction is not None else []
        if prediction is not None:
            predicted_items += 1
        if not all(isinstance(event, dict) for event in events):
            raise ValueError("Layer C prediction event is invalid")

        def exact(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
            pitch_matches = (
                "pitch" not in expected
                or expected.get("pitch") == actual.get("pitch")
            )
            return bool(
                pitch_matches
                and expected.get("string") == actual.get("string")
                and expected.get("fret") == actual.get("fret")
            )

        item_matches = _time_matches(reference.events, events, exact)
        reference_offset = len(reference_events)
        prediction_offset = len(predicted_events)
        matches.extend(
            (
                reference_index + reference_offset,
                prediction_index + prediction_offset,
            )
            for reference_index, prediction_index in item_matches
        )
        repeated = _repeated_indices(
            reference.events,
            lambda event: (event.get("string"), event.get("fret")),
        )
        matched_reference_indices = {
            reference_index
            for reference_index, _prediction_index in item_matches
        }
        repeated_total += len(repeated)
        repeated_matched += len(repeated & matched_reference_indices)
        reference_events.extend(reference.events)
        predicted_events.extend(events)
    metric = _metric(
        len(matches),
        len(predicted_events) - len(matches),
        len(reference_events) - len(matches),
    )
    repeated_recall = (
        repeated_matched / repeated_total if repeated_total else None
    )
    return {
        "items": item_count,
        "predicted_items": predicted_items,
        "reference_events": len(reference_events),
        "predicted_events": len(predicted_events),
        "tab": metric,
        "repeated_reference_events": repeated_total,
        "repeated_note_recall": repeated_recall,
    }


def evaluate(
    references: list[ReferenceItem],
    predictions: dict[str, dict[str, Any]],
    *,
    model_version: str,
    reference_manifest_name: str,
    reference_manifest_sha256: str,
    prediction_manifest_name: str,
    prediction_manifest_sha256: str,
    coverage_requirements: dict[str, int] | None = None,
) -> dict[str, Any]:
    requirements = coverage_requirements or COVERAGE_REQUIREMENTS
    reference_ids = {reference.blind_id for reference in references}
    unknown_predictions = set(predictions) - reference_ids
    if unknown_predictions:
        raise ValueError(
            "Predictions contain identities absent from approved references"
        )
    for reference in references:
        prediction = predictions.get(reference.blind_id)
        if prediction is not None and prediction.get("layer") != reference.layer:
            raise ValueError("Prediction layer does not match approved reference")
    by_layer = {
        layer: [
            reference
            for reference in references
            if reference.layer == layer
        ]
        for layer in ("a", "b", "c")
    }
    layer_a = _layer_a(by_layer["a"], predictions)
    layer_b = _layer_b(by_layer["b"], predictions)
    layer_c = _layer_c(by_layer["c"], predictions)
    checks = {
        "layer_a_coverage": layer_a["items"] >= requirements["a"],
        "layer_a_predictions": (
            layer_a["predicted_items"] == layer_a["items"]
        ),
        "layer_a_onset_f1": (
            layer_a["onset"]["f1"] >= THRESHOLDS["layer_a_onset_f1"]
        ),
        "layer_a_pitch_f1": (
            layer_a["pitch"]["f1"] >= THRESHOLDS["layer_a_pitch_f1"]
        ),
        "layer_a_repeated_note_recall": (
            layer_a["repeated_note_recall"] is not None
            and layer_a["repeated_note_recall"]
            >= THRESHOLDS["layer_a_repeated_note_recall"]
        ),
        "layer_b_coverage": layer_b["items"] >= requirements["b"],
        "layer_b_predictions": (
            layer_b["predicted_items"] == layer_b["items"]
        ),
        "layer_b_position_f1": (
            layer_b["position"]["f1"]
            >= THRESHOLDS["layer_b_position_f1"]
        ),
        "layer_b_event_coverage": (
            layer_b["event_coverage"]
            >= THRESHOLDS["layer_b_event_coverage"]
        ),
        "layer_c_coverage": layer_c["items"] >= requirements["c"],
        "layer_c_predictions": (
            layer_c["predicted_items"] == layer_c["items"]
        ),
        "layer_c_tab_f1": (
            layer_c["tab"]["f1"] >= THRESHOLDS["layer_c_tab_f1"]
        ),
        "layer_c_repeated_note_recall": (
            layer_c["repeated_note_recall"] is not None
            and layer_c["repeated_note_recall"]
            >= THRESHOLDS["layer_c_repeated_note_recall"]
        ),
    }
    gate_passed = all(checks.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "model_version": model_version,
        "references": {
            "name": reference_manifest_name,
            "sha256": reference_manifest_sha256,
        },
        "predictions": {
            "name": prediction_manifest_name,
            "sha256": prediction_manifest_sha256,
        },
        "thresholds": THRESHOLDS,
        "coverage_requirements": requirements,
        "layers": {
            "layer_a": layer_a,
            "layer_b": layer_b,
            "layer_c": layer_c,
        },
        "gate": {
            "passed": gate_passed,
            "checks": checks,
        },
        "admitted_recordings": layer_c["items"] if gate_passed else 0,
        "disclosure": "aggregate-only",
    }


def build_public_commitment(
    report: dict[str, Any],
    *,
    report_name: str,
    report_sha256: str,
    forbidden_identities: Iterable[str],
) -> dict[str, Any]:
    commitment = {
        "schema_version": SCHEMA_VERSION,
        "kind": COMMITMENT_KIND,
        "model_version": report["model_version"],
        "report": {
            "name": report_name,
            "sha256": report_sha256,
        },
        "references": report["references"],
        "predictions": report["predictions"],
        "coverage_requirements": report["coverage_requirements"],
        "layers": report["layers"],
        "gate": report["gate"],
        "admitted_recordings": report["admitted_recordings"],
        "disclosure": "aggregate-only",
    }
    rendered = canonical_json(commitment)
    if any(
        identity.encode("utf-8") in rendered
        for identity in forbidden_identities
    ):
        raise ValueError("Public evaluator commitment discloses blind identity")
    return commitment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate approved Layer A/B/C sealed references and emit only "
            "aggregate metrics."
        )
    )
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commitment", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-pass", action="store_true")
    arguments = parser.parse_args()

    review_path = arguments.reviews.resolve()
    prediction_path = arguments.predictions.resolve()
    references, review_manifest = load_references(review_path)
    predictions, model_version = load_predictions(prediction_path)
    report = evaluate(
        references,
        predictions,
        model_version=model_version,
        reference_manifest_name=review_path.name,
        reference_manifest_sha256=sha256_file(review_path),
        prediction_manifest_name=prediction_path.name,
        prediction_manifest_sha256=sha256_file(prediction_path),
    )
    output_path = arguments.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(canonical_json(report) + b"\n")
    commitment = build_public_commitment(
        report,
        report_name=output_path.name,
        report_sha256=sha256_file(output_path),
        forbidden_identities=(
            reference.blind_id for reference in references
        ),
    )
    commitment_path = arguments.commitment.resolve()
    commitment_path.parent.mkdir(parents=True, exist_ok=True)
    commitment_path.write_bytes(canonical_json(commitment) + b"\n")
    summary = {
        "output": output_path.name,
        "output_sha256": sha256_file(output_path),
        "commitment": commitment_path.name,
        "commitment_sha256": sha256_file(commitment_path),
        "review_manifest_complete": bool(review_manifest.get("complete")),
        "gate_passed": report["gate"]["passed"],
        "layers": {
            layer: {
                "items": report["layers"][layer]["items"],
                "predicted_items": report["layers"][layer][
                    "predicted_items"
                ],
            }
            for layer in ("layer_a", "layer_b", "layer_c")
        },
    }
    print(json.dumps(summary, sort_keys=True))
    if arguments.require_complete and not review_manifest.get("complete"):
        raise RuntimeError("Reviewed reference manifest is incomplete")
    if arguments.require_pass and not report["gate"]["passed"]:
        raise RuntimeError("Layered sealed evaluation gate failed")


if __name__ == "__main__":
    main()
