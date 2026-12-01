from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from .data_sources import sha256_file
from .onset_position import basic_pitch_cache_path, group_event_indexes
from .prepare_candidate_cache import validate_candidate_cache
from .schema import (
    ExcludedRange,
    LabeledEvent,
    TrackAnnotation,
    load_manifest,
    reject_quarantined_references,
)


AUDIT_VERSION = "residual-frontend-coverage-v1"
ONSET_THRESHOLD = 0.35
FRAME_THRESHOLD = 0.25
MINIMUM_NOTE_LENGTH_MS = 70.0
GROUP_TOLERANCE_SECONDS = 0.045
MATCH_TOLERANCE_SECONDS = 0.05
REPEAT_INTERVAL_SECONDS = 0.75
SOURCE_LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

COVERAGE_KEYS = (
    "missing_onset_group",
    "onset_group_missing_pitch",
    "onset_and_pitch_covered",
)
CANDIDATE_KEYS = (
    "events",
    "excluded_events",
    "groups",
    "active_groups",
    "inactive_groups",
    "active_events",
    "inactive_events",
    "frontend_dropped_events",
)


def _inside_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _validate_boundary(
    path: Path,
    *,
    allowed_root: Path,
    label: str,
) -> Path:
    resolved = path.resolve()
    if not _inside_root(resolved, allowed_root):
        raise ValueError(f"{label} resolves outside the allowed root")
    relative = resolved.relative_to(allowed_root)
    if any(
        part.lower() == "reviews" or "sealed" in part.lower()
        for part in relative.parts
    ):
        raise ValueError(f"{label} resolves into a protected review/sealed path")
    return resolved


def _is_excluded(onset: float, ranges: Iterable[ExcludedRange]) -> bool:
    return any(
        excluded_range.start <= onset < excluded_range.end
        for excluded_range in ranges
    )


def _physical_pitch(annotation: TrackAnnotation, event: LabeledEvent) -> int:
    return annotation.tuning[event.string - 1] + event.fret


def _repeated_indexes(events: list[LabeledEvent]) -> set[int]:
    repeated: set[int] = set()
    for index, event in enumerate(events):
        if any(
            previous.string == event.string
            and previous.fret == event.fret
            and 0 < event.onset - previous.onset <= REPEAT_INTERVAL_SECONDS
            for previous in events[:index]
        ):
            repeated.add(index)
    return repeated


def _cache_set_sha256(values: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, file_sha256 in sorted(values):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_cache(path: Path) -> tuple[list[dict[str, float | int]], int]:
    validate_candidate_cache(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return (
        [
            {
                "onset": float(event["onset"]),
                "offset": float(event["offset"]),
                "pitch": int(event["pitch"]),
                "confidence": float(event["confidence"]),
            }
            for event in payload["events"]
        ],
        int(payload["dropped"]),
    )


def _empty_counts() -> dict[str, object]:
    return {
        "tracks": 0,
        "excluded_reference_events": 0,
        "excluded_range_count": 0,
        "excluded_duration_seconds": 0.0,
        "reference_coverage": {key: 0 for key in COVERAGE_KEYS},
        "repeated_reference_coverage": {key: 0 for key in COVERAGE_KEYS},
        "candidate_frontend": {key: 0 for key in CANDIDATE_KEYS},
    }


def _add_track_counts(
    counts: dict[str, object],
    annotation: TrackAnnotation,
    candidates: list[dict[str, float | int]],
    *,
    dropped: int,
) -> None:
    eligible_reference = [
        event
        for event in annotation.events
        if not _is_excluded(event.onset, annotation.excluded_ranges)
    ]
    eligible_candidates = [
        event
        for event in candidates
        if not _is_excluded(float(event["onset"]), annotation.excluded_ranges)
    ]
    candidate_groups = group_event_indexes(
        [float(event["onset"]) for event in eligible_candidates],
        tolerance=GROUP_TOLERANCE_SECONDS,
    )
    reference_groups = group_event_indexes(
        [event.onset for event in eligible_reference],
        [event.string for event in eligible_reference],
        tolerance=GROUP_TOLERANCE_SECONDS,
    )
    references_by_candidate_group: list[list[int]] = [
        [] for _group in candidate_groups
    ]
    coverage_by_reference: dict[int, str] = {}
    for reference_indexes in reference_groups:
        reference_onset = eligible_reference[reference_indexes[0]].onset
        matches = [
            (
                group_index,
                abs(
                    float(eligible_candidates[indexes[0]]["onset"])
                    - reference_onset
                ),
            )
            for group_index, indexes in enumerate(candidate_groups)
            if abs(
                float(eligible_candidates[indexes[0]]["onset"])
                - reference_onset
            )
            <= MATCH_TOLERANCE_SECONDS
        ]
        if not matches:
            for reference_index in reference_indexes:
                coverage_by_reference[reference_index] = "missing_onset_group"
            continue
        closest_group = min(matches, key=lambda item: (item[1], item[0]))[0]
        references_by_candidate_group[closest_group].extend(reference_indexes)
        candidate_pitches = {
            int(eligible_candidates[index]["pitch"])
            for index in candidate_groups[closest_group]
        }
        for reference_index in reference_indexes:
            reference_pitch = _physical_pitch(
                annotation,
                eligible_reference[reference_index],
            )
            coverage_by_reference[reference_index] = (
                "onset_and_pitch_covered"
                if reference_pitch in candidate_pitches
                else "onset_group_missing_pitch"
            )

    repeated_indexes = _repeated_indexes(eligible_reference)
    reference_coverage = counts["reference_coverage"]
    repeated_coverage = counts["repeated_reference_coverage"]
    if not isinstance(reference_coverage, dict) or not isinstance(
        repeated_coverage,
        dict,
    ):
        raise TypeError("Invalid reference counters")
    for reference_index in range(len(eligible_reference)):
        category = coverage_by_reference[reference_index]
        reference_coverage[category] += 1
        if reference_index in repeated_indexes:
            repeated_coverage[category] += 1

    candidate_counts = counts["candidate_frontend"]
    if not isinstance(candidate_counts, dict):
        raise TypeError("Invalid candidate counters")
    candidate_counts["events"] += len(eligible_candidates)
    candidate_counts["excluded_events"] += (
        len(candidates) - len(eligible_candidates)
    )
    candidate_counts["groups"] += len(candidate_groups)
    candidate_counts["frontend_dropped_events"] += dropped
    for indexes, reference_indexes in zip(
        candidate_groups,
        references_by_candidate_group,
    ):
        candidate_counts["active_groups"] += int(bool(reference_indexes))
        candidate_counts["inactive_groups"] += int(not reference_indexes)
        reference_pitches = {
            _physical_pitch(annotation, eligible_reference[index])
            for index in reference_indexes
        }
        for candidate_index in indexes:
            active = (
                int(eligible_candidates[candidate_index]["pitch"])
                in reference_pitches
            )
            candidate_counts["active_events"] += int(active)
            candidate_counts["inactive_events"] += int(not active)

    counts["tracks"] += 1
    counts["excluded_reference_events"] += (
        len(annotation.events) - len(eligible_reference)
    )
    counts["excluded_range_count"] += len(annotation.excluded_ranges)
    counts["excluded_duration_seconds"] += sum(
        excluded_range.end - excluded_range.start
        for excluded_range in annotation.excluded_ranges
    )


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _finalize_counts(counts: dict[str, object]) -> dict[str, object]:
    reference = dict(counts["reference_coverage"])
    repeated = dict(counts["repeated_reference_coverage"])
    candidates = dict(counts["candidate_frontend"])
    reference_events = sum(int(reference[key]) for key in COVERAGE_KEYS)
    repeated_events = sum(int(repeated[key]) for key in COVERAGE_KEYS)
    if (
        int(candidates["active_groups"])
        + int(candidates["inactive_groups"])
        != int(candidates["groups"])
    ):
        raise ValueError("Candidate group accounting is inconsistent")
    if (
        int(candidates["active_events"])
        + int(candidates["inactive_events"])
        != int(candidates["events"])
    ):
        raise ValueError("Candidate event accounting is inconsistent")
    return {
        "tracks": int(counts["tracks"]),
        "references": {
            "events": reference_events,
            "excluded_events": int(counts["excluded_reference_events"]),
            "repeated_events": repeated_events,
            "coverage": reference,
            "onset_group_coverage_rate": _rate(
                reference_events - int(reference["missing_onset_group"]),
                reference_events,
            ),
            "onset_and_pitch_coverage_rate": _rate(
                int(reference["onset_and_pitch_covered"]),
                reference_events,
            ),
            "repeated_coverage": repeated,
            "repeated_onset_group_coverage_rate": _rate(
                repeated_events - int(repeated["missing_onset_group"]),
                repeated_events,
            ),
            "repeated_onset_and_pitch_coverage_rate": _rate(
                int(repeated["onset_and_pitch_covered"]),
                repeated_events,
            ),
        },
        "candidates": candidates,
        "exclusions": {
            "ranges": int(counts["excluded_range_count"]),
            "duration_seconds": round(
                float(counts["excluded_duration_seconds"]),
                9,
            ),
        },
    }


def _sum_counts(source_counts: Iterable[dict[str, object]]) -> dict[str, object]:
    total = _empty_counts()
    for counts in source_counts:
        total["tracks"] += int(counts["tracks"])
        total["excluded_reference_events"] += int(
            counts["excluded_reference_events"]
        )
        total["excluded_range_count"] += int(counts["excluded_range_count"])
        total["excluded_duration_seconds"] += float(
            counts["excluded_duration_seconds"]
        )
        for section, keys in (
            ("reference_coverage", COVERAGE_KEYS),
            ("repeated_reference_coverage", COVERAGE_KEYS),
            ("candidate_frontend", CANDIDATE_KEYS),
        ):
            target = total[section]
            source = counts[section]
            if not isinstance(target, dict) or not isinstance(source, dict):
                raise TypeError("Invalid aggregate counters")
            for key in keys:
                target[key] += int(source[key])
    return total


def audit_residual_frontend(
    sources: Iterable[tuple[str, Path]],
    *,
    candidate_cache_directory: Path,
    allowed_root: Path,
    split: str = "validation",
) -> dict[str, object]:
    root = allowed_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError("Allowed root does not exist")
    cache_directory = _validate_boundary(
        candidate_cache_directory,
        allowed_root=root,
        label="Candidate cache",
    )
    if not cache_directory.is_dir():
        raise FileNotFoundError("Candidate cache directory does not exist")

    source_values = list(sources)
    if not source_values:
        raise ValueError("At least one audit source is required")
    labels = [label for label, _path in source_values]
    if len(labels) != len(set(labels)):
        raise ValueError("Audit source labels must be unique")
    if any(not SOURCE_LABEL_PATTERN.fullmatch(label) for label in labels):
        raise ValueError("Audit source label contains unsupported characters")

    seen_manifest_paths: set[Path] = set()
    seen_track_ids: set[str] = set()
    seen_audio_paths: set[Path] = set()
    all_cache_hashes: list[tuple[str, str]] = []
    source_reports: dict[str, object] = {}
    raw_source_counts: list[dict[str, object]] = []
    for label, source_path in sorted(source_values):
        manifest_path = _validate_boundary(
            source_path,
            allowed_root=root,
            label=f"Manifest {label}",
        )
        if manifest_path in seen_manifest_paths:
            raise ValueError("Duplicate manifest identity across audit sources")
        seen_manifest_paths.add(manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest does not exist: {label}")

        all_annotations = load_manifest(manifest_path)
        annotations = [
            annotation
            for annotation in all_annotations
            if annotation.split == split
        ]
        if not annotations:
            raise ValueError(f"Manifest {label} has no records for split {split}")
        reject_quarantined_references(annotations)
        counts = _empty_counts()
        source_cache_hashes: list[tuple[str, str]] = []
        for annotation in annotations:
            if annotation.track_id in seen_track_ids:
                raise ValueError("Duplicate track identity across audit sources")
            seen_track_ids.add(annotation.track_id)
            audio_path = _validate_boundary(
                annotation.resolve_audio(manifest_path),
                allowed_root=root,
                label=f"Audio for source {label}",
            )
            if audio_path in seen_audio_paths:
                raise ValueError("Duplicate audio identity across audit sources")
            seen_audio_paths.add(audio_path)
            if not audio_path.is_file():
                raise FileNotFoundError(f"Missing audio for source {label}")

            cache_path = basic_pitch_cache_path(
                audio_path,
                cache_directory,
                onset_threshold=ONSET_THRESHOLD,
                frame_threshold=FRAME_THRESHOLD,
                minimum_note_length=MINIMUM_NOTE_LENGTH_MS,
            )
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"Missing Basic Pitch candidate cache for source {label}: "
                    f"{cache_path.name}"
                )
            candidates, dropped = _load_cache(cache_path)
            file_hash = sha256_file(cache_path)
            source_cache_hashes.append((cache_path.name, file_hash))
            all_cache_hashes.append((cache_path.name, file_hash))
            _add_track_counts(
                counts,
                annotation,
                candidates,
                dropped=dropped,
            )

        raw_source_counts.append(counts)
        source_reports[label] = {
            "manifest": {
                "name": manifest_path.name,
                "sha256": sha256_file(manifest_path),
                "records": len(all_annotations),
                "selected_records": len(annotations),
                "split": split,
            },
            "cache": {
                "files": len(source_cache_hashes),
                "set_sha256": _cache_set_sha256(source_cache_hashes),
            },
            "metrics": _finalize_counts(counts),
        }

    return {
        "version": AUDIT_VERSION,
        "aggregate_only": True,
        "contract": {
            "candidate_frontend": {
                "onset_threshold": ONSET_THRESHOLD,
                "frame_threshold": FRAME_THRESHOLD,
                "minimum_note_length_ms": MINIMUM_NOTE_LENGTH_MS,
            },
            "group_tolerance_seconds": GROUP_TOLERANCE_SECONDS,
            "match_tolerance_seconds": MATCH_TOLERANCE_SECONDS,
            "repeat_interval_seconds": REPEAT_INTERVAL_SECONDS,
            "pitch": "annotation tuning plus absolute physical fret",
            "excluded_range_rule": "start <= onset < end",
        },
        "cache": {
            "directory_name": cache_directory.name,
            "files": len(all_cache_hashes),
            "set_sha256": _cache_set_sha256(all_cache_hashes),
        },
        "totals": _finalize_counts(_sum_counts(raw_source_counts)),
        "sources": source_reports,
    }


def write_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _parse_source(value: str) -> tuple[str, Path]:
    label, separator, path_value = value.partition("=")
    if not separator or not label or not path_value:
        raise argparse.ArgumentTypeError("source must use LABEL=MANIFEST")
    return label, Path(path_value)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit fixed Basic Pitch onset/pitch candidate coverage without "
            "generating caches or exposing track-level identities."
        )
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        type=_parse_source,
        metavar="LABEL=MANIFEST",
    )
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--allowed-root", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    allowed_root = arguments.allowed_root.resolve()
    output = _validate_boundary(
        arguments.output,
        allowed_root=allowed_root,
        label="Output",
    )
    report = audit_residual_frontend(
        arguments.source,
        candidate_cache_directory=arguments.candidate_cache,
        allowed_root=allowed_root,
        split=arguments.split,
    )
    write_report(output, report)
    print(
        json.dumps(
            {
                "output": output.name,
                "sha256": sha256_file(output),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
