from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .candidate_margin import calibration_partition_digest
from .data_sources import sha256_file
from .model import PITCH_COUNT, PITCH_MAX, PITCH_MIN
from .onset_position import basic_pitch_cache_path, group_event_indexes
from .prepare_candidate_cache import validate_candidate_cache
from .schema import (
    ExcludedRange,
    TrackAnnotation,
    load_manifest,
    reject_quarantined_references,
)
from .train_pitch_completion import select_tracks


AUDIT_VERSION = "basic-pitch-raw-activation-separability-v1"
CACHE_KIND = "basic-pitch-local-raw-activation-v1"
CACHE_SCHEMA_VERSION = 1
BASIC_PITCH_VERSION = "0.4.0"
BASIC_PITCH_MODEL_TREE_SHA256 = (
    "235fbb1bd06e85fc25706e6cf63344f10d60e911da6a26258128438585e3bf5e"
)
PREREGISTRATION_SHA256 = (
    "52c658f17917c1c682b231170dca88d48fec39469d8e859385fa200641b77fbc"
)
FORMAL_MANIFEST_SHA256 = (
    "cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d"
)
TRAIN_CACHE_SET_SHA256 = (
    "9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2"
)
PREDECESSOR_RESULT_SHA256 = (
    "968d3f02d98b53a830e728433c2dc7ee9c7c4647bc7300ce1c92a9abeb2b4631"
)
PARTITION_SHA256 = (
    "c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f"
)

ONSET_THRESHOLD = 0.35
FRAME_THRESHOLD = 0.25
MINIMUM_NOTE_LENGTH_MS = 70.0
GROUP_TOLERANCE_SECONDS = 0.045
MATCH_TOLERANCE_SECONDS = 0.05
ONSET_WINDOW_SECONDS = (-0.05, 0.05)
SUSTAIN_WINDOW_SECONDS = (-0.05, 0.07)
BASIC_PITCH_MIDI_OFFSET = 21
BASIC_PITCH_NOTE_BINS = 88
BASIC_PITCH_CONTOUR_BINS = 264
ACTIVATION_NAMES = ("onset_peak", "note_peak", "contour_peak")
SCORE_NAMES = (
    "onset",
    "onset_note_min",
    "onset_note_geomean",
    "all_min",
    "all_geomean",
)
THRESHOLDS = (
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
)
PITCH_CAPS: tuple[int | None, ...] = (1, 2, 3, None)
MINIMUM_PRECISION = 0.75
MINIMUM_RECALL = 0.10

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FORMAL_MANIFEST_RELATIVE = Path(
    "governed-v1/formal-training-manifest-v3.jsonl"
)
CANDIDATE_CACHE_RELATIVE = Path("governed-v1/.basic-pitch-cache")
RAW_CACHE_DIRECTORY_NAME = ".basic-pitch-raw-activation-v1"
RUNTIME_DIRECTORY_NAME = ".tmp-basic-pitch-raw-v1"
REPORT_RELATIVE = Path(
    "reports/basic-pitch-raw-activation-separability-v1.json"
)


@dataclass(frozen=True)
class CandidateGroups:
    cache_path: Path
    cache_sha256: str
    onsets: np.ndarray
    masks: np.ndarray
    events: int
    excluded_events: int


@dataclass(frozen=True)
class FrozenInputs:
    training_root: Path
    manifest_path: Path
    annotations: tuple[TrackAnnotation, ...]
    calibration_annotations: tuple[TrackAnnotation, ...]
    candidate_cache_directory: Path
    raw_cache_directory: Path
    basic_pitch_model_path: Path
    partition_counts: dict[str, object]


@dataclass(frozen=True)
class TargetCounts:
    excluded_reference_events: int
    out_of_range_reference_events: int
    matched_reference_groups: int
    missing_onset_reference_groups: int
    matched_candidate_groups: int


InferenceFunction = Callable[[Path], dict[str, np.ndarray]]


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
    reject_protected: bool = True,
) -> Path:
    resolved = path.resolve()
    if not _inside_root(resolved, allowed_root):
        raise ValueError(f"{label} resolves outside the allowed root")
    if reject_protected:
        relative = resolved.relative_to(allowed_root)
        if any(
            part.lower() == "reviews" or "sealed" in part.lower()
            for part in relative.parts
        ):
            raise ValueError(
                f"{label} resolves into a protected review/sealed path"
            )
    return resolved


def _is_excluded(
    onset: float,
    excluded_ranges: Iterable[ExcludedRange],
) -> bool:
    return any(
        excluded.start <= onset < excluded.end
        for excluded in excluded_ranges
    )


def _cache_set_sha256(values: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, file_sha256 in sorted(values):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _tree_sha256(root: Path, *, allowed_root: Path) -> str:
    resolved_root = _validate_boundary(
        root,
        allowed_root=allowed_root,
        label="Basic Pitch model",
        reject_protected=False,
    )
    if not resolved_root.is_dir():
        raise FileNotFoundError("Basic Pitch model package is missing")
    files = sorted(path for path in resolved_root.rglob("*") if path.is_file())
    if not files:
        raise ValueError("Basic Pitch model package contains no files")
    digest = hashlib.sha256()
    for path in files:
        resolved_path = _validate_boundary(
            path,
            allowed_root=allowed_root,
            label="Basic Pitch model member",
            reject_protected=False,
        )
        digest.update(
            resolved_path.relative_to(resolved_root).as_posix().encode(
                "utf-8"
            )
        )
        digest.update(b"\0")
        digest.update(sha256_file(resolved_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _basic_pitch_installation() -> tuple[Path, dict[str, str]]:
    if importlib.metadata.version("basic-pitch") != BASIC_PITCH_VERSION:
        raise ValueError(
            f"Basic Pitch {BASIC_PITCH_VERSION} is required for this audit"
        )
    spec = importlib.util.find_spec("basic_pitch")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Basic Pitch package is unavailable")
    package_directory = Path(next(iter(spec.submodule_search_locations)))
    model_path = (
        package_directory / "saved_models/icassp_2022/nmp.mlpackage"
    ).resolve()
    model_tree_sha256 = _tree_sha256(
        model_path,
        allowed_root=PROJECT_ROOT,
    )
    if model_tree_sha256 != BASIC_PITCH_MODEL_TREE_SHA256:
        raise ValueError(
            "Basic Pitch model tree hash mismatch: "
            f"expected {BASIC_PITCH_MODEL_TREE_SHA256}, "
            f"got {model_tree_sha256}"
        )
    versions = {
        name: importlib.metadata.version(name)
        for name in ("basic-pitch", "coremltools", "librosa", "numpy")
    }
    return model_path, versions


def _verify_file(
    path: Path,
    expected_sha256: str,
    *,
    label: str,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{label} hash mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )


def _candidate_groups(
    annotation: TrackAnnotation,
    *,
    manifest_path: Path,
    candidate_cache_directory: Path,
    training_root: Path,
    cache_path_override: Path | None = None,
) -> CandidateGroups:
    audio_path = _validate_boundary(
        annotation.resolve_audio(manifest_path),
        allowed_root=training_root,
        label="Calibration audio",
    )
    if not audio_path.is_file():
        raise FileNotFoundError("Calibration audio is missing")
    cache_candidate = (
        cache_path_override
        if cache_path_override is not None
        else basic_pitch_cache_path(
            audio_path,
            candidate_cache_directory,
            onset_threshold=ONSET_THRESHOLD,
            frame_threshold=FRAME_THRESHOLD,
            minimum_note_length=MINIMUM_NOTE_LENGTH_MS,
        )
    )
    cache_path = _validate_boundary(
        cache_candidate,
        allowed_root=training_root,
        label="Candidate cache",
    )
    if not cache_path.is_file():
        raise FileNotFoundError("Required Basic Pitch candidate cache is missing")
    validate_candidate_cache(cache_path)
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    raw_candidates = [
        {
            "onset": float(event["onset"]),
            "pitch": int(event["pitch"]),
        }
        for event in payload["events"]
    ]
    candidates = [
        event
        for event in raw_candidates
        if not _is_excluded(
            float(event["onset"]),
            annotation.excluded_ranges,
        )
    ]
    groups = group_event_indexes(
        [float(event["onset"]) for event in candidates],
        tolerance=GROUP_TOLERANCE_SECONDS,
    )
    onsets = np.asarray(
        [float(candidates[indexes[0]]["onset"]) for indexes in groups],
        dtype=np.float64,
    )
    masks = np.zeros((len(groups), PITCH_COUNT), dtype=np.uint8)
    for group_index, indexes in enumerate(groups):
        for candidate_index in indexes:
            pitch = int(candidates[candidate_index]["pitch"])
            if PITCH_MIN <= pitch <= PITCH_MAX:
                masks[group_index, pitch - PITCH_MIN] = 1
    return CandidateGroups(
        cache_path=cache_path,
        cache_sha256=sha256_file(cache_path),
        onsets=onsets,
        masks=masks,
        events=len(candidates),
        excluded_events=len(raw_candidates) - len(candidates),
    )


def _verify_unique_annotations(
    annotations: Iterable[TrackAnnotation],
    *,
    manifest_path: Path,
    training_root: Path,
) -> None:
    values = list(annotations)
    duplicate_tracks = sorted(
        track_id
        for track_id, count in Counter(
            annotation.track_id for annotation in values
        ).items()
        if count > 1
    )
    if duplicate_tracks:
        raise ValueError("Duplicate track identity in frozen training input")
    audio_paths = [
        _validate_boundary(
            annotation.resolve_audio(manifest_path),
            allowed_root=training_root,
            label="Training audio",
        )
        for annotation in values
    ]
    if len(audio_paths) != len(set(audio_paths)):
        raise ValueError("Duplicate audio identity in frozen training input")


def load_frozen_inputs(
    training_root: Path,
    preregistration: Path,
) -> FrozenInputs:
    root = _validate_boundary(
        training_root,
        allowed_root=PROJECT_ROOT,
        label="Training root",
    )
    if not root.is_dir():
        raise FileNotFoundError("Training root does not exist")
    preregistration_path = _validate_boundary(
        preregistration,
        allowed_root=PROJECT_ROOT,
        label="Preregistration",
        reject_protected=False,
    )
    _verify_file(
        preregistration_path,
        PREREGISTRATION_SHA256,
        label="Preregistration",
    )
    _verify_file(
        PROJECT_ROOT / "docs/residual-pitch-completion-v1-result.md",
        PREDECESSOR_RESULT_SHA256,
        label="Predecessor result",
    )
    manifest_path = _validate_boundary(
        root / FORMAL_MANIFEST_RELATIVE,
        allowed_root=root,
        label="Formal-v3 manifest",
    )
    _verify_file(
        manifest_path,
        FORMAL_MANIFEST_SHA256,
        label="Formal-v3 manifest",
    )
    annotations = load_manifest(manifest_path, split="train")
    reject_quarantined_references(annotations)
    _verify_unique_annotations(
        annotations,
        manifest_path=manifest_path,
        training_root=root,
    )
    selection = select_tracks(annotations)
    partition_sha256 = calibration_partition_digest(
        set(selection.partition_keys)
    )
    if partition_sha256 != PARTITION_SHA256:
        raise ValueError(
            "Calibration partition hash mismatch: "
            f"expected {PARTITION_SHA256}, got {partition_sha256}"
        )
    calibration_annotations = tuple(
        annotation
        for annotation in annotations
        if annotation.track_id in selection.calibration_track_ids
    )
    if len(calibration_annotations) != 268:
        raise ValueError(
            "Frozen calibration partition must contain 268 tracks"
        )
    candidate_cache_directory = _validate_boundary(
        root / CANDIDATE_CACHE_RELATIVE,
        allowed_root=root,
        label="Candidate cache directory",
    )
    if not candidate_cache_directory.is_dir():
        raise FileNotFoundError("Candidate cache directory is missing")

    candidate_cache_identities: list[tuple[str, str]] = []
    seen_cache_paths: set[Path] = set()
    for annotation in annotations:
        audio_path = annotation.resolve_audio(manifest_path).resolve()
        cache_path = _validate_boundary(
            basic_pitch_cache_path(
                audio_path,
                candidate_cache_directory,
                onset_threshold=ONSET_THRESHOLD,
                frame_threshold=FRAME_THRESHOLD,
                minimum_note_length=MINIMUM_NOTE_LENGTH_MS,
            ),
            allowed_root=root,
            label="Candidate cache",
        )
        if cache_path in seen_cache_paths:
            raise ValueError("Duplicate candidate-cache identity")
        seen_cache_paths.add(cache_path)
        validate_candidate_cache(cache_path)
        candidate_cache_identities.append(
            (cache_path.name, sha256_file(cache_path))
        )
    candidate_cache_set_sha256 = _cache_set_sha256(
        candidate_cache_identities
    )
    if candidate_cache_set_sha256 != TRAIN_CACHE_SET_SHA256:
        raise ValueError(
            "Formal-v3 train candidate-cache set mismatch: "
            f"expected {TRAIN_CACHE_SET_SHA256}, "
            f"got {candidate_cache_set_sha256}"
        )

    model_path, _versions = _basic_pitch_installation()
    return FrozenInputs(
        training_root=root,
        manifest_path=manifest_path,
        annotations=tuple(annotations),
        calibration_annotations=calibration_annotations,
        candidate_cache_directory=candidate_cache_directory,
        raw_cache_directory=(root / RAW_CACHE_DIRECTORY_NAME).resolve(),
        basic_pitch_model_path=model_path,
        partition_counts=selection.partition_counts,
    )


def _group_content_sha256(onsets: np.ndarray, masks: np.ndarray) -> str:
    digest = hashlib.sha256()
    for name, array in (("onsets", onsets), ("masks", masks)):
        contiguous = np.ascontiguousarray(array)
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(
            json.dumps(list(contiguous.shape), separators=(",", ":")).encode(
                "ascii"
            )
        )
        digest.update(b"\0")
        digest.update(contiguous.tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


def raw_activation_cache_path(
    candidate_groups: CandidateGroups,
    cache_directory: Path,
) -> Path:
    identity = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "kind": CACHE_KIND,
        "basic_pitch_version": BASIC_PITCH_VERSION,
        "model_tree_sha256": BASIC_PITCH_MODEL_TREE_SHA256,
        "candidate_cache_name": candidate_groups.cache_path.name,
        "candidate_cache_sha256": candidate_groups.cache_sha256,
        "candidate_group_sha256": _group_content_sha256(
            candidate_groups.onsets,
            candidate_groups.masks,
        ),
    }
    canonical = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    )
    return cache_directory / (
        hashlib.sha256(canonical.encode("utf-8")).hexdigest() + ".npz"
    )


def _window_indexes(
    times: np.ndarray,
    *,
    onset: float,
    bounds: tuple[float, float],
) -> np.ndarray:
    indexes = np.flatnonzero(
        (times >= onset + bounds[0]) & (times <= onset + bounds[1])
    )
    if indexes.size:
        return indexes
    return np.asarray([int(np.argmin(np.abs(times - onset)))], dtype=np.int64)


def sample_local_activations(
    model_output: dict[str, np.ndarray],
    group_onsets: np.ndarray,
    *,
    model_times: np.ndarray | None = None,
) -> np.ndarray:
    if set(model_output) != {"note", "onset", "contour"}:
        raise ValueError("Basic Pitch output keys must be note/onset/contour")
    note = np.asarray(model_output["note"])
    onset = np.asarray(model_output["onset"])
    contour = np.asarray(model_output["contour"])
    if (
        note.ndim != 2
        or onset.shape != note.shape
        or note.shape[1] != BASIC_PITCH_NOTE_BINS
        or contour.shape
        != (note.shape[0], BASIC_PITCH_CONTOUR_BINS)
        or note.shape[0] == 0
    ):
        raise ValueError("Basic Pitch raw output shapes are invalid")
    for name, array in (
        ("note", note),
        ("onset", onset),
        ("contour", contour),
    ):
        if (
            not np.issubdtype(array.dtype, np.floating)
            or not np.isfinite(array).all()
            or bool((array < 0).any())
            or bool((array > 1).any())
        ):
            raise ValueError(
                f"Basic Pitch {name} activations must be finite in 0..1"
            )
    if model_times is None:
        from basic_pitch.note_creation import model_frames_to_time

        times = np.asarray(
            model_frames_to_time(note.shape[0]),
            dtype=np.float64,
        )
    else:
        times = np.asarray(model_times, dtype=np.float64)
    if (
        times.shape != (note.shape[0],)
        or not np.isfinite(times).all()
        or bool((np.diff(times) <= 0).any())
    ):
        raise ValueError("Basic Pitch frame times are invalid")
    onsets = np.asarray(group_onsets, dtype=np.float64)
    if (
        onsets.ndim != 1
        or not np.isfinite(onsets).all()
        or bool((onsets < 0).any())
        or bool((np.diff(onsets) < 0).any())
    ):
        raise ValueError("Candidate group onsets are invalid")

    activations = np.empty(
        (len(onsets), PITCH_COUNT, len(ACTIVATION_NAMES)),
        dtype=np.float32,
    )
    start = PITCH_MIN - BASIC_PITCH_MIDI_OFFSET
    stop = PITCH_MAX - BASIC_PITCH_MIDI_OFFSET + 1
    contour_view = contour.reshape(
        contour.shape[0],
        BASIC_PITCH_NOTE_BINS,
        3,
    )
    for group_index, group_onset in enumerate(onsets):
        onset_indexes = _window_indexes(
            times,
            onset=float(group_onset),
            bounds=ONSET_WINDOW_SECONDS,
        )
        sustain_indexes = _window_indexes(
            times,
            onset=float(group_onset),
            bounds=SUSTAIN_WINDOW_SECONDS,
        )
        activations[group_index, :, 0] = np.max(
            onset[onset_indexes, start:stop],
            axis=0,
        )
        activations[group_index, :, 1] = np.max(
            note[sustain_indexes, start:stop],
            axis=0,
        )
        activations[group_index, :, 2] = np.max(
            contour_view[sustain_indexes, start:stop, :],
            axis=(0, 2),
        )
    return activations


def _cache_metadata(candidate_groups: CandidateGroups) -> dict[str, object]:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "kind": CACHE_KIND,
        "basic_pitch_version": BASIC_PITCH_VERSION,
        "model_tree_sha256": BASIC_PITCH_MODEL_TREE_SHA256,
        "candidate_cache_sha256": candidate_groups.cache_sha256,
        "candidate_group_sha256": _group_content_sha256(
            candidate_groups.onsets,
            candidate_groups.masks,
        ),
        "group_count": len(candidate_groups.onsets),
        "pitch_min": PITCH_MIN,
        "pitch_max": PITCH_MAX,
        "activation_names": list(ACTIVATION_NAMES),
        "onset_window_seconds": list(ONSET_WINDOW_SECONDS),
        "sustain_window_seconds": list(SUSTAIN_WINDOW_SECONDS),
    }


def write_raw_activation_cache(
    path: Path,
    candidate_groups: CandidateGroups,
    activations: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_shape = (
        len(candidate_groups.onsets),
        PITCH_COUNT,
        len(ACTIVATION_NAMES),
    )
    values = np.asarray(activations, dtype=np.float32)
    if (
        values.shape != expected_shape
        or not np.isfinite(values).all()
        or bool((values < 0).any())
        or bool((values > 1).any())
    ):
        raise ValueError("Raw activation cache values are invalid")
    metadata = json.dumps(
        _cache_metadata(candidate_groups),
        sort_keys=True,
        separators=(",", ":"),
    )
    temporary_path = path.with_suffix(".tmp")
    try:
        with temporary_path.open("wb") as stream:
            np.savez_compressed(
                stream,
                metadata=np.asarray(metadata),
                group_onsets=candidate_groups.onsets,
                candidate_masks=candidate_groups.masks,
                activations=values,
            )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _semantic_cache_sha256(
    metadata: dict[str, object],
    group_onsets: np.ndarray,
    candidate_masks: np.ndarray,
    activations: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(b"\n")
    for name, array in (
        ("group_onsets", group_onsets),
        ("candidate_masks", candidate_masks),
        ("activations", activations),
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(
            json.dumps(list(contiguous.shape), separators=(",", ":")).encode(
                "ascii"
            )
        )
        digest.update(b"\0")
        digest.update(contiguous.tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


def load_raw_activation_cache(
    path: Path,
    candidate_groups: CandidateGroups,
) -> tuple[np.ndarray, str]:
    if not path.is_file():
        raise FileNotFoundError("Required raw activation cache is missing")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {
                "metadata",
                "group_onsets",
                "candidate_masks",
                "activations",
            }:
                raise ValueError("Raw activation cache keys are invalid")
            metadata_array = archive["metadata"]
            group_onsets = archive["group_onsets"]
            candidate_masks = archive["candidate_masks"]
            activations = archive["activations"]
    except (OSError, ValueError) as error:
        raise ValueError("Raw activation cache is malformed") from error
    if metadata_array.shape != () or metadata_array.dtype.kind not in "SU":
        raise ValueError("Raw activation cache metadata is invalid")
    try:
        metadata = json.loads(str(metadata_array.item()))
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Raw activation cache metadata is malformed") from error
    if metadata != _cache_metadata(candidate_groups):
        raise ValueError("Raw activation cache metadata does not match input")
    if group_onsets.dtype != np.float64 or not np.array_equal(
        group_onsets,
        candidate_groups.onsets,
    ):
        raise ValueError("Raw activation cache group onsets do not match")
    if candidate_masks.dtype != np.uint8 or not np.array_equal(
        candidate_masks,
        candidate_groups.masks,
    ):
        raise ValueError("Raw activation cache candidate masks do not match")
    expected_shape = (
        len(candidate_groups.onsets),
        PITCH_COUNT,
        len(ACTIVATION_NAMES),
    )
    if (
        activations.dtype != np.float32
        or activations.shape != expected_shape
        or not np.isfinite(activations).all()
        or bool((activations < 0).any())
        or bool((activations > 1).any())
    ):
        raise ValueError("Raw activation cache tensor is invalid")
    return (
        activations,
        _semantic_cache_sha256(
            metadata,
            group_onsets,
            candidate_masks,
            activations,
        ),
    )


def _configure_project_local_runtime(training_root: Path) -> Path:
    runtime_root = (training_root / RUNTIME_DIRECTORY_NAME).resolve()
    home = runtime_root / "home"
    temporary = runtime_root / "tmp"
    cache = runtime_root / "cache"
    for directory in (home, temporary, cache):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(home)
    os.environ["TMPDIR"] = str(temporary)
    os.environ["XDG_CACHE_HOME"] = str(cache)
    tempfile.tempdir = str(temporary)
    return runtime_root


def prepare_raw_activation_caches(
    inputs: FrozenInputs,
    *,
    inference: InferenceFunction | None = None,
) -> dict[str, object]:
    cache_directory = inputs.raw_cache_directory
    cache_directory.mkdir(parents=True, exist_ok=True)
    generated = 0
    existing = 0
    groups_total = 0
    cache_hashes: list[str] = []
    if inference is None:
        _configure_project_local_runtime(inputs.training_root)
        from basic_pitch.inference import Model, run_inference

        model = Model(inputs.basic_pitch_model_path)

        def run_model(audio_path: Path) -> dict[str, np.ndarray]:
            with contextlib.redirect_stdout(io.StringIO()):
                return run_inference(audio_path, model)

        inference = run_model

    for index, annotation in enumerate(
        inputs.calibration_annotations,
        start=1,
    ):
        candidate_groups = _candidate_groups(
            annotation,
            manifest_path=inputs.manifest_path,
            candidate_cache_directory=inputs.candidate_cache_directory,
            training_root=inputs.training_root,
        )
        cache_path = raw_activation_cache_path(
            candidate_groups,
            cache_directory,
        )
        if cache_path.is_file():
            status = "existing"
            existing += 1
        else:
            audio_path = annotation.resolve_audio(
                inputs.manifest_path
            ).resolve()
            if len(candidate_groups.onsets):
                model_output = inference(audio_path)
                activations = sample_local_activations(
                    model_output,
                    candidate_groups.onsets,
                )
            else:
                activations = np.empty(
                    (0, PITCH_COUNT, len(ACTIVATION_NAMES)),
                    dtype=np.float32,
                )
            write_raw_activation_cache(
                cache_path,
                candidate_groups,
                activations,
            )
            status = "generated"
            generated += 1
        _activations, semantic_sha256 = load_raw_activation_cache(
            cache_path,
            candidate_groups,
        )
        cache_hashes.append(semantic_sha256)
        groups_total += len(candidate_groups.onsets)
        print(
            json.dumps(
                {
                    "stage": "raw_activation_cache",
                    "processed": index,
                    "total": len(inputs.calibration_annotations),
                    "status": status,
                    "groups": len(candidate_groups.onsets),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return {
        "status": "cache_ready",
        "tracks": len(inputs.calibration_annotations),
        "groups": groups_total,
        "generated": generated,
        "existing": existing,
        "semantic_cache_set_sha256": _digest_values(cache_hashes),
    }


def _reference_targets(
    annotation: TrackAnnotation,
    candidate_groups: CandidateGroups,
) -> tuple[np.ndarray, TargetCounts]:
    eligible_reference_indexes = [
        index
        for index, event in enumerate(annotation.events)
        if not _is_excluded(event.onset, annotation.excluded_ranges)
    ]
    reference_groups = group_event_indexes(
        [
            annotation.events[index].onset
            for index in eligible_reference_indexes
        ],
        [
            annotation.events[index].string
            for index in eligible_reference_indexes
        ],
        tolerance=GROUP_TOLERANCE_SECONDS,
    )
    labels = np.zeros(
        (len(candidate_groups.onsets), PITCH_COUNT),
        dtype=np.bool_,
    )
    matched_candidate_indexes: set[int] = set()
    matched_reference_groups = 0
    missing_reference_groups = 0
    out_of_range = 0
    for local_indexes in reference_groups:
        reference_indexes = [
            eligible_reference_indexes[index] for index in local_indexes
        ]
        reference_onset = annotation.events[reference_indexes[0]].onset
        if not len(candidate_groups.onsets):
            missing_reference_groups += 1
            continue
        distances = np.abs(candidate_groups.onsets - reference_onset)
        closest = int(np.argmin(distances))
        if float(distances[closest]) > MATCH_TOLERANCE_SECONDS:
            missing_reference_groups += 1
            continue
        matched_reference_groups += 1
        matched_candidate_indexes.add(closest)
        for reference_index in reference_indexes:
            event = annotation.events[reference_index]
            pitch = annotation.tuning[event.string - 1] + event.fret
            if not PITCH_MIN <= pitch <= PITCH_MAX:
                out_of_range += 1
                continue
            pitch_index = pitch - PITCH_MIN
            if candidate_groups.masks[closest, pitch_index] == 0:
                labels[closest, pitch_index] = True
    return (
        labels,
        TargetCounts(
            excluded_reference_events=(
                len(annotation.events) - len(eligible_reference_indexes)
            ),
            out_of_range_reference_events=out_of_range,
            matched_reference_groups=matched_reference_groups,
            missing_onset_reference_groups=missing_reference_groups,
            matched_candidate_groups=len(matched_candidate_indexes),
        ),
    )


def _score_arrays(activations: np.ndarray) -> dict[str, np.ndarray]:
    onset = activations[:, :, 0].astype(np.float64)
    note = activations[:, :, 1].astype(np.float64)
    contour = activations[:, :, 2].astype(np.float64)
    return {
        "onset": onset,
        "onset_note_min": np.minimum(onset, note),
        "onset_note_geomean": np.sqrt(onset * note),
        "all_min": np.minimum(np.minimum(onset, note), contour),
        "all_geomean": np.cbrt(onset * note * contour),
    }


def _metrics(
    prediction: np.ndarray,
    labels: np.ndarray,
    eligible: np.ndarray,
) -> dict[str, int | float | None]:
    if (
        prediction.shape != labels.shape
        or eligible.shape != labels.shape
        or bool((prediction & ~eligible).any())
        or bool((labels & ~eligible).any())
    ):
        raise ValueError("Prediction, label, and eligibility masks misalign")
    true_positive = int((prediction & labels).sum())
    false_positive = int((prediction & ~labels & eligible).sum())
    false_negative = int((~prediction & labels).sum())
    true_negative = int((~prediction & ~labels & eligible).sum())
    predicted = true_positive + false_positive
    positives = true_positive + false_negative
    precision = true_positive / predicted if predicted else None
    recall = true_positive / positives if positives else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0
        else None
    )
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "predicted": predicted,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_score_grid(
    activations: np.ndarray,
    labels: np.ndarray,
    candidate_masks: np.ndarray,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    eligible = ~np.asarray(candidate_masks, dtype=np.bool_)
    labels = np.asarray(labels, dtype=np.bool_)
    if (
        activations.shape
        != (labels.shape[0], PITCH_COUNT, len(ACTIVATION_NAMES))
        or labels.shape != eligible.shape
    ):
        raise ValueError("Raw activation audit arrays do not align")
    if bool((labels & ~eligible).any()):
        raise ValueError("A positive target overlaps a base candidate")

    records: list[dict[str, object]] = []
    for score_index, score_name in enumerate(SCORE_NAMES):
        scores = _score_arrays(activations)[score_name]
        ranked_scores = np.where(eligible, scores, -np.inf)
        order = np.argsort(-ranked_scores, axis=1, kind="stable")
        ranks = np.empty_like(order)
        rows = np.arange(order.shape[0])[:, None]
        ranks[rows, order] = np.arange(PITCH_COUNT)[None, :]
        for threshold in THRESHOLDS:
            threshold_prediction = eligible & (scores >= threshold)
            for cap in PITCH_CAPS:
                prediction = threshold_prediction.copy()
                if cap is not None:
                    prediction &= ranks < cap
                metrics = _metrics(
                    prediction,
                    labels,
                    eligible,
                )
                precision = metrics["precision"]
                recall = metrics["recall"]
                passed = (
                    isinstance(precision, float)
                    and isinstance(recall, float)
                    and precision >= MINIMUM_PRECISION
                    and recall >= MINIMUM_RECALL
                )
                records.append(
                    {
                        "score": score_name,
                        "score_order": score_index,
                        "threshold": threshold,
                        "pitch_cap": cap,
                        **metrics,
                        "passed": passed,
                    }
                )
    passing = [record for record in records if bool(record["passed"])]
    if not passing:
        return records, None

    def selection_key(record: dict[str, object]) -> tuple[float, ...]:
        cap = record["pitch_cap"]
        cap_preference = -float(cap) if isinstance(cap, int) else -math.inf
        return (
            float(record["f1"]),
            float(record["precision"]),
            float(record["recall"]),
            float(record["threshold"]),
            cap_preference,
            -float(record["score_order"]),
        )

    return records, max(passing, key=selection_key)


def _digest_values(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def audit_raw_activation_separability(
    inputs: FrozenInputs,
) -> dict[str, object]:
    activations_by_track: list[np.ndarray] = []
    labels_by_track: list[np.ndarray] = []
    masks_by_track: list[np.ndarray] = []
    semantic_cache_hashes: list[str] = []
    candidate_groups_total = 0
    candidate_events_total = 0
    excluded_candidate_events = 0
    excluded_reference_events = 0
    out_of_range_reference_events = 0
    matched_reference_groups = 0
    missing_onset_reference_groups = 0
    matched_candidate_groups = 0

    seen_raw_cache_paths: set[Path] = set()
    for annotation in inputs.calibration_annotations:
        candidate_groups = _candidate_groups(
            annotation,
            manifest_path=inputs.manifest_path,
            candidate_cache_directory=inputs.candidate_cache_directory,
            training_root=inputs.training_root,
        )
        cache_path = raw_activation_cache_path(
            candidate_groups,
            inputs.raw_cache_directory,
        )
        if cache_path in seen_raw_cache_paths:
            raise ValueError("Duplicate raw activation cache identity")
        seen_raw_cache_paths.add(cache_path)
        activations, semantic_sha256 = load_raw_activation_cache(
            cache_path,
            candidate_groups,
        )
        labels, target_counts = _reference_targets(
            annotation,
            candidate_groups,
        )
        activations_by_track.append(activations)
        labels_by_track.append(labels)
        masks_by_track.append(candidate_groups.masks)
        semantic_cache_hashes.append(semantic_sha256)
        candidate_groups_total += len(candidate_groups.onsets)
        candidate_events_total += candidate_groups.events
        excluded_candidate_events += candidate_groups.excluded_events
        excluded_reference_events += (
            target_counts.excluded_reference_events
        )
        out_of_range_reference_events += (
            target_counts.out_of_range_reference_events
        )
        matched_reference_groups += target_counts.matched_reference_groups
        missing_onset_reference_groups += (
            target_counts.missing_onset_reference_groups
        )
        matched_candidate_groups += target_counts.matched_candidate_groups

    activations = np.concatenate(activations_by_track, axis=0)
    labels = np.concatenate(labels_by_track, axis=0)
    candidate_masks = np.concatenate(masks_by_track, axis=0)
    records, selected = evaluate_score_grid(
        activations,
        labels,
        candidate_masks,
    )
    eligible = ~candidate_masks.astype(np.bool_)
    positives = int(labels.sum())
    negatives = int((eligible & ~labels).sum())
    model_path, runtime_versions = _basic_pitch_installation()
    del model_path
    status = (
        "eligible_for_pitch_local_architecture_preregistration"
        if selected is not None
        else "rejected_raw_activation_gate"
    )
    return {
        "version": AUDIT_VERSION,
        "status": status,
        "aggregate_only": True,
        "inputs": {
            "preregistration_sha256": PREREGISTRATION_SHA256,
            "formal_manifest_sha256": FORMAL_MANIFEST_SHA256,
            "formal_train_candidate_cache_set_sha256": (
                TRAIN_CACHE_SET_SHA256
            ),
            "predecessor_result_sha256": PREDECESSOR_RESULT_SHA256,
            "partition_sha256": PARTITION_SHA256,
            "basic_pitch_model_tree_sha256": (
                BASIC_PITCH_MODEL_TREE_SHA256
            ),
            "runtime_versions": runtime_versions,
        },
        "contract": {
            "pitch_min": PITCH_MIN,
            "pitch_max": PITCH_MAX,
            "candidate_frontend": {
                "onset_threshold": ONSET_THRESHOLD,
                "frame_threshold": FRAME_THRESHOLD,
                "minimum_note_length_ms": MINIMUM_NOTE_LENGTH_MS,
            },
            "group_tolerance_seconds": GROUP_TOLERANCE_SECONDS,
            "match_tolerance_seconds": MATCH_TOLERANCE_SECONDS,
            "onset_window_seconds": list(ONSET_WINDOW_SECONDS),
            "sustain_window_seconds": list(SUSTAIN_WINDOW_SECONDS),
            "activation_names": list(ACTIVATION_NAMES),
            "score_names": list(SCORE_NAMES),
            "thresholds": list(THRESHOLDS),
            "pitch_caps": list(PITCH_CAPS),
            "minimum_precision": MINIMUM_PRECISION,
            "minimum_recall": MINIMUM_RECALL,
            "pitch": "annotation tuning plus absolute physical fret",
            "excluded_range_rule": "start <= onset < end",
        },
        "counts": {
            "tracks": len(inputs.calibration_annotations),
            "candidate_groups": candidate_groups_total,
            "candidate_events": candidate_events_total,
            "base_pitch_items": int(candidate_masks.sum()),
            "eligible_absent_pitch_items": int(eligible.sum()),
            "positive_items": positives,
            "negative_items": negatives,
            "excluded_candidate_events": excluded_candidate_events,
            "excluded_reference_events": excluded_reference_events,
            "out_of_range_reference_events": (
                out_of_range_reference_events
            ),
            "matched_reference_groups": matched_reference_groups,
            "missing_onset_reference_groups": (
                missing_onset_reference_groups
            ),
            "matched_candidate_groups": matched_candidate_groups,
        },
        "raw_cache": {
            "schema_version": CACHE_SCHEMA_VERSION,
            "files": len(semantic_cache_hashes),
            "semantic_set_sha256": _digest_values(
                semantic_cache_hashes
            ),
        },
        "grid": records,
        "selected": selected,
    }


def write_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    try:
        temporary_path.write_text(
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
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare or audit frozen Basic Pitch raw local activation "
            "evidence on the formal-v3 training-only calibration partition."
        )
    )
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-cache", action="store_true")
    mode.add_argument("--audit", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    inputs = load_frozen_inputs(
        arguments.training_root,
        arguments.preregistration,
    )
    if arguments.prepare_cache:
        result = prepare_raw_activation_caches(inputs)
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    report = audit_raw_activation_separability(inputs)
    report_path = _validate_boundary(
        inputs.training_root / REPORT_RELATIVE,
        allowed_root=inputs.training_root,
        label="Raw activation audit report",
    )
    write_report(report_path, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "report_sha256": sha256_file(report_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
