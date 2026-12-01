from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MethodType

import numpy as np

from .audit_basic_pitch_raw_activation import (
    CANDIDATE_CACHE_RELATIVE,
    FORMAL_MANIFEST_RELATIVE,
    FORMAL_MANIFEST_SHA256,
    FRAME_THRESHOLD,
    GROUP_TOLERANCE_SECONDS,
    MATCH_TOLERANCE_SECONDS,
    MINIMUM_NOTE_LENGTH_MS,
    ONSET_THRESHOLD,
    PARTITION_SHA256,
    PROJECT_ROOT,
    CandidateGroups,
    _cache_set_sha256,
    _candidate_groups,
    _reference_targets,
    _validate_boundary,
)
from .candidate_margin import calibration_partition_digest
from .data_sources import sha256_file
from .model import PITCH_MAX, PITCH_MIN
from .onset_position import basic_pitch_cache_path
from .prepare_candidate_cache import validate_candidate_cache
from .schema import TrackAnnotation, load_manifest, reject_quarantined_references
from .train_pitch_completion import select_tracks


AUDIT_VERSION = "slakh-mt3-candidate-completion-v1"
PREREGISTRATION_SHA256 = (
    "d2d10876e215375c73d6500e802a4d7d8c5947dc44f885cee5b9968b277dccf2"
)
CHECKPOINT_SHA256 = (
    "a9fc728af2b7e72aa0517c1fe2f4dddb3f01211e7a2da467277593733d6f080b"
)
CHECKPOINT_SIZE = 183_637_952
CALIBRATION_CACHE_SET_SHA256 = (
    "639ca5604afca48239ab0d6ad6c734603ccd500c517e8ff4bf8a68bd7912aa20"
)
CALIBRATION_CACHE_MAPPING_SHA256 = (
    "129895f71d9fedfeb4c34f646f2b182993d7d3058dcb339cb132f5a3cce7a53d"
)
PILOT_TRACKS = 12
MINIMUM_PRECISION = 0.75
MINIMUM_RECALL = 0.10
MAXIMUM_PROJECTED_GPU_HOURS = 8.0
MINIMUM_DEVICE_HEADROOM = 0.20
SAMPLE_RATE = 16_000
INFERENCE_SEGMENT_BATCH_SIZE = 16
MAX_DECODE_LENGTH = 1024
INFERENCE_PRECISION = "float16_autocast"
CUDA_REQUIRED_MESSAGE = (
    "CUDA is required; CPU and MPS fallback are forbidden"
)
AUDIT_PROGRESS_VERSION = 1
RECOVERABLE_CUDA_EXIT_CODE = 75
AUDIT_CHUNK_COMPLETE_EXIT_CODE = 76

PILOT_REPORT_RELATIVE = Path(
    "reports/slakh-mt3-candidate-completion-v1-pilot.json"
)
AUDIT_REPORT_RELATIVE = Path(
    "reports/slakh-mt3-candidate-completion-v1.json"
)
AUDIT_PROGRESS_RELATIVE = Path(
    "reports/slakh-mt3-candidate-completion-v1-progress.json"
)
RUNTIME_DIRECTORY_NAME = ".tmp-slakh-mt3-candidate-completion-v1"
CACHE_INDEX_RELATIVE = Path(
    "governed-v1/slakh-mt3-calibration-cache-index-v1.json"
)

EXPECTED_RUNTIME_VERSIONS = {
    "mt3-infer": "0.2.0",
    "torch": "2.7.1",
    "torchaudio": "2.7.1",
    "torchvision": "0.22.1",
    "transformers": "5.13.1",
}

PROGRAM_FAMILIES = (
    "piano",
    "chromatic_percussion",
    "organ",
    "guitar",
    "bass",
    "strings",
    "ensemble",
    "brass",
    "reed",
    "pipe",
    "synth_lead",
    "synth_pad",
    "synth_effects",
    "ethnic",
    "percussive",
    "sound_effects",
)


@dataclass(frozen=True)
class CalibrationRecord:
    annotation: TrackAnnotation
    audio_path: Path
    audio_sha256: str


@dataclass(frozen=True)
class FrozenInputs:
    training_root: Path
    manifest_path: Path
    candidate_cache_directory: Path
    checkpoint_path: Path
    calibration_records: tuple[CalibrationRecord, ...]
    candidate_cache_paths: dict[str, Path]
    partition_counts: dict[str, object]
    calibration_audio_set_sha256: str


@dataclass(frozen=True)
class DecodedNote:
    onset: float
    offset: float
    pitch: int
    velocity: int
    program: int
    is_drum: bool


@dataclass(frozen=True)
class DecodeResult:
    notes: tuple[DecodedNote, ...]
    invalid_events: int
    dropped_events: int


@dataclass
class AuditProgress:
    next_record_index: int = 0
    counts: Counter[str] = field(default_factory=Counter)
    predicted_by_pitch: Counter[int] = field(default_factory=Counter)
    program_families: Counter[str] = field(default_factory=Counter)
    inference_seconds: float = 0.0
    model_load_seconds: float = 0.0
    model_load_count: int = 0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0


class RecoverableCudaError(RuntimeError):
    pass


class AuditChunkComplete(RuntimeError):
    def __init__(self, next_record_index: int) -> None:
        super().__init__("Audit chunk completed")
        self.next_record_index = next_record_index


class InputVerificationCache:
    def __init__(
        self,
        path: Path,
        *,
        root: Path,
        session_token: str,
    ) -> None:
        self.path = path
        self.root = root.resolve()
        self.session_token = session_token
        self.entries: dict[str, dict[str, object]] = {}
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        entries = payload.get("entries") if isinstance(payload, dict) else None
        if (
            isinstance(payload, dict)
            and payload.get("version") == 1
            and payload.get("session_token") == session_token
            and isinstance(entries, dict)
        ):
            self.entries = {
                key: value
                for key, value in entries.items()
                if isinstance(key, str) and isinstance(value, dict)
            }

    def sha256(
        self,
        path: Path,
        *,
        validator: Callable[[Path], object] | None = None,
    ) -> str:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(self.root).as_posix()
        except ValueError as error:
            raise ValueError(
                "Verification-cache input resolves outside the project root"
            ) from error
        stat = resolved.stat()
        entry = self.entries.get(relative)
        if (
            entry is not None
            and entry.get("size") == stat.st_size
            and entry.get("mtime_ns") == stat.st_mtime_ns
            and entry.get("ctime_ns") == stat.st_ctime_ns
            and isinstance(entry.get("sha256"), str)
        ):
            return str(entry["sha256"])
        if validator is not None:
            validator(resolved)
        digest = sha256_file(resolved)
        self.entries[relative] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
            "sha256": digest,
        }
        return digest

    def write(self) -> None:
        write_report(
            self.path,
            {
                "version": 1,
                "session_token": self.session_token,
                "entries": dict(sorted(self.entries.items())),
            },
        )


def _digest_values(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    if (sys.version_info.major, sys.version_info.minor) != (3, 12):
        raise RuntimeError("Python 3.12 is required for the frozen MT3 runtime")
    versions = {
        name: importlib.metadata.version(name)
        for name in EXPECTED_RUNTIME_VERSIONS
    }
    local_build_packages = {"torch", "torchaudio", "torchvision"}
    mismatches = {
        name: {"expected": expected, "actual": versions[name]}
        for name, expected in EXPECTED_RUNTIME_VERSIONS.items()
        if (
            versions[name] != expected
            and not (
                name in local_build_packages
                and versions[name].split("+", 1)[0] == expected
            )
        )
    }
    if mismatches:
        raise RuntimeError(
            "Frozen MT3 runtime version mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return {"python": f"{sys.version_info.major}.{sys.version_info.minor}", **versions}


def _configure_project_local_runtime(training_root: Path) -> Path:
    runtime_directory = _validate_boundary(
        training_root / RUNTIME_DIRECTORY_NAME,
        allowed_root=training_root,
        label="MT3 runtime directory",
    )
    runtime_directory.mkdir(parents=True, exist_ok=True)
    cache_directory = runtime_directory / "cache"
    cache_directory.mkdir(parents=True, exist_ok=True)
    for name, value in {
        "HOME": runtime_directory,
        "XDG_CACHE_HOME": cache_directory,
        "HF_HOME": cache_directory / "huggingface",
        "TORCH_HOME": cache_directory / "torch",
        "NUMBA_CACHE_DIR": cache_directory / "numba",
        "MPLCONFIGDIR": cache_directory / "matplotlib",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }.items():
        os.environ[name] = str(value)
    return runtime_directory


def _verified_sha256(
    path: Path,
    *,
    cache: InputVerificationCache | None,
    validator: Callable[[Path], object] | None = None,
) -> str:
    if cache is not None:
        return cache.sha256(path, validator=validator)
    if validator is not None:
        validator(path)
    return sha256_file(path)


def _verify_expected_file(
    path: Path,
    expected_sha256: str,
    *,
    label: str,
    cache: InputVerificationCache | None,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}")
    actual_sha256 = _verified_sha256(path, cache=cache)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{label} hash mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )


def _verify_unique_training_inputs(
    annotations: list[TrackAnnotation],
    *,
    manifest_path: Path,
    training_root: Path,
) -> None:
    track_counts = Counter(annotation.track_id for annotation in annotations)
    if any(count > 1 for count in track_counts.values()):
        raise ValueError("Duplicate track identity in frozen training input")
    audio_paths = [
        _validate_boundary(
            annotation.resolve_audio(manifest_path),
            allowed_root=training_root,
            label="Training audio",
        )
        for annotation in annotations
    ]
    if len(audio_paths) != len(set(audio_paths)):
        raise ValueError("Duplicate audio path in frozen training input")


def _cache_mapping_sha256(
    values: Iterable[tuple[str, str, str]],
) -> str:
    digest = hashlib.sha256()
    for audio_sha256, cache_name, cache_sha256 in sorted(values):
        digest.update(audio_sha256.encode("ascii"))
        digest.update(b"\0")
        digest.update(cache_name.encode("ascii"))
        digest.update(b"\0")
        digest.update(cache_sha256.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _candidate_cache_mapping(
    records: list[CalibrationRecord],
    *,
    training_root: Path,
    candidate_cache_directory: Path,
    verification_cache: InputVerificationCache | None = None,
) -> dict[str, Path]:
    index_path = _validate_boundary(
        training_root / CACHE_INDEX_RELATIVE,
        allowed_root=training_root,
        label="Calibration candidate-cache index",
    )
    indexed_entries: dict[str, dict[str, str]] = {}
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                "Calibration candidate-cache index is invalid"
            ) from error
        entries = payload.get("entries")
        if int(payload.get("version", 0)) != 1 or not isinstance(
            entries,
            list,
        ):
            raise ValueError(
                "Calibration candidate-cache index schema is invalid"
            )
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(
                    "Calibration candidate-cache index entry is invalid"
                )
            audio_sha256 = str(entry.get("audio_sha256", ""))
            if audio_sha256 in indexed_entries:
                raise ValueError(
                    "Duplicate audio identity in candidate-cache index"
                )
            indexed_entries[audio_sha256] = {
                "cache_name": str(entry.get("cache_name", "")),
                "cache_sha256": str(entry.get("cache_sha256", "")),
            }
        if len(indexed_entries) != len(records):
            raise ValueError(
                "Calibration candidate-cache index record count mismatch"
            )

    identities: list[tuple[str, str]] = []
    mapping_identities: list[tuple[str, str, str]] = []
    cache_paths: dict[str, Path] = {}
    seen_paths: set[Path] = set()
    for record in records:
        indexed = indexed_entries.get(record.audio_sha256)
        if indexed_entries and indexed is None:
            raise ValueError(
                "Calibration audio is absent from candidate-cache index"
            )
        if indexed is None:
            cache_candidate = basic_pitch_cache_path(
                record.audio_path,
                candidate_cache_directory,
                onset_threshold=ONSET_THRESHOLD,
                frame_threshold=FRAME_THRESHOLD,
                minimum_note_length=MINIMUM_NOTE_LENGTH_MS,
            )
            expected_cache_sha256 = None
        else:
            cache_name = indexed["cache_name"]
            if (
                not cache_name
                or Path(cache_name).name != cache_name
                or not cache_name.endswith(".json")
            ):
                raise ValueError(
                    "Calibration candidate-cache index name is invalid"
                )
            cache_candidate = candidate_cache_directory / cache_name
            expected_cache_sha256 = indexed["cache_sha256"]
        cache_path = _validate_boundary(
            cache_candidate,
            allowed_root=training_root,
            label="Candidate cache",
        )
        if cache_path in seen_paths:
            raise ValueError("Duplicate candidate-cache identity")
        seen_paths.add(cache_path)
        if not cache_path.is_file():
            raise FileNotFoundError("Required production candidate cache is missing")
        cache_sha256 = _verified_sha256(
            cache_path,
            cache=verification_cache,
            validator=validate_candidate_cache,
        )
        if (
            expected_cache_sha256 is not None
            and expected_cache_sha256 != cache_sha256
        ):
            raise ValueError(
                "Calibration candidate-cache index hash mismatch"
            )
        identities.append((cache_path.name, cache_sha256))
        mapping_identities.append(
            (record.audio_sha256, cache_path.name, cache_sha256)
        )
        cache_paths[record.audio_sha256] = cache_path
    actual_sha256 = _cache_set_sha256(identities)
    if actual_sha256 != CALIBRATION_CACHE_SET_SHA256:
        raise ValueError(
            "Formal-v3 calibration candidate-cache set mismatch: "
            f"expected {CALIBRATION_CACHE_SET_SHA256}, got {actual_sha256}"
        )
    mapping_sha256 = _cache_mapping_sha256(mapping_identities)
    if mapping_sha256 != CALIBRATION_CACHE_MAPPING_SHA256:
        raise ValueError(
            "Formal-v3 calibration candidate-cache mapping mismatch: "
            f"expected {CALIBRATION_CACHE_MAPPING_SHA256}, "
            f"got {mapping_sha256}"
        )
    return cache_paths


def load_frozen_inputs(
    training_root: Path,
    preregistration: Path,
    checkpoint: Path,
    *,
    verification_cache_path: Path | None = None,
    verification_session_token: str | None = None,
) -> FrozenInputs:
    root = _validate_boundary(
        training_root,
        allowed_root=PROJECT_ROOT,
        label="Training root",
    )
    if not root.is_dir():
        raise FileNotFoundError("Training root does not exist")
    verification_cache: InputVerificationCache | None = None
    if verification_cache_path is not None:
        if not verification_session_token:
            raise ValueError(
                "Input verification cache requires a session token"
            )
        resolved_cache_path = _validate_boundary(
            verification_cache_path,
            allowed_root=root,
            label="Input verification cache",
        )
        verification_cache = InputVerificationCache(
            resolved_cache_path,
            root=PROJECT_ROOT,
            session_token=verification_session_token,
        )
    preregistration_path = _validate_boundary(
        preregistration,
        allowed_root=PROJECT_ROOT,
        label="Preregistration",
        reject_protected=False,
    )
    _verify_expected_file(
        preregistration_path,
        PREREGISTRATION_SHA256,
        label="Preregistration",
        cache=verification_cache,
    )
    checkpoint_path = _validate_boundary(
        checkpoint,
        allowed_root=PROJECT_ROOT,
        label="Slakh-only MT3 checkpoint",
        reject_protected=False,
    )
    _verify_expected_file(
        checkpoint_path,
        CHECKPOINT_SHA256,
        label="Slakh-only MT3 checkpoint",
        cache=verification_cache,
    )
    if checkpoint_path.stat().st_size != CHECKPOINT_SIZE:
        raise ValueError("Slakh-only MT3 checkpoint size mismatch")

    manifest_path = _validate_boundary(
        root / FORMAL_MANIFEST_RELATIVE,
        allowed_root=root,
        label="Formal-v3 manifest",
    )
    _verify_expected_file(
        manifest_path,
        FORMAL_MANIFEST_SHA256,
        label="Formal-v3 manifest",
        cache=verification_cache,
    )
    annotations = load_manifest(manifest_path, split="train")
    reject_quarantined_references(annotations)
    _verify_unique_training_inputs(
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
    selected = [
        annotation
        for annotation in annotations
        if annotation.track_id in selection.calibration_track_ids
    ]
    if len(selected) != 268:
        raise ValueError("Frozen calibration partition must contain 268 tracks")

    calibration_records: list[CalibrationRecord] = []
    seen_audio_identities: set[str] = set()
    for annotation in selected:
        audio_path = _validate_boundary(
            annotation.resolve_audio(manifest_path),
            allowed_root=root,
            label="Calibration audio",
        )
        audio_sha256 = _verified_sha256(
            audio_path,
            cache=verification_cache,
        )
        declared_sha256 = annotation.provenance.get("audio_sha256")
        if declared_sha256 is not None and str(declared_sha256) != audio_sha256:
            raise ValueError("Calibration audio identity does not match provenance")
        if audio_sha256 in seen_audio_identities:
            raise ValueError("Duplicate audio identity in calibration partition")
        seen_audio_identities.add(audio_sha256)
        calibration_records.append(
            CalibrationRecord(
                annotation=annotation,
                audio_path=audio_path,
                audio_sha256=audio_sha256,
            )
        )
    calibration_records.sort(key=lambda record: record.audio_sha256)
    candidate_cache_directory = _validate_boundary(
        root / CANDIDATE_CACHE_RELATIVE,
        allowed_root=root,
        label="Candidate cache directory",
    )
    if not candidate_cache_directory.is_dir():
        raise FileNotFoundError("Candidate cache directory is missing")
    candidate_cache_paths = _candidate_cache_mapping(
        calibration_records,
        training_root=root,
        candidate_cache_directory=candidate_cache_directory,
        verification_cache=verification_cache,
    )
    if verification_cache is not None:
        verification_cache.write()
    return FrozenInputs(
        training_root=root,
        manifest_path=manifest_path,
        candidate_cache_directory=candidate_cache_directory,
        checkpoint_path=checkpoint_path,
        calibration_records=tuple(calibration_records),
        candidate_cache_paths=candidate_cache_paths,
        partition_counts=selection.partition_counts,
        calibration_audio_set_sha256=_digest_values(
            record.audio_sha256 for record in calibration_records
        ),
    )


def _validate_state_dict(
    value: object,
    *,
    tensor_type: type,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("Checkpoint must contain a non-empty state dict")
    if any(not isinstance(key, str) for key in value):
        raise ValueError("Checkpoint state keys must be strings")
    if any(not isinstance(item, tensor_type) for item in value.values()):
        raise ValueError("Checkpoint contains non-Tensor state entries")
    return value


def _prepare_cached_decoder(model: object) -> None:
    for index, block in enumerate(model.decoder.block):
        block.layer[0].SelfAttention.layer_idx = index
        block.layer[1].EncDecAttention.layer_idx = index


def _cached_greedy_generate(
    model: object,
    inputs: object,
    *,
    max_length: int = MAX_DECODE_LENGTH,
) -> object:
    import torch
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    batch_size = int(inputs.shape[0])
    encoder_hidden_states = model.encoder(
        inputs_embeds=model.proj(inputs),
        return_dict=True,
    )[0]
    generated = torch.full(
        (batch_size, 1),
        model.config.decoder_start_token_id,
        dtype=torch.long,
        device=inputs.device,
    )
    unfinished_sequences = torch.ones(
        batch_size,
        dtype=torch.long,
        device=inputs.device,
    )
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    for step in range(max_length):
        decoder_input_ids = generated if step == 0 else generated[:, -1:]
        hidden_states = model.decoder.embed_tokens(decoder_input_ids)
        hidden_states = hidden_states + model.decoder.pos_emb(
            seq=int(decoder_input_ids.shape[1]),
            offset=step,
        )
        hidden_states = model.decoder.dropout(hidden_states)
        position_bias = None
        encoder_decoder_position_bias = None
        for block in model.decoder.block:
            layer_outputs = block(
                hidden_states,
                position_bias=position_bias,
                encoder_hidden_states=encoder_hidden_states,
                encoder_decoder_position_bias=(
                    encoder_decoder_position_bias
                ),
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            hidden_states = layer_outputs[0]
            position_bias = layer_outputs[1]
            encoder_decoder_position_bias = layer_outputs[2]
        hidden_states = model.decoder.final_layer_norm(hidden_states)
        hidden_states = model.decoder.dropout(hidden_states)
        next_tokens = torch.argmax(
            model.lm_head(hidden_states)[:, -1, :],
            dim=-1,
            keepdim=True,
        )
        next_tokens = (
            next_tokens * unfinished_sequences.unsqueeze(-1)
            + model.config.pad_token_id
            * (1 - unfinished_sequences.unsqueeze(-1))
        )
        unfinished_sequences[
            next_tokens[:, 0] == model.config.eos_token_id
        ] = 0
        generated = torch.cat((generated, next_tokens), dim=-1)
        if int(unfinished_sequences.max().item()) == 0:
            break
    return generated


def _cached_mr_mt3_forward(
    adapter: object,
    features: dict[str, object],
) -> dict[str, object]:
    import torch

    inputs = features["inputs"].to(adapter.device_str, non_blocking=True)
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ),
    ):
        outputs = _cached_greedy_generate(adapter.model, inputs)
    after_eos = torch.cumsum(
        (outputs == adapter.model.config.eos_token_id).float(),
        dim=-1,
    )
    outputs = outputs - 3
    outputs = torch.where(after_eos.bool(), -1, outputs)
    return {
        "tokens": outputs[:, 1:].cpu().numpy(),
        "frame_times": features["frame_times"],
    }


def load_safe_adapter(checkpoint_path: Path) -> tuple[object, dict[str, object]]:
    import torch
    from mt3_infer.adapters.mr_mt3 import MRMT3Adapter, _import_t5_model
    from transformers import T5Config

    versions = _runtime_versions()
    state_dict_value = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = _validate_state_dict(
        state_dict_value,
        tensor_type=torch.Tensor,
    )
    adapter = MRMT3Adapter()
    model_class = _import_t5_model()
    model = model_class(T5Config.from_dict(adapter.model_config))
    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError("Strict checkpoint loading produced incompatible keys")
    state_key_count = len(state_dict)
    del state_dict_value
    del state_dict
    if not torch.cuda.is_available():
        raise RuntimeError(CUDA_REQUIRED_MESSAGE)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    model.to("cuda")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    _prepare_cached_decoder(model)
    adapter.model = model
    adapter.device_str = "cuda"
    adapter._initialize_vocab()
    adapter._model_loaded = True
    adapter.forward = MethodType(_cached_mr_mt3_forward, adapter)
    return (
        adapter,
        {
            "runtime_versions": versions,
            "checkpoint_state_keys": state_key_count,
            "missing_keys": 0,
            "unexpected_keys": 0,
            "weights_only": True,
            "tensor_state_only": True,
            "strict": True,
            "unrestricted_pickle": False,
            "decoder_kv_cache": True,
            "inference_precision": INFERENCE_PRECISION,
            "tf32": True,
            "deterministic_algorithms": False,
        },
    )


def _load_audio(path: Path) -> np.ndarray:
    import librosa

    audio, sample_rate = librosa.load(
        path,
        sr=SAMPLE_RATE,
        mono=True,
        dtype=np.float32,
    )
    if sample_rate != SAMPLE_RATE:
        raise ValueError("MT3 audio loader did not produce 16 kHz audio")
    if audio.ndim != 1 or not len(audio):
        raise ValueError("MT3 audio loader produced empty or non-mono audio")
    if not bool(np.isfinite(audio).all()):
        raise ValueError("MT3 audio loader produced non-finite samples")
    return audio


def _decode_features(
    adapter: object,
    features: dict[str, object],
) -> DecodeResult:
    from mt3_infer.adapters import vocab_utils

    predictions: list[dict[str, object]] = []
    segment_count = int(features["inputs"].shape[0])
    for start in range(0, segment_count, INFERENCE_SEGMENT_BATCH_SIZE):
        end = min(start + INFERENCE_SEGMENT_BATCH_SIZE, segment_count)
        outputs = adapter.forward(
            {
                "inputs": features["inputs"][start:end],
                "frame_times": features["frame_times"][start:end],
                "paddings": features["paddings"][start:end],
            }
        )
        tokens = outputs["tokens"]
        frame_times = outputs["frame_times"]
        for batch_tokens, batch_frame_times in zip(
            tokens,
            frame_times,
            strict=True,
        ):
            valid_tokens = batch_tokens[batch_tokens >= 0]
            if len(valid_tokens):
                predictions.append(
                    {
                        "est_tokens": valid_tokens,
                        "start_time": float(batch_frame_times[0]),
                    }
                )
    note_sequence, invalid_events, dropped_events = (
        vocab_utils.decode_and_combine_predictions(
            predictions,
            adapter.codec,
        )
    )
    notes = tuple(
        sorted(
            (
                DecodedNote(
                    onset=float(note.start_time),
                    offset=float(note.end_time),
                    pitch=int(note.pitch),
                    velocity=int(note.velocity),
                    program=int(note.program),
                    is_drum=bool(note.is_drum),
                )
                for note in note_sequence.notes
            ),
            key=lambda note: (
                note.onset,
                note.pitch,
                note.program,
                note.offset,
                note.is_drum,
            ),
        )
    )
    for note in notes:
        if (
            not math.isfinite(note.onset)
            or not math.isfinite(note.offset)
            or note.onset < 0
            or note.offset < note.onset
            or not 0 <= note.pitch <= 127
            or not 0 <= note.velocity <= 127
            or not 0 <= note.program <= 127
        ):
            raise ValueError("MT3 decoder produced an invalid note event")
    return DecodeResult(
        notes=notes,
        invalid_events=int(invalid_events),
        dropped_events=int(dropped_events),
    )


def decode_audio(adapter: object, audio: np.ndarray) -> DecodeResult:
    return _decode_features(
        adapter,
        adapter.preprocess(audio, SAMPLE_RATE),
    )


def event_digest(result: DecodeResult) -> str:
    digest = hashlib.sha256()
    for note in result.notes:
        digest.update(
            (
                f"{note.onset.hex()}|{note.offset.hex()}|{note.pitch}|"
                f"{note.velocity}|{note.program}|{int(note.is_drum)}\n"
            ).encode("ascii")
        )
    digest.update(f"invalid={result.invalid_events}\n".encode("ascii"))
    digest.update(f"dropped={result.dropped_events}\n".encode("ascii"))
    return digest.hexdigest()


def program_family(note: DecodedNote) -> str:
    if note.is_drum:
        return "drums"
    return PROGRAM_FAMILIES[note.program // 8]


def _base_inputs_report(inputs: FrozenInputs) -> dict[str, object]:
    return {
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "formal_manifest_sha256": FORMAL_MANIFEST_SHA256,
        "calibration_candidate_cache_set_sha256": (
            CALIBRATION_CACHE_SET_SHA256
        ),
        "calibration_candidate_cache_mapping_sha256": (
            CALIBRATION_CACHE_MAPPING_SHA256
        ),
        "partition_sha256": PARTITION_SHA256,
        "calibration_audio_set_sha256": inputs.calibration_audio_set_sha256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_size": CHECKPOINT_SIZE,
    }


def _audit_progress_identity(
    inputs: FrozenInputs,
    *,
    pilot: dict[str, object],
) -> dict[str, object]:
    return {
        "audit_version": AUDIT_VERSION,
        "inputs": _base_inputs_report(inputs),
        "pilot_report": pilot,
        "record_count": len(inputs.calibration_records),
        "inference_segment_batch_size": INFERENCE_SEGMENT_BATCH_SIZE,
        "max_decode_length": MAX_DECODE_LENGTH,
        "inference_precision": INFERENCE_PRECISION,
        "decoder_kv_cache": True,
        "tf32": True,
    }


def _counter_payload(
    value: object,
    *,
    name: str,
    integer_keys: bool = False,
) -> Counter:
    if not isinstance(value, dict):
        raise ValueError(f"Audit progress {name} is invalid")
    result: Counter = Counter()
    for raw_key, raw_count in value.items():
        if not isinstance(raw_key, str) or isinstance(raw_count, bool):
            raise ValueError(f"Audit progress {name} is invalid")
        try:
            key = int(raw_key) if integer_keys else raw_key
            count = int(raw_count)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Audit progress {name} is invalid") from error
        if count < 0 or count != raw_count:
            raise ValueError(f"Audit progress {name} is invalid")
        result[key] = count
    return result


def _audit_progress_payload(
    progress: AuditProgress,
    *,
    identity: dict[str, object],
) -> dict[str, object]:
    return {
        "format_version": AUDIT_PROGRESS_VERSION,
        "identity": identity,
        "next_record_index": progress.next_record_index,
        "aggregates": {
            "counts": dict(sorted(progress.counts.items())),
            "predicted_by_pitch": {
                str(key): value
                for key, value in sorted(progress.predicted_by_pitch.items())
            },
            "program_families": dict(
                sorted(progress.program_families.items())
            ),
            "inference_seconds": progress.inference_seconds,
            "model_load_seconds": progress.model_load_seconds,
            "model_load_count": progress.model_load_count,
            "peak_allocated_bytes": progress.peak_allocated_bytes,
            "peak_reserved_bytes": progress.peak_reserved_bytes,
        },
    }


def _load_audit_progress(
    path: Path | None,
    *,
    identity: dict[str, object],
) -> AuditProgress:
    if path is None or not path.is_file():
        return AuditProgress()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Audit progress checkpoint is invalid") from error
    if (
        not isinstance(payload, dict)
        or payload.get("format_version") != AUDIT_PROGRESS_VERSION
        or payload.get("identity") != identity
    ):
        raise ValueError("Audit progress checkpoint identity mismatch")
    aggregates = payload.get("aggregates")
    if not isinstance(aggregates, dict):
        raise ValueError("Audit progress checkpoint aggregates are invalid")
    next_record_index = payload.get("next_record_index")
    if (
        isinstance(next_record_index, bool)
        or not isinstance(next_record_index, int)
        or not 0 <= next_record_index <= int(identity["record_count"])
    ):
        raise ValueError("Audit progress checkpoint position is invalid")

    def nonnegative_integer(name: str) -> int:
        value = aggregates.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                f"Audit progress checkpoint {name} is invalid"
            )
        return value

    def nonnegative_float(name: str) -> float:
        value = aggregates.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Audit progress checkpoint {name} is invalid"
            )
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(
                f"Audit progress checkpoint {name} is invalid"
            )
        return result

    counts = _counter_payload(aggregates.get("counts"), name="counts")
    if counts["tracks"] != next_record_index:
        raise ValueError("Audit progress checkpoint track count mismatch")
    predicted_by_pitch = _counter_payload(
        aggregates.get("predicted_by_pitch"),
        name="predicted_by_pitch",
        integer_keys=True,
    )
    if any(
        not PITCH_MIN <= pitch <= PITCH_MAX
        for pitch in predicted_by_pitch
    ):
        raise ValueError("Audit progress checkpoint pitch is invalid")
    program_families = _counter_payload(
        aggregates.get("program_families"),
        name="program_families",
    )
    if any(
        family not in (*PROGRAM_FAMILIES, "drums")
        for family in program_families
    ):
        raise ValueError(
            "Audit progress checkpoint program family is invalid"
        )
    return AuditProgress(
        next_record_index=next_record_index,
        counts=counts,
        predicted_by_pitch=predicted_by_pitch,
        program_families=program_families,
        inference_seconds=nonnegative_float("inference_seconds"),
        model_load_seconds=nonnegative_float("model_load_seconds"),
        model_load_count=nonnegative_integer("model_load_count"),
        peak_allocated_bytes=nonnegative_integer("peak_allocated_bytes"),
        peak_reserved_bytes=nonnegative_integer("peak_reserved_bytes"),
    )


def _write_audit_progress(
    path: Path | None,
    progress: AuditProgress,
    *,
    identity: dict[str, object],
) -> None:
    if path is not None:
        write_report(
            path,
            _audit_progress_payload(progress, identity=identity),
        )


def _is_fatal_cuda_error(error: BaseException) -> bool:
    markers = (
        "cuda error",
        "cuda runtime",
        "cuda out of memory",
        "illegal memory access",
        "device-side assert",
        "launch failure",
        "cublas_status",
        "cudnn_status",
    )
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = f"{type(current).__name__}: {current}".lower()
        if any(marker in text for marker in markers):
            return True
        current = current.__cause__ or current.__context__
    return False


def run_resource_pilot(inputs: FrozenInputs) -> dict[str, object]:
    import torch

    selected = inputs.calibration_records[:PILOT_TRACKS]
    if len(selected) != PILOT_TRACKS:
        raise ValueError("Resource pilot requires exactly 12 calibration records")
    model_load_started = time.perf_counter()
    adapter, load_report = load_safe_adapter(inputs.checkpoint_path)
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - model_load_started
    device_total_bytes = int(
        torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    )

    completed_tracks = 0
    inference_failures = 0
    deterministic_mismatches = 0
    audio_seconds = 0.0
    first_pass_seconds = 0.0
    repeat_pass_seconds = 0.0
    peak_allocated_bytes = 0
    peak_reserved_bytes = 0
    event_digests: list[str] = []
    for index, record in enumerate(selected, start=1):
        failure_stage = "load_audio"
        try:
            audio = _load_audio(record.audio_path)
            audio_seconds += len(audio) / SAMPLE_RATE
            failure_stage = "preprocess"
            features = adapter.preprocess(audio, SAMPLE_RATE)
            pass_digests: list[str] = []
            pass_elapsed: list[float] = []
            torch.cuda.reset_peak_memory_stats()
            for pass_index in range(2):
                failure_stage = f"inference_pass_{pass_index + 1}"
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = _decode_features(adapter, features)
                torch.cuda.synchronize()
                pass_elapsed.append(time.perf_counter() - started)
                pass_digests.append(event_digest(result))
                print(
                    json.dumps(
                        {
                            "stage": "resource_pilot",
                            "processed": index,
                            "total": PILOT_TRACKS,
                            "pass": pass_index + 1,
                            "status": "complete",
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            peak_allocated_bytes = max(
                peak_allocated_bytes,
                int(torch.cuda.max_memory_allocated()),
            )
            peak_reserved_bytes = max(
                peak_reserved_bytes,
                int(torch.cuda.max_memory_reserved()),
            )
            first_pass_seconds += pass_elapsed[0]
            repeat_pass_seconds += pass_elapsed[1]
            if pass_digests[0] != pass_digests[1]:
                deterministic_mismatches += 1
                continue
            completed_tracks += 1
            event_digests.append(pass_digests[0])
        except Exception as error:
            inference_failures += 1
            torch.cuda.empty_cache()
            print(
                json.dumps(
                    {
                        "stage": "resource_pilot",
                        "processed": index,
                        "total": PILOT_TRACKS,
                        "status": "failed",
                        "failure_stage": failure_stage,
                        "error_class": type(error).__name__,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    calibration_seconds = sum(
        record.annotation.duration for record in inputs.calibration_records
    )
    measured_single_pass_seconds = (
        first_pass_seconds + repeat_pass_seconds
    ) / 2.0
    projected_seconds = _projected_runtime_seconds(
        measured_single_pass_seconds,
        calibration_seconds,
        audio_seconds,
    )
    headroom_ratio = (
        1.0 - peak_reserved_bytes / device_total_bytes
        if device_total_bytes > 0
        else None
    )
    gates = {
        "all_tracks_complete": (
            completed_tracks == PILOT_TRACKS and inference_failures == 0
        ),
        "deterministic_event_digests": deterministic_mismatches == 0,
        "safe_checkpoint_load": (
            load_report["weights_only"]
            and load_report["tensor_state_only"]
            and load_report["strict"]
            and not load_report["unrestricted_pickle"]
        ),
        "projected_runtime_within_budget": (
            projected_seconds is not None
            and projected_seconds <= MAXIMUM_PROJECTED_GPU_HOURS * 3600
        ),
        "device_headroom_at_least_20_percent": (
            headroom_ratio is not None
            and headroom_ratio >= MINIMUM_DEVICE_HEADROOM
        ),
    }
    status = "passed_resource_pilot" if all(gates.values()) else "rejected_resource_pilot"
    return {
        "version": AUDIT_VERSION,
        "mode": "resource_pilot",
        "status": status,
        "aggregate_only": True,
        "inputs": {
            **_base_inputs_report(inputs),
            **load_report,
        },
        "contract": {
            "device": "cuda",
            "sample_rate": SAMPLE_RATE,
            "mono": True,
            "inference_segment_batch_size": (
                INFERENCE_SEGMENT_BATCH_SIZE
            ),
            "decoder_kv_cache": True,
            "inference_precision": INFERENCE_PRECISION,
            "tf32": True,
            "deterministic_algorithms": False,
            "empirical_event_digest_determinism_required": True,
            "pilot_tracks": PILOT_TRACKS,
            "repeat_inference": True,
            "maximum_projected_gpu_hours": MAXIMUM_PROJECTED_GPU_HOURS,
            "minimum_device_headroom": MINIMUM_DEVICE_HEADROOM,
            "quality_labels_joined": False,
        },
        "counts": {
            "tracks_selected": PILOT_TRACKS,
            "tracks_completed": completed_tracks,
            "inference_failures": inference_failures,
            "deterministic_mismatches": deterministic_mismatches,
        },
        "resources": {
            "calibration_audio_seconds": calibration_seconds,
            "pilot_audio_seconds": audio_seconds,
            "model_load_seconds": model_load_seconds,
            "first_pass_inference_seconds": first_pass_seconds,
            "repeat_pass_inference_seconds": repeat_pass_seconds,
            "measured_single_pass_seconds": measured_single_pass_seconds,
            "projected_268_track_seconds": projected_seconds,
            "projected_268_track_gpu_hours": (
                projected_seconds / 3600
                if projected_seconds is not None
                else None
            ),
            "device_total_bytes": device_total_bytes,
            "peak_allocated_bytes": peak_allocated_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
            "device_headroom_ratio": headroom_ratio,
        },
        "determinism": {
            "event_digest_set_sha256": _digest_values(event_digests),
        },
        "gates": gates,
    }


def candidate_proposals(
    notes: Iterable[DecodedNote],
    candidate_groups: CandidateGroups,
) -> tuple[set[tuple[int, int]], Counter[str]]:
    proposals: set[tuple[int, int]] = set()
    diagnostics: Counter[str] = Counter()
    for note in notes:
        diagnostics["decoded_notes"] += 1
        diagnostics[f"program_family:{program_family(note)}"] += 1
        if note.is_drum:
            diagnostics["ignored_drum_notes"] += 1
            continue
        if not PITCH_MIN <= note.pitch <= PITCH_MAX:
            diagnostics["ignored_out_of_range_notes"] += 1
            continue
        if not len(candidate_groups.onsets):
            diagnostics["ignored_unmatched_onsets"] += 1
            continue
        distances = np.abs(candidate_groups.onsets - note.onset)
        group_index = int(np.argmin(distances))
        if float(distances[group_index]) > GROUP_TOLERANCE_SECONDS:
            diagnostics["ignored_unmatched_onsets"] += 1
            continue
        pitch_index = note.pitch - PITCH_MIN
        if candidate_groups.masks[group_index, pitch_index]:
            diagnostics["ignored_existing_pitches"] += 1
            continue
        proposal = (group_index, pitch_index)
        if proposal in proposals:
            diagnostics["ignored_duplicate_proposals"] += 1
            continue
        proposals.add(proposal)
        diagnostics["predicted_items"] += 1
        diagnostics[f"predicted_pitch:{note.pitch}"] += 1
    return proposals, diagnostics


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _projected_runtime_seconds(
    measured_seconds: float,
    calibration_audio_seconds: float,
    pilot_audio_seconds: float,
) -> float | None:
    if pilot_audio_seconds <= 0:
        return None
    return (
        measured_seconds
        * calibration_audio_seconds
        / pilot_audio_seconds
    )


def _verify_passed_pilot(
    path: Path,
    *,
    inputs: FrozenInputs,
) -> dict[str, object]:
    pilot_path = _validate_boundary(
        path,
        allowed_root=inputs.training_root,
        label="Resource pilot report",
    )
    try:
        report = json.loads(pilot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Resource pilot report is invalid") from error
    if (
        report.get("version") != AUDIT_VERSION
        or report.get("mode") != "resource_pilot"
        or report.get("status") != "passed_resource_pilot"
        or report.get("aggregate_only") is not True
    ):
        raise ValueError("A passed frozen resource pilot is required")
    report_inputs = report.get("inputs")
    if not isinstance(report_inputs, dict):
        raise ValueError("Resource pilot input metadata is missing")
    for name, value in _base_inputs_report(inputs).items():
        if report_inputs.get(name) != value:
            raise ValueError("Resource pilot input identity mismatch")
    gates = report.get("gates")
    if not isinstance(gates, dict) or not gates or not all(
        value is True for value in gates.values()
    ):
        raise ValueError("Resource pilot gates are not all passing")
    return {
        "sha256": sha256_file(pilot_path),
        "status": report["status"],
    }


def audit_candidate_completion(
    inputs: FrozenInputs,
    *,
    pilot_report_path: Path,
    progress_path: Path | None = None,
    max_tracks_per_process: int | None = None,
) -> dict[str, object]:
    import torch

    if (
        max_tracks_per_process is not None
        and max_tracks_per_process <= 0
    ):
        raise ValueError("Audit process track limit must be positive")
    if max_tracks_per_process is not None and progress_path is None:
        raise ValueError("Chunked audit requires a progress checkpoint")
    pilot = _verify_passed_pilot(pilot_report_path, inputs=inputs)
    progress_identity = _audit_progress_identity(inputs, pilot=pilot)
    progress = _load_audit_progress(
        progress_path,
        identity=progress_identity,
    )
    model_load_started = time.perf_counter()
    try:
        adapter, load_report = load_safe_adapter(inputs.checkpoint_path)
        torch.cuda.synchronize()
    except Exception as error:
        if _is_fatal_cuda_error(error):
            raise RecoverableCudaError(
                "CUDA worker restart required during model load"
            ) from error
        raise
    progress.model_load_seconds += time.perf_counter() - model_load_started
    progress.model_load_count += 1
    _write_audit_progress(
        progress_path,
        progress,
        identity=progress_identity,
    )

    processed_this_process = 0
    for record_index in range(
        progress.next_record_index,
        len(inputs.calibration_records),
    ):
        record = inputs.calibration_records[record_index]
        index = record_index + 1
        candidate_groups = _candidate_groups(
            record.annotation,
            manifest_path=inputs.manifest_path,
            candidate_cache_directory=inputs.candidate_cache_directory,
            training_root=inputs.training_root,
            cache_path_override=inputs.candidate_cache_paths[
                record.audio_sha256
            ],
        )
        labels, target_counts = _reference_targets(
            record.annotation,
            candidate_groups,
        )
        track_counts: Counter[str] = Counter()
        track_predicted_by_pitch: Counter[int] = Counter()
        track_program_families: Counter[str] = Counter()
        track_counts["tracks"] = 1
        track_counts["candidate_groups"] = len(candidate_groups.onsets)
        track_counts["candidate_events"] = candidate_groups.events
        track_counts["excluded_candidate_events"] = (
            candidate_groups.excluded_events
        )
        track_counts["excluded_reference_events"] = (
            target_counts.excluded_reference_events
        )
        track_counts["out_of_range_reference_events"] = (
            target_counts.out_of_range_reference_events
        )
        track_counts["matched_reference_groups"] = (
            target_counts.matched_reference_groups
        )
        track_counts["missing_onset_reference_groups"] = (
            target_counts.missing_onset_reference_groups
        )
        track_counts["matched_candidate_groups"] = (
            target_counts.matched_candidate_groups
        )
        eligible = ~candidate_groups.masks.astype(np.bool_)
        track_counts["positive_items"] = int(labels.sum())
        track_counts["negative_items"] = int((eligible & ~labels).sum())
        track_inference_seconds = 0.0
        track_peak_allocated_bytes = 0
        track_peak_reserved_bytes = 0
        status = "complete"
        try:
            audio = _load_audio(record.audio_path)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = decode_audio(adapter, audio)
            torch.cuda.synchronize()
            track_inference_seconds = time.perf_counter() - started
            track_peak_allocated_bytes = int(
                torch.cuda.max_memory_allocated()
            )
            track_peak_reserved_bytes = int(
                torch.cuda.max_memory_reserved()
            )
        except Exception as error:
            if _is_fatal_cuda_error(error):
                print(
                    json.dumps(
                        {
                            "stage": "quality_audit",
                            "next_record_index": record_index,
                            "total": len(inputs.calibration_records),
                            "status": "cuda_restart_required",
                            "error_class": type(error).__name__,
                        },
                        sort_keys=True,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                raise RecoverableCudaError(
                    "CUDA worker restart required"
                ) from error
            track_counts["inference_failures"] = 1
            status = "failed"
        else:
            proposals, diagnostics = candidate_proposals(
                result.notes,
                candidate_groups,
            )
            for name, value in diagnostics.items():
                if name.startswith("predicted_pitch:"):
                    track_predicted_by_pitch[
                        int(name.split(":", 1)[1])
                    ] += value
                elif name.startswith("program_family:"):
                    track_program_families[
                        name.split(":", 1)[1]
                    ] += value
                else:
                    track_counts[name] += value
            track_counts["invalid_decoded_events"] = result.invalid_events
            track_counts["dropped_decoded_events"] = result.dropped_events
            true_positives = sum(
                bool(labels[group_index, pitch_index])
                for group_index, pitch_index in proposals
            )
            track_counts["true_positives"] = true_positives
            track_counts["false_positives"] = (
                len(proposals) - true_positives
            )

        progress.counts.update(track_counts)
        progress.predicted_by_pitch.update(track_predicted_by_pitch)
        progress.program_families.update(track_program_families)
        progress.inference_seconds += track_inference_seconds
        progress.peak_allocated_bytes = max(
            progress.peak_allocated_bytes,
            track_peak_allocated_bytes,
        )
        progress.peak_reserved_bytes = max(
            progress.peak_reserved_bytes,
            track_peak_reserved_bytes,
        )
        progress.next_record_index = index
        _write_audit_progress(
            progress_path,
            progress,
            identity=progress_identity,
        )
        print(
            json.dumps(
                {
                    "stage": "quality_audit",
                    "processed": index,
                    "total": len(inputs.calibration_records),
                    "status": status,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        processed_this_process += 1
        if (
            max_tracks_per_process is not None
            and processed_this_process >= max_tracks_per_process
            and progress.next_record_index < len(inputs.calibration_records)
        ):
            raise AuditChunkComplete(progress.next_record_index)

    counts = progress.counts.copy()
    counts["false_negatives"] = (
        counts["positive_items"] - counts["true_positives"]
    )
    precision = _rate(counts["true_positives"], counts["predicted_items"])
    recall = _rate(counts["true_positives"], counts["positive_items"])
    f1 = _rate(
        2 * counts["true_positives"],
        (
            2 * counts["true_positives"]
            + counts["false_positives"]
            + counts["false_negatives"]
        ),
    )
    quality_gate = {
        "precision_at_least_0_75": precision >= MINIMUM_PRECISION,
        "recall_at_least_0_10": recall >= MINIMUM_RECALL,
        "no_inference_failures": counts["inference_failures"] == 0,
    }
    status = (
        "eligible_for_governed_evaluation_preregistration"
        if all(quality_gate.values())
        else "rejected_candidate_completion_gate"
    )
    return {
        "version": AUDIT_VERSION,
        "mode": "quality_audit",
        "status": status,
        "aggregate_only": True,
        "inputs": {
            **_base_inputs_report(inputs),
            **load_report,
            "pilot_report": pilot,
        },
        "contract": {
            "pitch_min": PITCH_MIN,
            "pitch_max": PITCH_MAX,
            "candidate_frontend": {
                "onset_threshold": ONSET_THRESHOLD,
                "frame_threshold": FRAME_THRESHOLD,
                "minimum_note_length_ms": MINIMUM_NOTE_LENGTH_MS,
            },
            "candidate_group_tolerance_seconds": GROUP_TOLERANCE_SECONDS,
            "reference_match_tolerance_seconds": MATCH_TOLERANCE_SECONDS,
            "new_onset_groups_allowed": False,
            "program_filter": None,
            "minimum_precision": MINIMUM_PRECISION,
            "minimum_recall": MINIMUM_RECALL,
        },
        "counts": dict(sorted(counts.items())),
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "predicted_items_by_midi_pitch": {
            str(pitch): progress.predicted_by_pitch[pitch]
            for pitch in range(PITCH_MIN, PITCH_MAX + 1)
        },
        "decoded_program_family_counts": {
            family: progress.program_families[family]
            for family in (*PROGRAM_FAMILIES, "drums")
        },
        "resources": {
            "model_load_seconds": progress.model_load_seconds,
            "model_load_count": progress.model_load_count,
            "inference_seconds": progress.inference_seconds,
            "peak_allocated_bytes": progress.peak_allocated_bytes,
            "peak_reserved_bytes": progress.peak_reserved_bytes,
        },
        "quality_gate": quality_gate,
    }


def write_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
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
            "Run the frozen Slakh-only MT3 candidate-completion resource "
            "pilot or training-only quality audit."
        )
    )
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--progress-checkpoint", type=Path)
    parser.add_argument("--max-audit-tracks-per-process", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--audit", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    training_root = _validate_boundary(
        arguments.training_root,
        allowed_root=PROJECT_ROOT,
        label="Training root",
    )
    runtime_directory = _configure_project_local_runtime(training_root)
    verification_session_token = os.environ.get(
        "STRINGTRACE_AUDIT_SESSION_TOKEN"
    )
    if verification_session_token is not None and (
        len(verification_session_token) != 64
        or any(
            character not in "0123456789abcdef"
            for character in verification_session_token
        )
    ):
        raise ValueError("Audit verification session token is invalid")
    inputs = load_frozen_inputs(
        training_root,
        arguments.preregistration,
        arguments.checkpoint,
        verification_cache_path=(
            runtime_directory / "input-verification-cache.json"
            if verification_session_token is not None
            else None
        ),
        verification_session_token=verification_session_token,
    )
    progress_path: Path | None = None
    try:
        if arguments.pilot:
            report = run_resource_pilot(inputs)
            default_report_path = inputs.training_root / PILOT_REPORT_RELATIVE
        else:
            pilot_report_path = (
                arguments.pilot_report
                if arguments.pilot_report is not None
                else inputs.training_root / PILOT_REPORT_RELATIVE
            )
            progress_path = _validate_boundary(
                arguments.progress_checkpoint
                or inputs.training_root / AUDIT_PROGRESS_RELATIVE,
                allowed_root=inputs.training_root,
                label="Slakh-only MT3 audit progress checkpoint",
            )
            report = audit_candidate_completion(
                inputs,
                pilot_report_path=pilot_report_path,
                progress_path=progress_path,
                max_tracks_per_process=(
                    arguments.max_audit_tracks_per_process
                ),
            )
            default_report_path = inputs.training_root / AUDIT_REPORT_RELATIVE
    except AuditChunkComplete as chunk:
        print(
            json.dumps(
                {
                    "status": "audit_chunk_complete",
                    "next_record_index": chunk.next_record_index,
                    "report_written": False,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise SystemExit(AUDIT_CHUNK_COMPLETE_EXIT_CODE) from None
    except RecoverableCudaError:
        print(
            json.dumps(
                {
                    "status": "cuda_worker_restart_required",
                    "report_written": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(RECOVERABLE_CUDA_EXIT_CODE) from None
    except RuntimeError as error:
        if str(error) != CUDA_REQUIRED_MESSAGE:
            raise
        print(
            json.dumps(
                {
                    "status": "blocked",
                    "reason": "cuda_required",
                    "fallback": "forbidden",
                    "report_written": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2) from None
    report_path = _validate_boundary(
        arguments.report or default_report_path,
        allowed_root=inputs.training_root,
        label="Slakh-only MT3 audit report",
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
    if progress_path is not None:
        progress_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
