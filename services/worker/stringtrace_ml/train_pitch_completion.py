from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .audit_residual_frontend import audit_residual_frontend
from .candidate_margin import (
    calibration_partition_digest,
    stratified_calibration_partition,
)
from .data_sources import sha256_file
from .features import FeatureConfig
from .onset_position import OnsetPositionConfig, OnsetPositionNet
from .pitch_completion import (
    PitchCompletionConfig,
    PitchCompletionDataset,
    PitchCompletionHead,
    completion_metrics,
    frozen_spectral_embedding,
    merge_completion_counts,
    pitch_completion_loss,
    positive_weights,
    select_completion_candidate,
)
from .schema import TrackAnnotation, load_manifest


PREREGISTRATION_SHA256 = (
    "340da4e4b7ed8ba7f459e4b3757b776f42e965ff57c9a65af4e57eaaf8f63f78"
)
EXPECTED_INPUT_AUDIT_SHA256 = (
    "279457650ebfefa17fad3798be521a6bd4fd7e4ccea7b840db2f64bf0f4191a7"
)
FORMAL_MANIFEST_SHA256 = (
    "cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d"
)
TRAIN_CACHE_SET_SHA256 = (
    "9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2"
)
POSITION_CHECKPOINT_SHA256 = (
    "3e1e3507627b15c7ec1863022e6ae2ad8da5717a73cab7b6352d90e0d108c5dd"
)
EXPECTED_PARTITION_SHA256 = (
    "c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f"
)

CALIBRATION_FRACTION = 0.2
PARTITION_SEED = 20261122
TRAINING_SEED = 20261123
P3_GROUP_ID = "guitar-techs-P3"
EPOCHS = 3
BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
MINIMUM_LEARNING_RATE = 5e-6
GRADIENT_NORM_CAP = 5.0
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)
MINIMUM_PRECISION = 0.75
MINIMUM_RECALL = 0.10
EXPECTED_TRAINABLE_PARAMETERS = 50_609


@dataclass(frozen=True)
class PitchCompletionSelection:
    calibration_track_ids: frozenset[str]
    gradient_track_ids: frozenset[str]
    partition_keys: frozenset[tuple[str, ...]]
    partition_counts: dict[str, object]


def _inside_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _verified_path(
    root: Path,
    relative_name: str,
    expected_sha256: str,
    *,
    label: str,
) -> Path:
    path = (root / relative_name).resolve()
    if not _inside_root(path, root):
        raise ValueError(f"Frozen {label} path escapes the training root")
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen {label}: {path.name}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Frozen {label} hash mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )
    return path


def _verify_preregistration(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError("Missing pitch-completion preregistration")
    actual_sha256 = sha256_file(resolved)
    if actual_sha256 != PREREGISTRATION_SHA256:
        raise ValueError(
            "Pitch-completion preregistration hash mismatch: "
            f"expected {PREREGISTRATION_SHA256}, got {actual_sha256}"
        )
    return {"name": resolved.name, "sha256": actual_sha256}


def _load_position_model(
    checkpoint_path: Path,
) -> tuple[
    OnsetPositionNet,
    FeatureConfig,
    OnsetPositionConfig,
    dict[str, object],
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if int(checkpoint.get("format_version", 0)) != 1:
        raise ValueError("Unsupported onset-position checkpoint format")
    feature_config = FeatureConfig.from_dict(
        dict(checkpoint.get("feature_config", {}))
    )
    position_config = OnsetPositionConfig.from_dict(
        dict(checkpoint.get("model_config", {}))
    )
    model = OnsetPositionNet(feature_config, position_config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return (
        model,
        feature_config,
        position_config,
        dict(checkpoint.get("metadata", {})),
    )


def select_tracks(
    annotations: list[TrackAnnotation],
) -> PitchCompletionSelection:
    track_ids = [annotation.track_id for annotation in annotations]
    duplicates = sorted(
        track_id
        for track_id, count in Counter(track_ids).items()
        if count > 1
    )
    if duplicates:
        raise ValueError(
            "Pitch completion requires globally unique training track IDs: "
            + ", ".join(duplicates)
        )
    p3_annotations = [
        annotation
        for annotation in annotations
        if annotation.group_id == P3_GROUP_ID
    ]
    partition_annotations = [
        annotation
        for annotation in annotations
        if annotation.group_id != P3_GROUP_ID
    ]
    selected_indexes, selected_keys, partition_counts = (
        stratified_calibration_partition(
            partition_annotations,
            fraction=CALIBRATION_FRACTION,
            seed=PARTITION_SEED,
            stratify_by_group_datasets={"GuitarSet"},
        )
    )
    partition_digest = calibration_partition_digest(selected_keys)
    if partition_digest != EXPECTED_PARTITION_SHA256:
        raise ValueError(
            "Frozen calibration partition mismatch: "
            f"expected {EXPECTED_PARTITION_SHA256}, got {partition_digest}"
        )
    calibration_track_ids = frozenset(
        partition_annotations[index].track_id
        for index in selected_indexes
    )
    gradient_track_ids = frozenset(
        annotation.track_id
        for annotation in partition_annotations
        if annotation.track_id not in calibration_track_ids
    ) | frozenset(annotation.track_id for annotation in p3_annotations)
    if calibration_track_ids & gradient_track_ids:
        raise ValueError("Calibration and gradient tracks overlap")
    if calibration_track_ids | gradient_track_ids != frozenset(track_ids):
        raise ValueError("Pitch-completion partition does not cover all tracks")
    return PitchCompletionSelection(
        calibration_track_ids=calibration_track_ids,
        gradient_track_ids=gradient_track_ids,
        partition_keys=frozenset(selected_keys),
        partition_counts=partition_counts,
    )


def _class_weight_report(
    dataset: PitchCompletionDataset,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    positives, negatives = dataset.class_counts()
    weights, supported = positive_weights(positives, negatives)
    payload = {
        "positives": positives.tolist(),
        "negatives": negatives.tolist(),
        "positive_weights": [float(value) for value in weights.tolist()],
        "supported": [bool(value) for value in supported.tolist()],
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        weights,
        supported,
        {
            "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            **payload,
        },
    )


def _build_datasets(
    root: Path,
    formal_manifest: Path,
    selection: PitchCompletionSelection,
    *,
    feature_config: object,
    position_config: object,
) -> tuple[PitchCompletionDataset, PitchCompletionDataset]:
    common = {
        "split": "train",
        "candidate_cache_directory": (
            root / "governed-v1/.basic-pitch-cache"
        ),
        "feature_cache_directory": root / "governed-v1/.feature-cache",
        "feature_config": feature_config,
        "position_config": position_config,
    }
    training = PitchCompletionDataset(
        formal_manifest,
        **common,
        included_track_ids=selection.gradient_track_ids,
    )
    calibration = PitchCompletionDataset(
        formal_manifest,
        **common,
        included_track_ids=selection.calibration_track_ids,
    )
    return training, calibration


def build_input_audit(
    root: Path,
    preregistration: Path,
) -> tuple[
    dict[str, object],
    PitchCompletionDataset,
    PitchCompletionDataset,
    PitchCompletionHead,
    torch.Tensor,
    torch.Tensor,
    object,
    object,
    dict[str, object],
    PitchCompletionSelection,
]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError("Training root does not exist")
    preregistration_identity = _verify_preregistration(preregistration)
    formal_manifest = _verified_path(
        root,
        "governed-v1/formal-training-manifest-v3.jsonl",
        FORMAL_MANIFEST_SHA256,
        label="formal-v3 manifest",
    )
    position_checkpoint = _verified_path(
        root,
        "checkpoints/guitarset-onset-position-mixture-v12.pt",
        POSITION_CHECKPOINT_SHA256,
        label="position checkpoint",
    )
    annotations = load_manifest(formal_manifest, "train")
    selection = select_tracks(annotations)
    position_model, feature_config, position_config, position_metadata = (
        _load_position_model(position_checkpoint)
    )
    training, calibration = _build_datasets(
        root,
        formal_manifest,
        selection,
        feature_config=feature_config,
        position_config=position_config,
    )
    class_weights, supported, class_weight_report = _class_weight_report(
        training
    )
    completion_config = PitchCompletionConfig()
    completion_head = PitchCompletionHead(
        position_config.hidden_size,
        completion_config,
    )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in completion_head.parameters()
        if parameter.requires_grad
    )
    if trainable_parameters != EXPECTED_TRAINABLE_PARAMETERS:
        raise ValueError(
            "Pitch-completion trainable parameter mismatch: "
            f"expected {EXPECTED_TRAINABLE_PARAMETERS}, "
            f"got {trainable_parameters}"
        )
    cache_audit = audit_residual_frontend(
        [("Formal-v3", formal_manifest)],
        candidate_cache_directory=(
            root / "governed-v1/.basic-pitch-cache"
        ),
        allowed_root=root,
        split="train",
    )
    cache_set_sha256 = str(cache_audit["cache"]["set_sha256"])
    if cache_set_sha256 != TRAIN_CACHE_SET_SHA256:
        raise ValueError(
            "Frozen training cache-set mismatch: "
            f"expected {TRAIN_CACHE_SET_SHA256}, got {cache_set_sha256}"
        )
    audit = {
        "version": "residual-pitch-completion-v1-input-audit",
        "preregistration": preregistration_identity,
        "formal_manifest": {
            "name": formal_manifest.name,
            "sha256": sha256_file(formal_manifest),
            "train_records": len(annotations),
        },
        "position_checkpoint": {
            "name": position_checkpoint.name,
            "sha256": sha256_file(position_checkpoint),
            "metadata": position_metadata,
        },
        "candidate_cache": cache_audit["cache"],
        "partition": {
            "fraction": CALIBRATION_FRACTION,
            "seed": PARTITION_SEED,
            "selected_key_sha256": calibration_partition_digest(
                set(selection.partition_keys)
            ),
            "calibration_tracks": len(selection.calibration_track_ids),
            "gradient_tracks": len(selection.gradient_track_ids),
            "counts": selection.partition_counts,
        },
        "datasets": {
            "gradient": training.audit_counts(),
            "calibration": calibration.audit_counts(),
        },
        "class_weights": class_weight_report,
        "model": {
            "config": completion_config.to_dict(),
            "spectral_size": position_config.hidden_size,
            "trainable_parameters": trainable_parameters,
        },
        "optimization": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "minimum_learning_rate": MINIMUM_LEARNING_RATE,
            "gradient_norm_cap": GRADIENT_NORM_CAP,
            "seed": TRAINING_SEED,
            "thresholds": list(THRESHOLDS),
            "minimum_precision": MINIMUM_PRECISION,
            "minimum_recall": MINIMUM_RECALL,
            "device": "cpu",
        },
    }
    return (
        audit,
        training,
        calibration,
        completion_head,
        class_weights,
        supported,
        feature_config,
        position_config,
        position_metadata,
        selection,
    )


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _run_training_epoch(
    position_model: object,
    completion_head: PitchCompletionHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    supported: torch.Tensor,
) -> float:
    position_model.eval()
    completion_head.train()
    loss_total = 0.0
    batches = 0
    for batch_index, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        spectral = frozen_spectral_embedding(
            position_model,
            batch["features"],
        )
        logits = completion_head(spectral, batch["candidate_mask"])
        loss = pitch_completion_loss(
            logits,
            batch["target_mask"],
            batch["eligible_mask"],
            class_weights,
            supported,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            completion_head.parameters(),
            GRADIENT_NORM_CAP,
        )
        optimizer.step()
        loss_total += float(loss.detach())
        batches += 1
        if batch_index % 100 == 0 or batch_index == len(loader):
            print(
                json.dumps(
                    {
                        "stage": "training",
                        "batch": batch_index,
                        "batches": len(loader),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return loss_total / max(1, batches)


def _evaluate(
    position_model: object,
    completion_head: PitchCompletionHead,
    loader: DataLoader,
    class_weights: torch.Tensor,
    supported: torch.Tensor,
) -> tuple[float, dict[float, dict[str, int | float]]]:
    position_model.eval()
    completion_head.eval()
    losses: list[float] = []
    counts: dict[float, list[dict[str, int | float]]] = {
        threshold: [] for threshold in THRESHOLDS
    }
    with torch.no_grad():
        for batch in loader:
            spectral = frozen_spectral_embedding(
                position_model,
                batch["features"],
            )
            logits = completion_head(spectral, batch["candidate_mask"])
            losses.append(
                float(
                    pitch_completion_loss(
                        logits,
                        batch["target_mask"],
                        batch["eligible_mask"],
                        class_weights,
                        supported,
                    )
                )
            )
            for threshold in THRESHOLDS:
                counts[threshold].append(
                    completion_metrics(
                        logits,
                        batch["target_mask"],
                        batch["eligible_mask"],
                        supported,
                        threshold=threshold,
                    )
                )
    return (
        sum(losses) / max(1, len(losses)),
        {
            threshold: merge_completion_counts(values)
            for threshold, values in counts.items()
        },
    )


def _append_log(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                value,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def train(
    root: Path,
    preregistration: Path,
) -> dict[str, object]:
    (
        audit,
        training,
        calibration,
        completion_head,
        class_weights,
        supported,
        feature_config,
        position_config,
        position_metadata,
        selection,
    ) = build_input_audit(root, preregistration)
    root = root.resolve()
    audit_path = root / "reports/residual-pitch-completion-v1-input-audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(
            "Run --audit-only and freeze the input audit before training"
        )
    audit_sha256 = sha256_file(audit_path)
    if not EXPECTED_INPUT_AUDIT_SHA256:
        raise ValueError(
            "Training is blocked until EXPECTED_INPUT_AUDIT_SHA256 is frozen"
        )
    if audit_sha256 != EXPECTED_INPUT_AUDIT_SHA256:
        raise ValueError(
            "Pitch-completion input audit hash mismatch: "
            f"expected {EXPECTED_INPUT_AUDIT_SHA256}, got {audit_sha256}"
        )
    if audit != json.loads(audit_path.read_text(encoding="utf-8")):
        raise ValueError("Pitch-completion input audit content changed")

    output_path = root / "checkpoints/residual-pitch-completion-v1.pt"
    log_path = root / "reports/residual-pitch-completion-v1-training.jsonl"
    if output_path.exists() or log_path.exists():
        raise FileExistsError(
            "Pitch-completion fixed outputs already exist; retry is prohibited"
        )
    random.seed(TRAINING_SEED)
    np.random.seed(TRAINING_SEED)
    torch.manual_seed(TRAINING_SEED)
    completion_head = PitchCompletionHead(
        position_config.hidden_size,
        PitchCompletionConfig(),
    )
    position_checkpoint = (
        root / "checkpoints/guitarset-onset-position-mixture-v12.pt"
    )
    position_model, _, _, _ = _load_position_model(position_checkpoint)
    feature_cache = {
        "gradient": training.prepare_feature_cache(),
        "calibration": calibration.prepare_feature_cache(),
    }
    generator = torch.Generator().manual_seed(TRAINING_SEED)
    training_loader = DataLoader(
        training,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    calibration_loader = DataLoader(
        calibration,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        completion_head.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MINIMUM_LEARNING_RATE,
    )
    selection_records: list[dict[str, object]] = []
    selected_record: dict[str, object] | None = None
    selected_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, EPOCHS + 1):
        training_loss = _run_training_epoch(
            position_model,
            completion_head,
            training_loader,
            optimizer,
            class_weights,
            supported,
        )
        calibration_loss, threshold_metrics = _evaluate(
            position_model,
            completion_head,
            calibration_loader,
            class_weights,
            supported,
        )
        epoch_records: list[dict[str, object]] = []
        for threshold, metrics in threshold_metrics.items():
            record = {
                "epoch": epoch,
                "threshold": threshold,
                **metrics,
            }
            selection_records.append(record)
            epoch_records.append(record)
        current_selected = select_completion_candidate(
            selection_records,
            minimum_precision=MINIMUM_PRECISION,
            minimum_recall=MINIMUM_RECALL,
        )
        if (
            current_selected is not None
            and current_selected is not selected_record
        ):
            selected_record = current_selected
            if int(current_selected["epoch"]) == epoch:
                selected_state = copy.deepcopy(completion_head.state_dict())
        _append_log(
            log_path,
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "calibration_loss": calibration_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "thresholds": epoch_records,
                "selected": selected_record,
            },
        )
        scheduler.step()

    if selected_record is None or selected_state is None:
        return {
            "status": "rejected_training_gate",
            "input_audit_sha256": audit_sha256,
            "training_log_sha256": sha256_file(log_path),
            "feature_cache": feature_cache,
            "selected": None,
        }
    completion_head.load_state_dict(selected_state)
    checkpoint = {
        "format_version": 1,
        "kind": "residual-pitch-completion-v1",
        "model_config": completion_head.config.to_dict(),
        "model_state": completion_head.state_dict(),
        "feature_config": feature_config.to_dict(),
        "position_config": position_config.to_dict(),
        "position_checkpoint": {
            "name": position_checkpoint.name,
            "sha256": sha256_file(position_checkpoint),
            "metadata": position_metadata,
        },
        "input_audit": {
            "name": audit_path.name,
            "sha256": audit_sha256,
        },
        "preregistration": _verify_preregistration(preregistration),
        "partition": {
            "selected_key_sha256": calibration_partition_digest(
                set(selection.partition_keys)
            ),
            "gradient_tracks": len(selection.gradient_track_ids),
            "calibration_tracks": len(selection.calibration_track_ids),
        },
        "class_positive_weights": class_weights,
        "supported_pitches": supported,
        "selected": selected_record,
        "seed": TRAINING_SEED,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    return {
        "status": "eligible_for_governed_evaluation",
        "checkpoint": {
            "name": output_path.name,
            "sha256": sha256_file(output_path),
        },
        "input_audit_sha256": audit_sha256,
        "training_log_sha256": sha256_file(log_path),
        "feature_cache": feature_cache,
        "selected": selected_record,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the fixed residual pitch-completion v1 input audit or "
            "single training job."
        )
    )
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    root = arguments.training_root.resolve()
    if arguments.audit_only:
        audit, *_unused = build_input_audit(
            root,
            arguments.preregistration,
        )
        output = (
            root / "reports/residual-pitch-completion-v1-input-audit.json"
        )
        _write_json(output, audit)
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
        return
    result = train(root, arguments.preregistration)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
