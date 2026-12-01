from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.data import Dataset

from .dataset import GuitarTabDataset
from .features import FeatureConfig
from .model import PITCH_COUNT, PITCH_MAX, PITCH_MIN
from .onset_position import (
    OnsetPositionConfig,
    OnsetPositionNet,
    basic_pitch_cache_path,
    extract_onset_patch,
    group_event_indexes,
    pitch_mask,
)
from .prepare_candidate_cache import validate_candidate_cache
from .schema import TrackAnnotation, reject_quarantined_references


@dataclass(frozen=True)
class PitchCompletionConfig:
    mask_projection_size: int = 64
    hidden_size: int = 128
    dropout: float = 0.1

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "PitchCompletionConfig":
        return cls(
            mask_projection_size=int(value.get("mask_projection_size", 64)),
            hidden_size=int(value.get("hidden_size", 128)),
            dropout=float(value.get("dropout", 0.1)),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PitchCompletionGroup:
    annotation_index: int
    onset: float
    candidate_pitches: tuple[int, ...]
    candidate_duration: float
    target_pitches: tuple[int, ...]


class PitchCompletionDataset(Dataset[dict[str, Tensor]]):
    def __init__(
        self,
        manifest_path: Path,
        *,
        split: str,
        candidate_cache_directory: Path,
        feature_cache_directory: Path,
        feature_config: FeatureConfig | None = None,
        position_config: OnsetPositionConfig | None = None,
        candidate_onset_threshold: float = 0.35,
        candidate_frame_threshold: float = 0.25,
        candidate_minimum_note_length: float = 70.0,
        candidate_match_tolerance: float = 0.05,
        included_track_ids: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.manifest_path = manifest_path.resolve()
        self.candidate_cache_directory = candidate_cache_directory.resolve()
        self.feature_config = feature_config or FeatureConfig()
        self.position_config = position_config or OnsetPositionConfig()
        if (
            not math.isfinite(candidate_match_tolerance)
            or candidate_match_tolerance <= 0
        ):
            raise ValueError(
                "candidate match tolerance must be positive and finite"
            )
        self.candidate_match_tolerance = candidate_match_tolerance
        self.track_dataset = GuitarTabDataset(
            self.manifest_path,
            split=split,
            feature_config=self.feature_config,
            feature_cache_directory=feature_cache_directory,
            included_track_ids=included_track_ids,
        )
        self.annotations = self.track_dataset.annotations
        reject_quarantined_references(self.annotations)
        self.groups: list[PitchCompletionGroup] = []
        self.excluded_reference_events = 0
        self.excluded_candidate_events = 0
        self.out_of_range_reference_events = 0
        for annotation_index, annotation in enumerate(self.annotations):
            audio_path = annotation.resolve_audio(self.manifest_path)
            cache_path = basic_pitch_cache_path(
                audio_path,
                self.candidate_cache_directory,
                onset_threshold=candidate_onset_threshold,
                frame_threshold=candidate_frame_threshold,
                minimum_note_length=candidate_minimum_note_length,
            )
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"Missing Basic Pitch candidate cache: {cache_path.name}"
                )
            validate_candidate_cache(cache_path)
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            raw_candidates = [
                {
                    "onset": float(event["onset"]),
                    "offset": float(event["offset"]),
                    "pitch": int(event["pitch"]),
                }
                for event in payload["events"]
            ]
            candidates = [
                event
                for event in raw_candidates
                if not _is_excluded(
                    float(event["onset"]),
                    annotation,
                )
            ]
            self.excluded_candidate_events += (
                len(raw_candidates) - len(candidates)
            )
            eligible_event_indexes = [
                event_index
                for event_index, event in enumerate(annotation.events)
                if not _is_excluded(event.onset, annotation)
            ]
            self.excluded_reference_events += (
                len(annotation.events) - len(eligible_event_indexes)
            )
            self._append_annotation_groups(
                annotation_index,
                annotation,
                candidates,
                eligible_event_indexes,
            )
        if self.out_of_range_reference_events:
            raise ValueError(
                "Pitch-completion references fall outside MIDI "
                f"{PITCH_MIN}..{PITCH_MAX}: "
                f"{self.out_of_range_reference_events}"
            )

    def _append_annotation_groups(
        self,
        annotation_index: int,
        annotation: TrackAnnotation,
        candidates: list[dict[str, float | int]],
        eligible_event_indexes: list[int],
    ) -> None:
        candidate_groups = group_event_indexes(
            [float(event["onset"]) for event in candidates],
            tolerance=self.position_config.group_tolerance,
        )
        reference_groups = group_event_indexes(
            [
                annotation.events[index].onset
                for index in eligible_event_indexes
            ],
            [
                annotation.events[index].string
                for index in eligible_event_indexes
            ],
            tolerance=self.position_config.group_tolerance,
        )
        references_by_candidate_group: list[list[int]] = [
            [] for _group in candidate_groups
        ]
        for local_reference_indexes in reference_groups:
            reference_indexes = [
                eligible_event_indexes[index]
                for index in local_reference_indexes
            ]
            reference_onset = annotation.events[reference_indexes[0]].onset
            matches = [
                (
                    group_index,
                    abs(
                        float(candidates[indexes[0]]["onset"])
                        - reference_onset
                    ),
                )
                for group_index, indexes in enumerate(candidate_groups)
                if abs(
                    float(candidates[indexes[0]]["onset"])
                    - reference_onset
                )
                <= self.candidate_match_tolerance
            ]
            if matches:
                closest_group = min(
                    matches,
                    key=lambda item: (item[1], item[0]),
                )[0]
                references_by_candidate_group[closest_group].extend(
                    reference_indexes
                )

        for indexes, reference_indexes in zip(
            candidate_groups,
            references_by_candidate_group,
        ):
            candidate_pitches = tuple(
                sorted({int(candidates[index]["pitch"]) for index in indexes})
            )
            reference_pitches: set[int] = set()
            for event_index in reference_indexes:
                event = annotation.events[event_index]
                pitch = annotation.tuning[event.string - 1] + event.fret
                if not PITCH_MIN <= pitch <= PITCH_MAX:
                    self.out_of_range_reference_events += 1
                    continue
                reference_pitches.add(pitch)
            target_pitches = tuple(
                sorted(reference_pitches - set(candidate_pitches))
            )
            durations = [
                float(candidates[index]["offset"])
                - float(candidates[index]["onset"])
                for index in indexes
            ]
            self.groups.append(
                PitchCompletionGroup(
                    annotation_index=annotation_index,
                    onset=float(candidates[indexes[0]]["onset"]),
                    candidate_pitches=candidate_pitches,
                    candidate_duration=float(np.median(durations)),
                    target_pitches=target_pitches,
                )
            )

    def prepare_feature_cache(self) -> dict[str, int]:
        return self.track_dataset.prepare_feature_cache()

    def class_counts(self) -> tuple[np.ndarray, np.ndarray]:
        positives = np.zeros(PITCH_COUNT, dtype=np.int64)
        negatives = np.zeros(PITCH_COUNT, dtype=np.int64)
        for group in self.groups:
            present = {
                pitch
                for pitch in group.candidate_pitches
                if PITCH_MIN <= pitch <= PITCH_MAX
            }
            targets = set(group.target_pitches)
            for pitch in range(PITCH_MIN, PITCH_MAX + 1):
                if pitch in present:
                    continue
                index = pitch - PITCH_MIN
                if pitch in targets:
                    positives[index] += 1
                else:
                    negatives[index] += 1
        return positives, negatives

    def audit_counts(self) -> dict[str, object]:
        positives, negatives = self.class_counts()
        source_tracks: dict[str, int] = {}
        for annotation in self.annotations:
            dataset = str(annotation.provenance.get("dataset", "unknown"))
            source_tracks[dataset] = source_tracks.get(dataset, 0) + 1
        return {
            "tracks": len(self.annotations),
            "groups": len(self.groups),
            "positive_groups": sum(
                bool(group.target_pitches) for group in self.groups
            ),
            "positive_pitch_targets": int(positives.sum()),
            "eligible_negative_pitch_targets": int(negatives.sum()),
            "supported_pitch_bins": int((positives > 0).sum()),
            "excluded_reference_events": self.excluded_reference_events,
            "excluded_candidate_events": self.excluded_candidate_events,
            "sources": dict(sorted(source_tracks.items())),
        }

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        group = self.groups[index]
        annotation = self.annotations[group.annotation_index]
        features = self.track_dataset._load_cached_track(
            group.annotation_index
        )
        if features is None:
            self.track_dataset._prepare_annotation(group.annotation_index)
            features = self.track_dataset._load_cached_track(
                group.annotation_index
            )
        if features is None:
            raise RuntimeError(
                f"Could not create feature cache for {annotation.track_id}"
            )
        candidates = torch.from_numpy(
            pitch_mask(list(group.candidate_pitches))
        )
        targets = torch.from_numpy(pitch_mask(list(group.target_pitches)))
        return {
            "features": torch.from_numpy(
                extract_onset_patch(
                    features,
                    onset=group.onset,
                    feature_config=self.feature_config,
                    config=self.position_config,
                )
            ),
            "candidate_mask": candidates,
            "target_mask": targets,
            "eligible_mask": (candidates == 0).to(torch.float32),
            "onset": torch.tensor(group.onset, dtype=torch.float32),
            "duration": torch.tensor(
                group.candidate_duration,
                dtype=torch.float32,
            ),
        }


class PitchCompletionHead(nn.Module):
    def __init__(
        self,
        spectral_size: int,
        config: PitchCompletionConfig | None = None,
    ) -> None:
        super().__init__()
        self.spectral_size = spectral_size
        self.config = config or PitchCompletionConfig()
        if min(
            spectral_size,
            self.config.mask_projection_size,
            self.config.hidden_size,
        ) <= 0:
            raise ValueError("Pitch-completion dimensions must be positive")
        if not 0 <= self.config.dropout < 1:
            raise ValueError("Pitch-completion dropout must be in [0, 1)")
        self.mask_projection = nn.Sequential(
            nn.Linear(PITCH_COUNT, self.config.mask_projection_size),
            nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Linear(
                spectral_size + self.config.mask_projection_size,
                self.config.hidden_size,
            ),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_size, PITCH_COUNT),
        )

    def forward(
        self,
        spectral_embedding: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        if (
            spectral_embedding.ndim != 2
            or spectral_embedding.shape[1] != self.spectral_size
        ):
            raise ValueError("Spectral embeddings have an invalid shape")
        if (
            candidate_mask.ndim != 2
            or candidate_mask.shape != (
                spectral_embedding.shape[0],
                PITCH_COUNT,
            )
        ):
            raise ValueError("Candidate masks have an invalid shape")
        mask_embedding = self.mask_projection(candidate_mask)
        return self.output(
            torch.cat((spectral_embedding, mask_embedding), dim=1)
        )


def frozen_spectral_embedding(
    position_model: OnsetPositionNet,
    features: Tensor,
) -> Tensor:
    with torch.no_grad():
        return position_model.spectral_projection(
            position_model.spectral_encoder(features)
        )


def positive_weights(
    positives: np.ndarray,
    negatives: np.ndarray,
) -> tuple[Tensor, Tensor]:
    if positives.shape != (PITCH_COUNT,) or negatives.shape != (PITCH_COUNT,):
        raise ValueError("Pitch-completion class counts have an invalid shape")
    if bool((positives < 0).any()) or bool((negatives < 0).any()):
        raise ValueError("Pitch-completion class counts must be non-negative")
    supported = positives > 0
    weights = np.ones(PITCH_COUNT, dtype=np.float32)
    weights[supported] = np.minimum(
        64.0,
        np.maximum(
            1.0,
            negatives[supported] / positives[supported],
        ),
    )
    return torch.from_numpy(weights), torch.from_numpy(supported)


def pitch_completion_loss(
    logits: Tensor,
    targets: Tensor,
    eligible_mask: Tensor,
    class_positive_weights: Tensor,
    supported_pitches: Tensor,
) -> Tensor:
    if logits.ndim != 2 or logits.shape[1] != PITCH_COUNT:
        raise ValueError("Pitch-completion logits have an invalid shape")
    if targets.shape != logits.shape or eligible_mask.shape != logits.shape:
        raise ValueError("Pitch-completion targets and masks must align")
    if class_positive_weights.shape != (PITCH_COUNT,):
        raise ValueError("Pitch-completion positive weights must have 49 bins")
    if supported_pitches.shape != (PITCH_COUNT,):
        raise ValueError("Pitch-completion support mask must have 49 bins")
    mask = eligible_mask * supported_pitches.to(
        device=eligible_mask.device,
        dtype=eligible_mask.dtype,
    )
    losses = functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=class_positive_weights.to(logits.device),
        reduction="none",
    )
    return (losses * mask).sum() / mask.sum().clamp_min(1)


def completion_metrics(
    logits: Tensor,
    targets: Tensor,
    eligible_mask: Tensor,
    supported_pitches: Tensor,
    *,
    threshold: float,
) -> dict[str, int | float]:
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Pitch-completion threshold must be in (0, 1)")
    support = supported_pitches.to(
        device=eligible_mask.device,
        dtype=torch.bool,
    )
    eligible = eligible_mask > 0
    predicted = (
        torch.sigmoid(logits) >= threshold
    ) & eligible & support.unsqueeze(0)
    reference = (targets > 0) & eligible & support.unsqueeze(0)
    true_positive = int((predicted & reference).sum().cpu())
    false_positive = int((predicted & ~reference).sum().cpu())
    false_negative = int((~predicted & reference).sum().cpu())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": true_positive + false_positive,
        "references": true_positive + false_negative,
    }


def merge_completion_counts(
    values: list[dict[str, int | float]],
) -> dict[str, int | float]:
    true_positive = sum(int(value["true_positive"]) for value in values)
    false_positive = sum(int(value["false_positive"]) for value in values)
    false_negative = sum(int(value["false_negative"]) for value in values)
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "predictions": true_positive + false_positive,
        "references": true_positive + false_negative,
    }


def select_completion_candidate(
    records: list[dict[str, object]],
    *,
    minimum_precision: float = 0.75,
    minimum_recall: float = 0.10,
) -> dict[str, object] | None:
    eligible = [
        record
        for record in records
        if float(record["precision"]) >= minimum_precision
        and float(record["recall"]) >= minimum_recall
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda record: (
            float(record["f1"]),
            float(record["precision"]),
            float(record["recall"]),
            float(record["threshold"]),
            -int(record["epoch"]),
        ),
    )


def _is_excluded(onset: float, annotation: TrackAnnotation) -> bool:
    return any(
        excluded_range.start <= onset < excluded_range.end
        for excluded_range in annotation.excluded_ranges
    )
