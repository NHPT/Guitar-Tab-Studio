"""Random-initialized guitar encoder and masked v2 supervision; no old weights."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from .download_guitar_techs_polyphonic import PROJECT_ROOT, project_path, digests
from .pitch_completion_v2_inputs import excluded


def audio_features(window: np.ndarray, recipe: dict) -> np.ndarray:
    """CPU complex transforms; GPU only receives real tensors."""
    amplitude = max(.001, float(np.sqrt(np.mean(window.astype(np.float64) ** 2))))
    window = np.asarray(window / amplitude, dtype=np.float32)
    channels = []
    hop, bins = recipe["hop"], recipe["frequency_bins"]
    for nfft in recipe["n_fft"]:
        padded = np.pad(window, (nfft // 2, nfft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::hop]
        hann = np.hanning(nfft + 1)[:-1].astype(np.float32)
        spectrum = np.fft.rfft(frames * hann, axis=1).T
        magnitude = np.log1p(np.abs(spectrum) / (nfft / 2) * recipe["magnitude_scale"])
        phase = np.zeros_like(magnitude)
        carrier = np.exp(-2j * np.pi * np.arange(spectrum.shape[0]) * hop / nfft)
        phase[:, 1:] = np.angle(spectrum[:, 1:] * spectrum[:, :-1].conj() * carrier[:, None]) / np.pi
        location = np.linspace(0, spectrum.shape[0] - 1, bins)
        lo, hi = np.floor(location).astype(int), np.ceil(location).astype(int)
        mix = (location - lo)[:, None]
        for values in (magnitude, phase):
            channels.append(values[lo] * (1 - mix) + values[hi] * mix)
    result = np.stack(channels).astype(np.float16)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite audio features")
    return result


def dense_targets(track: dict, onset: float, times: np.ndarray, recipe: dict) -> dict[str, torch.Tensor]:
    absolute = times + onset - recipe["pre_onset_seconds"]
    valid_time = (absolute >= 0) & (absolute < track["duration"])
    for interval in track.get("excluded_ranges", []):
        start, end = (interval["start"], interval["end"]) if isinstance(interval, dict) else interval
        valid_time &= ~((absolute >= start) & (absolute < end))
    count, steps = recipe["pitch_max"] - recipe["pitch_min"] + 1, len(times)
    pitch, attack = np.zeros((steps, count), np.float32), np.zeros((steps, count), np.float32)
    complete = track["label_policy"] == "complete"
    pitch_mask = np.broadcast_to(valid_time[:, None], (steps, count)).copy() if complete else np.zeros((steps, count), bool)
    attack_mask = pitch_mask.copy()
    fret = np.zeros((steps, 6), np.int64)
    fret_mask = np.broadcast_to(valid_time[:, None], (steps, 6)).copy() if complete else np.zeros((steps, 6), bool)
    string_counts = np.zeros((steps, 6), np.int16)
    step = float(times[1] - times[0]) if len(times) > 1 else recipe["hop"] / recipe["sample_rate"] * 8
    for event in track["events"]:
        if not event.get("positive_label_valid", True) or excluded(event["onset"], track.get("excluded_ranges", [])):
            continue
        p, string, position = event["pitch"] - recipe["pitch_min"], event["string"] - 1, event["fret"]
        if not (0 <= p < count and 0 <= string < 6 and 0 <= position <= 24):
            continue
        active = (absolute >= event["onset"]) & (absolute < event["offset"]) & valid_time
        # Repeated attacks remain separate; onset tolerance follows output frame spacing.
        on = (np.abs(absolute - event["onset"]) <= step / 2 + 1e-8) & valid_time
        pitch[active, p] = 1
        attack[on, p] = 1
        if not complete:
            pitch_mask[active, p] = True
            attack_mask[on, p] = True
        string_counts[active, string] += 1
        fret[active, string] = position + 1
        fret_mask[active, string] = True
    fret_mask[string_counts > 1] = False
    for start, end in track.get("unknown_string_intervals", []):
        unknown = (absolute >= start) & (absolute < end)
        fret_mask[unknown, :] = False
        # The importer conservatively combines invalid-position and collision intervals.
        pitch_mask[unknown, :] = False
        attack_mask[unknown, :] = False
    return {
        "dense_pitch": torch.from_numpy(pitch), "dense_onset": torch.from_numpy(attack),
        "pitch_mask": torch.from_numpy(pitch_mask), "onset_mask": torch.from_numpy(attack_mask),
        "fret": torch.from_numpy(fret), "fret_mask": torch.from_numpy(fret_mask),
    }


class V2Dataset:
    def __init__(self, tracks: list[dict], examples: list[dict], recipe: dict, run: Path, diagnostic_ids: list[int]):
        self.tracks = {t["track_id"]: t for t in tracks}
        self.examples, self.recipe, self.run = examples, recipe, project_path(run)
        self.diagnostic = set(diagnostic_ids)
        self.audio_cache, self.feature_cache = OrderedDict(), OrderedDict()
        self.audio_bytes = self.feature_bytes = 0
        self.verified: set[str] = set()
        self.cache_budget = recipe["resources"]["feature_cache_mib"] * 1024**2
        self.audio_budget = recipe["resources"]["audio_cache_mib"] * 1024**2
        self.feature_directory = project_path(run / "diagnostic-features")
        self.feature_directory.mkdir(parents=True, exist_ok=True)
        self.input_frames = int(round(recipe["window_seconds"] * recipe["sample_rate"])) // recipe["hop"] + 1
        # Temporal stride is 4 in stem, 2 in stage three; all kernels use SAME padding.
        self.output_frames = math.ceil(math.ceil(self.input_frames / 4) / 2)
        self.times = np.arange(self.output_frames, dtype=np.float64) * recipe["hop"] / recipe["sample_rate"] * 8
        expected_store = len(self.diagnostic) * 6 * recipe["frequency_bins"] * self.input_frames * 2
        if expected_store > recipe["resources"]["diagnostic_feature_store_mib"] * 1024**2:
            raise ValueError("Diagnostic features exceed their frozen storage budget")

    def audio(self, track: dict) -> np.ndarray:
        key = track["track_id"]
        if key in self.audio_cache:
            self.audio_cache.move_to_end(key)
            return self.audio_cache[key]
        path = project_path(PROJECT_ROOT / track["audio"])
        if key not in self.verified:
            if digests(path)["sha256"] != track["audio_sha256"]:
                raise ValueError("Frozen training audio changed")
            if track["candidate_cache"]:
                candidate = project_path(PROJECT_ROOT / track["candidate_cache"])
                if digests(candidate)["sha256"] != track["candidate_sha256"]:
                    raise ValueError("Frozen base candidates changed")
            self.verified.add(key)
        values, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = values.mean(axis=1)
        if rate != self.recipe["sample_rate"]:
            divisor = math.gcd(rate, self.recipe["sample_rate"])
            mono = resample_poly(mono, self.recipe["sample_rate"] // divisor, rate // divisor).astype(np.float32)
        if mono.nbytes <= self.audio_budget:
            while self.audio_cache and self.audio_bytes + mono.nbytes > self.audio_budget:
                _, removed = self.audio_cache.popitem(last=False)
                self.audio_bytes -= removed.nbytes
            self.audio_cache[key] = mono
            self.audio_bytes += mono.nbytes
        return mono

    def features(self, index: int, track: dict) -> np.ndarray:
        if index in self.feature_cache:
            self.feature_cache.move_to_end(index)
            return self.feature_cache[index]
        # Audio and candidate identities are checked even when a feature file exists.
        audio = self.audio(track)
        path = project_path(self.feature_directory / f"{index:08d}.npy")
        if index in self.diagnostic and path.exists():
            feature = np.load(path, allow_pickle=False)
            if feature.shape != (6, self.recipe["frequency_bins"], self.input_frames) or feature.dtype != np.float16 or not np.isfinite(feature).all():
                raise ValueError("Invalid diagnostic feature storage")
        else:
            size = int(round(self.recipe["window_seconds"] * self.recipe["sample_rate"]))
            start = int(round((self.examples[index]["onset"] - self.recipe["pre_onset_seconds"]) * self.recipe["sample_rate"]))
            window = np.zeros(size, dtype=np.float32)
            left, right = max(0, start), min(len(audio), start + size)
            if right > left:
                window[left - start:right - start] = audio[left:right]
            feature = audio_features(window, self.recipe)
            if index in self.diagnostic:
                if shutil.disk_usage(self.run).free < feature.nbytes + 1024**3:
                    raise RuntimeError("Diagnostic features would violate the free-space reserve")
                with path.with_suffix(".npy.writing").open("wb") as stream:
                    np.save(stream, feature, allow_pickle=False)
                path.with_suffix(".npy.writing").replace(path)
        while self.feature_cache and self.feature_bytes + feature.nbytes > self.cache_budget:
            _, removed = self.feature_cache.popitem(last=False)
            self.feature_bytes -= removed.nbytes
        self.feature_cache[index] = feature
        self.feature_bytes += feature.nbytes
        return feature

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        track = self.tracks[example["track_id"]]
        mask, target = torch.zeros(49), torch.zeros(49)
        for pitch in example["candidate_pitches"]:
            if 40 <= pitch <= 88:
                mask[pitch - 40] = 1
        for pitch in example["target_pitches"]:
            target[pitch - 40] = 1
        return {
            "features": torch.from_numpy(self.features(index, track).astype(np.float32)),
            "candidate_mask": mask, "target": target,
            "cardinality": torch.tensor(int(target.sum().item()), dtype=torch.long),
            "completion_weight": torch.tensor(float(example["completion_supervised"])),
            **dense_targets(track, example["onset"], self.times, self.recipe),
        }

    def batch(self, indexes: list[int], device: str) -> dict[str, torch.Tensor]:
        items = [self[index] for index in indexes]
        return {key: torch.stack([i[key] for i in items]).to(device) for key in items[0]}


class SeparableStage(nn.Module):
    def __init__(self, incoming: int, outgoing: int, stride: list[int], dilation: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(incoming, incoming, 3, stride=tuple(stride), padding=(1, dilation),
                      dilation=(1, dilation), groups=incoming, bias=False),
            nn.GroupNorm(1, incoming), nn.GELU(),
            nn.Conv2d(incoming, outgoing, 1, bias=False), nn.GroupNorm(1, outgoing), nn.GELU(),
        )
        self.skip = nn.Conv2d(incoming, outgoing, 1, stride=tuple(stride), bias=False)

    def forward(self, values):
        return self.main(values) + self.skip(values)


class QueryLayer(nn.Module):
    def __init__(self, dimension: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dimension), nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, heads, batch_first=True, dropout=0)
        self.ff = nn.Sequential(nn.Linear(dimension, dimension * 2), nn.GELU(), nn.Linear(dimension * 2, dimension))

    def forward(self, query, context):
        normalized = self.norm1(query)
        attended, _ = self.attention(normalized, context, context, need_weights=False)
        query = query + attended
        return query + self.ff(self.norm2(query))


class V2Model(nn.Module):
    def __init__(self, recipe: dict, *, reduced: bool):
        super().__init__()
        encoder = recipe["encoder"]
        widths = encoder["cpu_channels"] if reduced else encoder["full_channels"]
        dimension = encoder["cpu_dimension"] if reduced else encoder["full_dimension"]
        self.stem = nn.Sequential(
            nn.Conv2d(6, widths[0], 3, stride=tuple(encoder["stem_stride"]), padding=1, bias=False),
            nn.GroupNorm(1, widths[0]), nn.GELU(),
        )
        stages, previous = [], widths[0]
        frequency = math.ceil(recipe["frequency_bins"] / encoder["stem_stride"][0])
        for width, stride, dilation in zip(widths, encoder["stage_strides"], encoder["stage_dilations"]):
            stages.append(SeparableStage(previous, width, stride, dilation))
            frequency = math.ceil(frequency / stride[0])
            previous = width
        self.stages = nn.Sequential(*stages)
        self.project = nn.Sequential(nn.Linear(previous * frequency, dimension), nn.LayerNorm(dimension), nn.GELU())
        self.pitch = nn.Linear(dimension, 49)
        self.onset = nn.Linear(dimension, 49)
        self.fret = nn.Linear(dimension, 6 * 26)
        self.condition = nn.Linear(49 + 3, dimension)
        self.queries = nn.Parameter(torch.randn(49, dimension) * .02)
        self.layers = nn.ModuleList([QueryLayer(dimension, encoder["attention_heads"]) for _ in range(encoder["attention_layers"])])
        self.absent = nn.Linear(dimension, 1)
        self.cardinality = nn.Linear(dimension, 7)
        self.register_buffer("frame_seconds", torch.tensor(recipe["hop"] / recipe["sample_rate"] * 8))
        self.pre_onset, self.context_bounds = recipe["pre_onset_seconds"], encoder["context_seconds"]
        # Bound by the frozen 2.56s geometry; no tensor-to-Python synchronization in forward.
        nframes = math.ceil(math.ceil((int(round(recipe["window_seconds"] * recipe["sample_rate"])) // recipe["hop"] + 1) / 4) / 2)
        frame_step = recipe["hop"] / recipe["sample_rate"] * 8
        selected = [i for i in range(nframes) if self.context_bounds[0] <= i * frame_step - self.pre_onset <= self.context_bounds[1]]
        self.context_start, self.context_stop = min(selected), max(selected) + 1
        relative = torch.arange(nframes) * frame_step - self.pre_onset
        self.register_buffer("relative_time", torch.stack((relative, torch.sin(relative * math.pi), torch.cos(relative * math.pi)), dim=-1))
        if sum(p.numel() for p in self.parameters()) > encoder["maximum_parameters"]:
            raise ValueError("Encoder exceeds frozen parameter budget")

    def forward(self, features, candidate_mask):
        encoded = self.stages(self.stem(features))
        # Frequency is flattened into learned projection, never averaged.
        batch, channels, frequency, steps = encoded.shape
        encoded = self.project(encoded.permute(0, 3, 1, 2).reshape(batch, steps, channels * frequency))
        relative = self.relative_time[:steps].unsqueeze(0).expand(batch, -1, -1)
        conditioning = self.condition(torch.cat((candidate_mask[:, None, :].expand(-1, steps, -1), relative), dim=-1))
        context = (encoded + conditioning)[:, self.context_start:self.context_stop]
        query = self.queries.unsqueeze(0).expand(batch, -1, -1)
        for layer in self.layers:
            query = layer(query, context)
        return {
            "pitch": self.pitch(encoded), "onset": self.onset(encoded),
            "fret": self.fret(encoded).reshape(batch, steps, 6, 26),
            "completion": self.absent(query).squeeze(-1),
            "cardinality": self.cardinality(context.mean(dim=1)),
        }


def masked_mean(values, mask):
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1)


def v2_loss(output: dict, batch: dict, recipe: dict) -> tuple[torch.Tensor, dict]:
    weights = recipe["loss"]
    pitch = masked_mean(F.binary_cross_entropy_with_logits(output["pitch"], batch["dense_pitch"], reduction="none"), batch["pitch_mask"])
    attack_bce = F.binary_cross_entropy_with_logits(output["onset"], batch["dense_onset"], reduction="none")
    attack_prob = output["onset"].sigmoid()
    correct_prob = attack_prob * batch["dense_onset"] + (1 - attack_prob) * (1 - batch["dense_onset"])
    attack = masked_mean(attack_bce * (1 - correct_prob).pow(weights["onset_focal_gamma"]), batch["onset_mask"])
    fret_ce = F.cross_entropy(output["fret"].reshape(-1, 26), batch["fret"].reshape(-1), reduction="none").reshape_as(batch["fret"])
    fret = masked_mean(fret_ce, batch["fret_mask"])
    target, prob = batch["target"], output["completion"].sigmoid()
    bce = F.binary_cross_entropy_with_logits(output["completion"], target, reduction="none")
    factor = target * (1 - prob).pow(weights["completion_positive_gamma"]) + (1 - target) * prob.pow(weights["completion_negative_gamma"])
    completion = masked_mean(bce * factor, (1 - batch["candidate_mask"]) * batch["completion_weight"][:, None])
    cardinality = masked_mean(F.cross_entropy(output["cardinality"], batch["cardinality"], reduction="none"), batch["completion_weight"])
    parts = {"pitch": pitch, "onset": attack, "fret": fret, "completion": completion, "cardinality": cardinality}
    return sum(parts[k] * weights[k] for k in parts), parts


def decode_masks(output: dict, candidate_mask: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    cardinality_prob = output["cardinality"].softmax(dim=-1)
    count = cardinality_prob.argmax(dim=-1)
    joint = output["completion"].sigmoid() * (1 - cardinality_prob[:, 0:1])
    joint = joint.masked_fill(candidate_mask.bool(), -1)
    order = joint.argsort(dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(49, device=order.device).expand_as(order))
    added = (ranks < count[:, None]) & (joint >= threshold) & ~candidate_mask.bool()
    return added, joint


def append_supplements(base: list[dict], indexes: list[int], pitches: list[int], probabilities: dict[int, float]) -> list[dict]:
    """Append new pitches at an existing onset, retaining exact original dicts."""
    original = [base[i] for i in indexes]
    if not original:
        raise ValueError("A supplemental event requires an existing candidate group")
    onset = original[0]["onset"]
    present = {e["pitch"] for e in original}
    duration = float(np.median([e["offset"] - e["onset"] for e in original]))
    if len(pitches) != len(set(pitches)) or any(p in present or not 40 <= p <= 88 for p in pitches):
        raise ValueError("Supplemental pitches duplicate base pitches or are out of range")
    additions = [{"onset": onset, "offset": onset + duration, "pitch": p, "confidence": probabilities[p]} for p in pitches]
    return list(base) + additions
