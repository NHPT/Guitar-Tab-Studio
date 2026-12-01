"""Prepare frozen P1-only listening samples; never manufacture human review."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import soundfile

from .download_guitar_techs_polyphonic import RESERVE_BYTES, digests, project_path, write_json
from .pitch_completion_v2_data import value_digest


RECIPE = {
    "schema_version": 1,
    "kind": "pitch-completion-v2-P1-alignment-review-recipe",
    "eligible_role": "P1-training-eligible",
    "modalities": ["directinput", "micamp"],
    "onset_group_quantiles": [0.1, 0.5, 0.9],
    "context_before_seconds": 0.4,
    "context_after_seconds": 0.8,
    "P2_quality_metrics_observed": False,
    "automatic_estimate_is_manual_truth": False,
}


def sample_onsets(notes: list[dict[str, object]]) -> list[float]:
    onsets = sorted({float(note["raw_onset"]) for note in notes})
    if not onsets:
        raise ValueError("Review samples require raw onset groups")
    indices = {int((len(onsets) - 1) * fraction + 0.5) for fraction in (0.1, 0.5, 0.9)}
    return [onsets[index] for index in sorted(indices)]


def write_waveform(path: Path, audio: np.ndarray, rate: int, raw: float, effective: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    edges = np.linspace(0, len(mono), min(900, len(mono)) + 1, dtype=int)
    envelope = np.asarray([
        np.max(np.abs(mono[left:right])) if right > left else 0
        for left, right in zip(edges[:-1], edges[1:], strict=True)
    ])
    times = edges[:-1] / rate
    figure, axes = plt.subplots(figsize=(6, 2), dpi=110)
    axes.fill_between(times, -envelope, envelope, color="#526a70", alpha=0.75)
    axes.axvline(raw, color="#999999", linewidth=1, linestyle="--", label="Raw MIDI")
    axes.axvline(effective, color="#bc4737", linewidth=1.4, label="Estimated alignment")
    axes.set_xlabel("Seconds within clip")
    axes.set_ylabel("Amplitude")
    axes.set_xlim(0, len(mono) / rate)
    axes.legend(loc="upper right", frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(project_path(path))
    plt.close(figure)


def prepare_review(contract: Path, archives: Path, output: Path) -> dict[str, object]:
    contract, archives, output = map(project_path, (contract, archives, output))
    report_path = project_path(contract / "data-acquisition-audit.json")
    acquisition = json.loads(report_path.read_text())
    for name in ("raw-recordings.jsonl", "alignment-corrections.jsonl"):
        if digests(contract / name)["sha256"] != acquisition["outputs"][name]:
            raise ValueError("Contract differs from the acquisition commitment")
    recordings = [
        row for line in (contract / "raw-recordings.jsonl").read_text().splitlines()
        if (row := json.loads(line))["proposed_role"] == "P1-training-eligible"
    ]
    recording_ids = {row["recording_id"] for row in recordings}
    corrections = {
        (row["recording_id"], row["modality"]): row
        for line in (contract / "alignment-corrections.jsonl").read_text().splitlines()
        if (row := json.loads(line))["recording_id"] in recording_ids
    }
    output.mkdir(parents=True, exist_ok=True)
    recipe = {
        **RECIPE,
        "source_contract_sha256": digests(report_path)["sha256"],
        "raw_index_sha256": acquisition["outputs"]["raw-recordings.jsonl"],
        "correction_index_sha256": acquisition["outputs"]["alignment-corrections.jsonl"],
        "training_recordings": len(recordings),
    }
    recipe_path = project_path(output / "review-recipe.json")
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError("Existing frozen review recipe cannot be replaced")
    if (output / "manual-review.csv").exists():
        raise ValueError("Existing manual review must not be overwritten")
    write_json(recipe_path, recipe)
    samples = []
    verified_archives: dict[str, str] = {}
    for recording in sorted(recordings, key=lambda row: str(row["recording_id"])):
        archive_path = project_path(archives / str(recording["archive"]))
        archive_name = str(recording["archive"])
        if archive_name not in verified_archives:
            verified_archives[archive_name] = digests(archive_path)["sha256"]
        if verified_archives[archive_name] != recording["archive_sha256"]:
            raise ValueError("Review audio archive identity mismatch")
        with zipfile.ZipFile(archive_path) as archive:
            for view in recording["views"]:
                correction = corrections[(recording["recording_id"], view["modality"])]
                if correction["status"] != "estimated-unreviewed":
                    raise ValueError("Every sampled P1 pair needs an estimated correction")
                audio_size = archive.getinfo(view["member"]).file_size
                if shutil.disk_usage(output).free < audio_size + RESERVE_BYTES:
                    raise RuntimeError("Insufficient disk reserve for bounded P1 review")
                # One WAV in memory, no complete archive extraction or retained copy.
                payload = archive.read(view["member"])
                with soundfile.SoundFile(io.BytesIO(payload)) as source:
                    for raw_onset in sample_onsets(recording["raw_events"]):
                        effective_onset = raw_onset + correction["offset_seconds"]
                        start_frame = max(0, int((effective_onset - 0.4) * source.samplerate))
                        end_frame = min(len(source), int((effective_onset + 0.8) * source.samplerate))
                        if start_frame >= end_frame:
                            raise ValueError("Review onset is outside the audio view")
                        source.seek(start_frame)
                        audio = source.read(end_frame - start_frame, dtype="float32", always_2d=True)
                        sample_id = value_digest([
                            recording["recording_id"], view["modality"], raw_onset,
                        ])[:20]
                        clip = project_path(output / f"{sample_id}.wav")
                        wave = project_path(output / f"{sample_id}.png")
                        soundfile.write(clip, audio, source.samplerate, subtype="PCM_16")
                        clip_start = start_frame / source.samplerate
                        write_waveform(
                            wave, audio, source.samplerate,
                            raw_onset - clip_start, effective_onset - clip_start,
                        )
                        samples.append({
                            "sample_id": sample_id,
                            "recording_id": recording["recording_id"], "modality": view["modality"],
                            "content_type": str(recording["content_id"]).partition(":")[0],
                            "raw_onset_seconds": raw_onset,
                            "estimated_onset_seconds": effective_onset,
                            "clip_start_seconds": clip_start,
                            "clip_file": clip.name, "waveform_file": wave.name,
                            "clip_sha256": digests(clip)["sha256"],
                            "waveform_sha256": digests(wave)["sha256"],
                            "source_audio_sha256": view["audio_sha256"],
                            "reviewed_audio_onset_seconds": "",
                            "reviewer": "", "decision": "", "notes": "",
                        })
    if not samples:
        raise ValueError("No eligible P1 review samples")
    with project_path(output / "manual-review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    result = {
        "kind": "pitch-completion-v2-P1-alignment-review-materials",
        "recordings": len(recordings), "audio_pairs": len(corrections), "samples": len(samples),
        "recipe_sha256": digests(recipe_path)["sha256"],
        "blank_review_sha256": digests(output / "manual-review.csv")["sha256"],
        "manual_review_complete": False, "annotation_completeness_review": "pending",
        "G1_passed": False, "P2_quality_metrics_observed": False,
    }
    write_json(output / "review-materials-audit.json", result)
    instructions = (
        "# P1 时间对齐复核材料\n\n"
        "本目录只包含 P1 训练候选录音。每个录音的两种音频视图各取前、中、后"
        "三个位置；短录音不足三个独立起音时保留所有可用位置。\n\n"
        "CSV 每行对应同名 WAV 和 PNG。灰线是原始 MIDI 起音，红线是自动估计"
        "修正后的起音；红线不是人工真值。原始 manual-review.csv 是固定底稿，"
        "保持不动，在 manual-review.completed.csv 副本填写人工结果。听取 WAV 并查看波形后，在"
        " `reviewed_audio_onset_seconds` 填写完整源录音中的真实起音秒数"
        "（片段内秒数需加 `clip_start_seconds`），并填写 reviewer、decision 和 notes。\n\n"
        "不能确定的音头应明确标为无法判定；不得复制 estimated 值冒充复核结果。"
        "完成后才可以计算绝对残差的中位数与 95 分位数。\n\n"
        "这些短片段只能复核抽样起音残差，不能证明整段音频标注完整。"
        "完整性仍需检查整段录音中的漏标、误标、重复拨弦和逐弦位置。"
        "P2 复核记录需由隔离审核流程持有，本材料没有读取或展示 P2 质量。\n"
    )
    project_path(output / "README.md").write_text(instructions, encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_review(args.contract, args.archives, args.output)))


if __name__ == "__main__":
    main()
