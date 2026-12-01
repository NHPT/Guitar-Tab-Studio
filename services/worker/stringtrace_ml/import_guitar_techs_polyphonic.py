"""Import raw chord/scale assets into a held data contract, preserving every note."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import zipfile

import pretty_midi
import soundfile

from .download_guitar_techs_polyphonic import (
    ARCHIVES, RESERVE_BYTES, digests, project_path, write_json,
)
from .import_guitar_techs import STRING_BY_INSTRUMENT, estimate_alignment_offset
from .pitch_completion_v2_data import safe_zip_members, value_digest
from .schema import STANDARD_TUNING_LIST
from .technique_schema import TechniqueEvent


DATA_SEED = 20261125
MODALITIES = ("directinput", "micamp")


def raw_notes(payload: bytes) -> list[dict[str, object]]:
    midi = pretty_midi.PrettyMIDI(io.BytesIO(payload))
    notes = []
    for instrument in midi.instruments:
        string = STRING_BY_INSTRUMENT.get(instrument.name)
        if string is None or instrument.is_drum:
            raise ValueError("MIDI instrument cannot be mapped to a guitar string")
        for index, note in enumerate(instrument.notes):
            if not (
                math.isfinite(note.start) and math.isfinite(note.end)
                and 0 <= note.start < note.end and 0 <= note.pitch <= 127
            ):
                raise ValueError("MIDI has invalid raw note values")
            fret = int(note.pitch) - STANDARD_TUNING_LIST[string - 1]
            notes.append({
                "raw_onset": float(note.start), "raw_offset": float(note.end),
                "pitch": int(note.pitch), "string": string, "fret": fret,
                "source_note_index": index, "source_instrument": instrument.name,
                "position_valid": 0 <= fret <= 24,
            })
    if not notes:
        raise ValueError("MIDI contains no per-string notes")
    return sorted(notes, key=lambda event: (event["raw_onset"], event["string"], event["source_note_index"]))


def corrected_notes(
    notes: list[dict[str, object]], offset: float, duration: float,
) -> tuple[list[dict[str, object]], list[list[float]]]:
    if not math.isfinite(offset) or abs(offset) > 0.15 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Correction or duration is outside the frozen data contract")
    result, unknown = [], []
    # No clipping, merging, or deletion is allowed in the immutable raw MIDI list.
    for index, note in enumerate(notes):
        onset, end = float(note["raw_onset"]) + offset, float(note["raw_offset"]) + offset
        valid = bool(note["position_valid"]) and 0 <= onset < end <= duration
        result.append({
            "raw_event_index": index, "onset": onset, "offset": end,
            "pitch": note["pitch"], "string": note["string"], "fret": note["fret"],
            "positive_label_valid": valid,
        })
        if not valid:
            start, stop = max(0.0, onset), min(duration, end)
            if start < stop:
                unknown.append([start, stop])
    # Conflicting notes on one string are unknown for the string-state head.
    by_string: dict[int, list[dict[str, object]]] = defaultdict(list)
    for event in result:
        by_string[int(event["string"])].append(event)
    for events in by_string.values():
        for index, left in enumerate(events):
            for right in events[index + 1:]:
                if float(right["onset"]) >= float(left["offset"]):
                    break
                start = max(0.0, float(left["onset"]), float(right["onset"]))
                stop = min(duration, float(left["offset"]), float(right["offset"]))
                if start < stop:
                    unknown.append([start, stop])
    merged: list[list[float]] = []
    for start, end in sorted(unknown):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return result, merged


def content_plan(labels: dict[str, set[str]]) -> dict[str, str]:
    roles = {}
    for kind, values in sorted(labels.items()):
        ranked = sorted(values, key=lambda label: value_digest([DATA_SEED, kind, label]))
        validation_count = max(1, int(len(ranked) * 0.2 + 0.5))
        for index, label in enumerate(ranked):
            roles[f"{kind}:{label}"] = "P2-unread-gate" if index < validation_count else "P1-training-eligible"
    return roles


def write_lines(path: Path, rows: list[dict[str, object]]) -> None:
    path = project_path(path)
    temporary = project_path(path.with_name(path.name + ".writing"))
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def import_archives(archive_root: Path, output: Path, *, align: bool) -> dict[str, object]:
    archive_root, output = project_path(archive_root), project_path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Verify every archive before any annotation is used.
    archive_identities = {}
    inventories = {}
    labels: dict[str, set[str]] = defaultdict(set)
    for spec in ARCHIVES:
        path = project_path(archive_root / spec.name)
        actual = digests(path)
        if path.stat().st_size != spec.size or actual["md5"] != spec.md5:
            raise ValueError(f"Archive identity mismatch: {spec.name}")
        archive_identities[spec.name] = actual
        with zipfile.ZipFile(path) as archive:
            members = safe_zip_members(archive)
            root = spec.name.removesuffix(".zip")
            midi_members = [
                info.filename for info in members
                if info.filename.startswith(root + "/midi/midi_") and info.filename.endswith(".mid")
            ]
            inventories[spec.name] = (members, midi_members)
            for name in midi_members:
                labels[root.split("_", 1)[1]].add(Path(name).stem.removeprefix("midi_"))
    roles = content_plan(labels)
    # Freeze assignment before audio alignment, label counts, or candidate inference.
    recipe = {
        "schema_version": 1, "kind": "pitch-completion-v2-content-allocation",
        "seed": DATA_SEED, "validation_content_fraction": 0.2,
        "role_by_content": roles, "role_assignment_sha256": value_digest(roles),
        "archives": archive_identities,
        "opposite_player_recordings": "quarantined-no-training-or-selection",
        "model_metrics_observed": False,
    }
    recipe_path = project_path(output / "content-allocation.json")
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError("Content allocation differs from its existing frozen commitment")
    write_json(recipe_path, recipe)
    assets, recordings, corrections = [], [], []
    # Temporary extraction never expands a full archive and retains no audio copy.
    scratch = project_path(output / ".alignment-scratch")
    scratch.mkdir(exist_ok=True)
    role_counts: Counter[str] = Counter()
    p1_counts: Counter[str] = Counter()
    for spec in ARCHIVES:
        print(f"{spec.name}: indexing verified assets", flush=True)
        root = spec.name.removesuffix(".zip")
        player, kind = root.split("_", 1)
        members, midi_members = inventories[spec.name]
        with zipfile.ZipFile(project_path(archive_root / spec.name)) as archive:
            hashes = {}
            for info in members:
                if info.is_dir():
                    continue
                digest = hashlib.sha256()
                with archive.open(info) as stream:
                    for block in iter(lambda: stream.read(1024**2), b""):
                        digest.update(block)
                hashes[info.filename] = digest.hexdigest()
                assets.append({
                    "archive": spec.name, "member": info.filename,
                    "size_bytes": info.file_size, "sha256": digest.hexdigest(),
                })
            for midi_name in sorted(midi_members):
                label = Path(midi_name).stem.removeprefix("midi_")
                content_id = f"{kind}:{label}"
                proposed_role = roles[content_id]
                admitted_player = "P2" if proposed_role == "P2-unread-gate" else "P1"
                role = proposed_role if player == admitted_player else "quarantine-content-counterpart"
                notes = raw_notes(archive.read(midi_name))
                recording_id = f"guitar-techs:{player}:{content_id}"
                views = []
                for modality in MODALITIES:
                    audio_name = f"{root}/audio/{modality}/{modality}_{label}.wav"
                    if audio_name not in hashes:
                        raise ValueError("Recording does not have both expected audio modalities")
                    with archive.open(audio_name) as stream:
                        metadata = soundfile.info(stream)
                    views.append({
                        "member": audio_name, "modality": modality,
                        "audio_sha256": hashes[audio_name],
                        "duration": float(metadata.duration),
                        "sample_rate": int(metadata.samplerate),
                        "channels": int(metadata.channels),
                    })
                    correction = {
                        "recording_id": recording_id, "modality": modality,
                        "source_midi_sha256": hashes[midi_name],
                        "source_audio_sha256": hashes[audio_name],
                        "status": "not-admitted" if role.startswith("quarantine") else "pending",
                        "raw_timestamps_immutable": True,
                    }
                    if align and not role.startswith("quarantine"):
                        audio_info = archive.getinfo(audio_name)
                        if shutil.disk_usage(scratch).free < audio_info.file_size + RESERVE_BYTES:
                            raise RuntimeError("Insufficient disk for bounded alignment extraction")
                        audio_path = project_path(scratch / "current.wav")
                        with archive.open(audio_name) as source, audio_path.open("wb") as target:
                            shutil.copyfileobj(source, target, length=1024**2)
                        try:
                            events = [
                                TechniqueEvent(
                                    onset=float(note["raw_onset"]), offset=float(note["raw_offset"]),
                                    pitch=int(note["pitch"]), string=int(note["string"]), technique="pick",
                                ) for note in notes
                            ]
                            offset, _ = estimate_alignment_offset(audio_path, events)
                            effective, unknown = corrected_notes(notes, offset, float(metadata.duration))
                            correction.update({
                                "status": "estimated-unreviewed",
                                "offset_seconds": offset,
                                "method": "onset-strength-grid-search-v1",
                                "step_seconds": 0.005, "maximum_offset_seconds": 0.15,
                                "effective_events": effective, "unknown_string_intervals": unknown,
                                "dense_negative_labels": "disabled-until-completeness-review",
                                "manual_residual_review": "pending",
                            })
                        finally:
                            audio_path.unlink(missing_ok=True)
                    corrections.append(correction)
                recordings.append({
                    "schema_version": 1, "recording_id": recording_id, "content_id": content_id,
                    "performer_id": player, "session_id": None, "archive": spec.name,
                    "archive_sha256": archive_identities[spec.name]["sha256"],
                    "midi_member": midi_name, "midi_sha256": hashes[midi_name],
                    "raw_events": notes, "raw_events_sha256": value_digest(notes),
                    "symbolic_sequence_sha256": value_digest([
                        [note["pitch"], note["string"], note["fret"]] for note in notes
                    ]),
                    "tuning": STANDARD_TUNING_LIST, "capo": 0, "views": views,
                    "proposed_role": role, "admission": "held-until-G1-and-preregistration",
                    "provenance": {
                        "source_id": "guitar-techs-zenodo-14963133", "license": "CC-BY-4.0",
                        "event_normalization": "none-preserve-all-per-string-midi-notes",
                        "annotation_completeness": "unreviewed",
                        "negative_labels": "unknown-not-silence",
                    },
                })
                role_counts[role] += 1
                if player == "P1":
                    p1_counts["raw_notes"] += len(notes)
                    p1_counts["invalid_positions"] += sum(not note["position_valid"] for note in notes)
            print(f"{spec.name}: raw MIDI and all asset SHA-256 values indexed", flush=True)
    # Check every admitted content and every exact audio / annotation identity.
    role_by_identity: dict[str, set[str]] = defaultdict(set)
    for recording in recordings:
        role = str(recording["proposed_role"])
        if role.startswith("quarantine"):
            continue
        for identity in (
            "content:" + str(recording["content_id"]),
            "midi:" + str(recording["midi_sha256"]),
            "symbolic:" + str(recording["symbolic_sequence_sha256"]),
            *("audio:" + str(view["audio_sha256"]) for view in recording["views"]),
        ):
            role_by_identity[identity].add(role)
    conflicts = sum(len(values) > 1 for values in role_by_identity.values())
    write_lines(output / "asset-index.jsonl", assets)
    write_lines(output / "raw-recordings.jsonl", recordings)
    write_lines(output / "alignment-corrections.jsonl", corrections)
    report = {
        "schema_version": 1, "kind": "pitch-completion-v2-polyphonic-data-acquisition",
        "source_url": "https://zenodo.org/records/14963133", "license": "CC-BY-4.0",
        "archives": [{"name": spec.name, "size_bytes": spec.size, "published_md5": spec.md5,
                      "local_sha256": archive_identities[spec.name]["sha256"]} for spec in ARCHIVES],
        "recordings": len(recordings), "audio_views": 2 * len(recordings),
        "role_recordings": dict(role_counts), "P1_structural_notes": dict(p1_counts),
        "content_assignment_sha256": recipe["role_assignment_sha256"],
        "content_recording_audio_annotation_cross_role_conflicts": conflicts,
        "performer_independent_P2": False, "session_independence": "unverified",
        "raw_timestamps_preserved": True, "all_assets_sha256_indexed": True,
        "P2_quality_metrics_observed": False, "model_metrics_observed": False,
        "alignment_estimated_pairs": sum(row["status"] == "estimated-unreviewed" for row in corrections),
        "manual_alignment_review": "pending", "annotation_completeness_review": "pending",
        "archive_and_ingestion_gate_passed": conflicts == 0,
        "G1_passed": False, "CPU_training_permitted": False, "GPU_training_permitted": False,
        "outputs": {
            name: digests(output / name)["sha256"]
            for name in ("content-allocation.json", "asset-index.jsonl", "raw-recordings.jsonl", "alignment-corrections.jsonl")
        },
    }
    write_json(output / "data-acquisition-audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--align", action="store_true")
    args = parser.parse_args()
    report = import_archives(args.archive_root, args.output, align=args.align)
    print(json.dumps({key: report[key] for key in (
        "recordings", "audio_views", "role_recordings", "archive_and_ingestion_gate_passed", "G1_passed",
    )}))


if __name__ == "__main__":
    main()
