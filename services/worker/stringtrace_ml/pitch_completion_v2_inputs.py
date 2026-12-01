"""Prepare and freeze allowed v2 inputs before importing a model."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import zipfile

from .download_guitar_techs_polyphonic import ARCHIVES, PROJECT_ROOT, digests, project_path, write_json
from .pitch_completion_v2_data import (
    Components, cross_pool_audit, eligible_starting_pool, joint_development_rows,
    lineage_tokens, safe_zip_members, value_digest,
)
from .pitch_completion_v2_preflight import alignment_contract_audit


DEFAULT_RUN = Path("apps/api/data/training/pitch-completion-v2-run")
RECIPE = Path("configs/pitch-completion-v2-training.json")
FORMAL = Path("apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl")
ADDITIONS = Path("apps/api/data/training/guitar-techs-polyphonic-v2")


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in project_path(path).read_text().splitlines() if line.strip()]


def write_lines(path: Path, rows: list[dict]) -> None:
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def group_indexes(events: list[dict], tolerance: float, *, distinct_strings: bool = False) -> list[list[int]]:
    groups: list[list[int]] = []
    for index in sorted(range(len(events)), key=lambda i: events[i]["onset"]):
        if not groups:
            groups.append([index])
            continue
        group = groups[-1]
        duplicate = distinct_strings and events[index]["string"] in {events[i]["string"] for i in group}
        if events[index]["onset"] - events[group[0]]["onset"] > tolerance or duplicate:
            groups.append([index])
        else:
            group.append(index)
    return groups


def excluded(onset: float, ranges: list) -> bool:
    return any(
        (r["start"] <= onset < r["end"] if isinstance(r, dict) else r[0] <= onset < r[1])
        for r in ranges
    )


def existing_examples(row: dict, candidates: list[dict], recipe: dict) -> list[dict]:
    """Reference attacks map to their nearest fixed group; no candidates mutate."""
    ranges = row.get("excluded_ranges", [])
    references = [e for e in row["events"] if not excluded(e["onset"], ranges)]
    valid_indexes = [i for i, e in enumerate(candidates) if not excluded(e["onset"], ranges)]
    eligible = [candidates[i] for i in valid_indexes]
    groups = group_indexes(eligible, recipe["candidate_group_tolerance"])
    group_onsets = [eligible[g[0]]["onset"] for g in groups]
    assigned: list[list[dict]] = [[] for _ in groups]
    for indexes in group_indexes(references, recipe["candidate_group_tolerance"], distinct_strings=True):
        onset = references[indexes[0]]["onset"]
        insertion = bisect_left(group_onsets, onset)
        nearby = [i for i in (insertion - 1, insertion) if 0 <= i < len(groups)]
        if nearby:
            nearest = min(nearby, key=lambda i: (abs(group_onsets[i] - onset), i))
            if abs(group_onsets[nearest] - onset) <= recipe["reference_match_tolerance"]:
                assigned[nearest].extend(references[i] for i in indexes)
    complete = row["provenance"]["dataset"] in ("GuitarSet", "stringtrace-symbolic-synthetic")
    result = []
    for group, reference in zip(groups, assigned):
        pitches = {int(eligible[i]["pitch"]) for i in group}
        reference_pitches = {row["tuning"][e["string"] - 1] + e["fret"] for e in reference}
        targets = reference_pitches - pitches
        collision = len({e["string"] for e in reference}) != len(reference)
        in_range = all(recipe["pitch_min"] <= p <= recipe["pitch_max"] for p in reference_pitches)
        supervised = (complete or bool(reference)) and in_range and len(targets) <= 6 and not collision
        result.append({
            "track_id": row["track_id"], "source": row["provenance"]["dataset"],
            "onset": float(eligible[group[0]]["onset"]),
            "candidate_indexes": [valid_indexes[i] for i in group],
            "candidate_pitches": sorted(pitches),
            "candidate_duration": sorted(eligible[i]["offset"] - eligible[i]["onset"] for i in group)[len(group) // 2]
                if len(group) % 2 else sum(sorted(eligible[i]["offset"] - eligible[i]["onset"] for i in group)[len(group)//2-1:len(group)//2+1]) / 2,
            "target_pitches": sorted(targets) if in_range and len(targets) <= 6 else [],
            "completion_supervised": supervised,
            "auxiliary_only": False,
            "mask_reason": "reference-string-collision" if collision else (
                "unknown-label-region" if not complete and not reference else (
                    "out-of-range-or-cardinality" if not in_range or len(targets) > 6 else None
                )
            ),
        })
    return result


def component_partition(rows: list[dict], seed: int) -> tuple[dict[str, str], dict]:
    components = Components(list(range(len(rows))))
    owners: dict[str, int] = {}
    missing = Counter()
    tokens_by_row = []
    for index, row in enumerate(rows):
        tokens, present = lineage_tokens(row)
        tokens_by_row.append(tokens)
        if row["provenance"]["dataset"] != "stringtrace-symbolic-synthetic" and "session" not in present:
            missing["unknown_session_records"] += 1
        for token in sorted(tokens):
            if token in owners:
                components.join(index, owners[token])
            else:
                owners[token] = index
    grouped = defaultdict(list)
    for index in range(len(rows)):
        grouped[components.root(index)].append(index)
    identities = {root: value_digest(sorted(rows[i]["track_id"] for i in indexes)) for root, indexes in grouped.items()}
    ranked = sorted(grouped, key=lambda r: value_digest([seed, identities[r]]))
    selection = set(ranked[:max(1, int(len(ranked) * .2 + .5))])
    roles = {row["track_id"]: ("internal" if components.root(i) in selection else "train") for i, row in enumerate(rows)}
    role_tokens = {role: set().union(*(tokens_by_row[i] for i, row in enumerate(rows) if roles[row["track_id"]] == role))
                   for role in ("train", "internal")}
    overlap = role_tokens["train"] & role_tokens["internal"]
    gs = [r for r in rows if r["provenance"]["dataset"] == "GuitarSet"]
    if overlap or not gs or sum(roles[r["track_id"]] == "train" for r in gs) / len(gs) < .70:
        raise ValueError("Frozen split has overlapping identities or insufficient GuitarSet training")
    if set(roles.values()) != {"train", "internal"}:
        raise ValueError("Split must contain training and internal records")
    return roles, {
        "seed": seed, "components": len(grouped), "selection_components": len(selection),
        "selected_component_sha256": value_digest(sorted(identities[r] for r in selection)),
        "component_membership_sha256": value_digest(sorted(identities.values())),
        "source_records": {role: dict(Counter(r["provenance"]["dataset"] for r in rows if roles[r["track_id"]] == role))
                           for role in ("train", "internal")},
        "cross_role_lineage_tokens": len(overlap),
        **dict(missing),
        "sessions_fabricated": False,
        "fresh_validation_claimed": False,
        "session_independence_proven": False,
        "research_partition_admitted": True,
        "frozen": True,
    }


def cache_path(audio: Path, directory: Path, frontend: dict) -> Path:
    info = audio.stat()
    identity = json.dumps({"version": 1, "size": info.st_size, "mtime_ns": info.st_mtime_ns,
                           "name": audio.name, **frontend}, sort_keys=True)
    return project_path(directory / (hashlib.sha256(identity.encode()).hexdigest() + ".json"))


def prepare(run: Path = DEFAULT_RUN) -> dict:
    """No model import, no P2 audio member reads, no replacement of a frozen run."""
    run = project_path(run)
    if (run / "commitment.json").exists():
        raise FileExistsError("Inputs are already frozen; use the existing run")
    recipe_path, manifest = project_path(RECIPE), project_path(FORMAL)
    recipe = json.loads(recipe_path.read_text())
    rows, old_boundary = eligible_starting_pool(manifest)
    root = project_path(ADDITIONS)
    raw_path, correction_path = root / "contract/raw-recordings.jsonl", root / "contract/alignment-corrections.jsonl"
    recordings, corrections = read_lines(raw_path), read_lines(correction_path)
    acquisition = json.loads((root / "contract/data-acquisition-audit.json").read_text())
    for name, path in (("raw-recordings.jsonl", raw_path), ("alignment-corrections.jsonl", correction_path)):
        if digests(path)["sha256"] != acquisition["outputs"][name]:
            raise ValueError("Acquisition contract changed")
    cross = cross_pool_audit(rows, recordings)
    alignment = alignment_contract_audit(recordings, corrections)
    source = json.loads((root / "gate-evidence/training-source-ancestor-audio-verification.json").read_text())
    if not cross["identity_gate_passed"] or not alignment["deterministic_correction_contract_passed"]:
        raise ValueError("Source identity or alignment contract fails")
    if source["unresolved_derivative_source_audio"] != 0 or source["old_partition"] != old_boundary:
        raise ValueError("Training ancestor identity was not verified for the current pool")
    archive_identity = {}
    for spec in ARCHIVES:
        path = project_path(root / "archives" / spec.name)
        observed = digests(path)
        if path.stat().st_size != spec.size or observed["md5"] != spec.md5:
            raise ValueError("Official archive identity differs")
        recorded = next(a for a in acquisition["archives"] if a["name"] == spec.name)
        if observed["sha256"] != recorded["local_sha256"]:
            raise ValueError("Archive SHA-256 differs from import contract")
        archive_identity[spec.name] = observed["sha256"]
    joint = joint_development_rows(rows, recordings)
    roles, partition = component_partition(joint, recipe["seed"])
    required_audio_bytes = 0
    for archive_name in sorted({r["archive"] for r in recordings if r["proposed_role"] == "P1-training-eligible"}):
        with zipfile.ZipFile(project_path(root / "archives" / archive_name)) as archive:
            safe_zip_members(archive)
            for row in recordings:
                if row["proposed_role"] == "P1-training-eligible" and row["archive"] == archive_name:
                    for view in row["views"]:
                        target = project_path(run / "p1-audio" / (value_digest([row["recording_id"], view["modality"]]) + ".wav"))
                        if not target.exists():
                            required_audio_bytes += archive.getinfo(view["member"]).file_size
    feature_bytes = recipe["cpu"]["diagnostic_groups"] * 6 * recipe["frequency_bins"] * (
        int(round(recipe["window_seconds"] * recipe["sample_rate"])) // recipe["hop"] + 1
    ) * 2
    if shutil.disk_usage(PROJECT_ROOT).free < required_audio_bytes + feature_bytes + 1024**3:
        raise ValueError("Training inputs would violate the one-GiB free-space reserve")
    run.mkdir(parents=True, exist_ok=True)
    tracks, examples = [], []
    cache_directory = manifest.parent / ".basic-pitch-cache"
    cache_hashes, audio_hashes = [], []
    for row in rows:
        provenance = row["provenance"]
        if provenance["source_verification_status"] not in ("verified", "original", "internal"):
            raise ValueError("Unverified source entered the existing pool")
        audio_ref = Path(row["audio"])
        audio = project_path(audio_ref if audio_ref.is_absolute() else manifest.parent / audio_ref)
        expected = provenance.get("audio_sha256") or provenance.get("generated_audio_sha256") or provenance.get("source_audio_sha256")
        actual = digests(audio)["sha256"]
        if actual != expected:
            raise ValueError("Existing audio differs from source identity")
        candidate_path = cache_path(audio, cache_directory, recipe["candidate_frontend"])
        payload = json.loads(candidate_path.read_text())
        candidates = payload.get("events")
        if payload.get("version") != 1 or not isinstance(candidates, list):
            raise ValueError("Candidate cache version or structure changed")
        for event in candidates:
            if (
                not all(math.isfinite(float(event[k])) for k in ("onset", "offset", "confidence"))
                or event["onset"] < 0 or event["offset"] <= event["onset"]
                or not 0 <= event["pitch"] <= 127 or not 0 <= event["confidence"] <= 1
            ):
                raise ValueError("Candidate cache contains invalid events")
        candidate_sha = digests(candidate_path)["sha256"]
        cache_hashes.append([row["track_id"], candidate_sha])
        audio_hashes.append([row["track_id"], actual])
        track = copy.deepcopy(row)
        track.update({
            "audio": str(audio.relative_to(PROJECT_ROOT)), "audio_sha256": actual,
            "candidate_cache": str(candidate_path.relative_to(PROJECT_ROOT)), "candidate_sha256": candidate_sha,
            "role": roles[row["track_id"]],
            "label_policy": "complete" if provenance["dataset"] in ("GuitarSet", "stringtrace-symbolic-synthetic") else "positive-only",
            "source": provenance["dataset"], "p1_addition": False, "unknown_string_intervals": [],
        })
        for event in track["events"]:
            event["pitch"] = track["tuning"][event["string"] - 1] + event["fret"]
            event["positive_label_valid"] = True
        tracks.append(track)
        examples.extend({**e, "role": track["role"]} for e in existing_examples(row, candidates, recipe))
    by_correction = {(c["recording_id"], c["modality"]): c for c in corrections}
    # Only P1 assigned content is extracted; held and counterpart WAVs stay closed.
    for archive_name in sorted({r["archive"] for r in recordings if r["proposed_role"] == "P1-training-eligible"}):
        with zipfile.ZipFile(project_path(root / "archives" / archive_name)) as archive:
            safe_zip_members(archive)
            for row in recordings:
                if row["proposed_role"] != "P1-training-eligible" or row["archive"] != archive_name:
                    continue
                if roles[row["recording_id"]] != "train":
                    raise ValueError("P1 positive-only additions must remain with the P1 training component")
                for view in row["views"]:
                    audio = project_path(run / "p1-audio" / (value_digest([row["recording_id"], view["modality"]]) + ".wav"))
                    audio.parent.mkdir(parents=True, exist_ok=True)
                    if not audio.exists():
                        partial = audio.with_suffix(".wav.writing")
                        with archive.open(view["member"]) as source_stream, partial.open("wb") as destination:
                            shutil.copyfileobj(source_stream, destination, 1024**2)
                        partial.replace(audio)
                    if digests(audio)["sha256"] != view["audio_sha256"]:
                        raise ValueError("Extracted P1 view identity differs")
                    correction = by_correction[row["recording_id"], view["modality"]]
                    track_id = row["recording_id"] + ":" + view["modality"]
                    track = {
                        "track_id": track_id, "source": "Guitar-TECHS-P1-polyphonic",
                        "audio": str(audio.relative_to(PROJECT_ROOT)), "audio_sha256": view["audio_sha256"],
                        "role": "train", "duration": view["duration"], "tuning": row["tuning"],
                        "label_policy": "positive-only", "events": correction["effective_events"],
                        "unknown_string_intervals": correction["unknown_string_intervals"],
                        "excluded_ranges": [], "p1_addition": True,
                        "candidate_cache": None, "candidate_sha256": None,
                        "recording_id": row["recording_id"], "source_midi_sha256": row["midi_sha256"],
                    }
                    tracks.append(track)
                    audio_hashes.append([track_id, view["audio_sha256"]])
                    valid = [e for e in track["events"] if e["positive_label_valid"]]
                    for group in group_indexes(valid, recipe["candidate_group_tolerance"], distinct_strings=True):
                        onset = valid[group[0]]["onset"]
                        if excluded(onset, track["unknown_string_intervals"]):
                            continue
                        examples.append({
                            "track_id": track_id, "source": track["source"], "role": "train",
                            "onset": onset, "candidate_indexes": [], "candidate_pitches": [],
                            "candidate_duration": 0.0, "target_pitches": [],
                            "completion_supervised": False, "auxiliary_only": True, "mask_reason": "P1-positive-only",
                        })
    for index, example in enumerate(examples):
        example["example_id"] = index
    train_supervised = [e for e in examples if e["role"] == "train" and e["completion_supervised"]]
    positive = [e["example_id"] for e in train_supervised if e["target_pitches"]]
    negative = [e["example_id"] for e in train_supervised if not e["target_pitches"]]
    def rank(ids, kind):
        return sorted(ids, key=lambda i: value_digest([recipe["seed"], kind, examples[i]["track_id"], examples[i]["onset"]]))
    n = recipe["cpu"]["diagnostic_groups"] // 2
    if min(len(positive), len(negative)) < n:
        raise ValueError("Not enough eligible training groups for a balanced CPU diagnostic")
    diagnostic = rank(positive, "diagnostic")[:n] + rank(negative, "diagnostic")[:n]
    pn = recipe["cpu"]["pilot_groups"] // 2
    pilot = rank(positive, "pilot")[:pn] + rank(negative, "pilot")[:pn]
    internal = [e["example_id"] for e in examples if e["role"] == "internal" and e["completion_supervised"]]
    full_train = [e["example_id"] for e in examples if e["role"] == "train" and (e["completion_supervised"] or e["auxiliary_only"])]
    sampling = {"diagnostic": diagnostic, "pilot": pilot, "internal": internal, "full_train": full_train,
                "train_dense_audit": diagnostic}
    write_lines(run / "tracks.jsonl", tracks)
    write_lines(run / "examples.jsonl", examples)
    write_json(run / "sampling.json", sampling)
    write_json(run / "partition.json", partition)
    write_json(run / "recipe.json", recipe)
    code_paths = [
        Path("services/worker/stringtrace_ml") / name for name in (
            "pitch_completion_v2_inputs.py", "pitch_completion_v2_model.py", "train_pitch_completion_v2.py",
            "pitch_completion_v2_preflight.py", "pitch_completion_v2_data.py",
        )
    ]
    code_hashes = {str(p): digests(p)["sha256"] for p in code_paths}
    report = {
        "kind": "pitch-completion-v2-frozen-research-inputs", "version": 2,
        "old_partition": old_boundary, "partition": partition,
        "recipe_sha256": digests(run / "recipe.json")["sha256"],
        "recipe_source_sha256": digests(recipe_path)["sha256"],
        "raw_index_sha256": digests(raw_path)["sha256"], "correction_index_sha256": digests(correction_path)["sha256"],
        "archive_sha256": archive_identity,
        "audio_set_sha256": value_digest(sorted(audio_hashes)),
        "candidate_set_sha256": value_digest(sorted(cache_hashes)),
        "source_ledger_sha256": digests(root / "gate-evidence/lineage-evidence-supplement.json")["sha256"],
        "training_amendment_sha256": digests(Path("docs/pitch-completion-v2-training-amendment.md"))["sha256"],
        "code_sha256": code_hashes,
        "files": {name: digests(run / name)["sha256"] for name in ("tracks.jsonl", "examples.jsonl", "sampling.json", "partition.json", "recipe.json")},
        "existing_tracks": len(rows), "p1_recordings": 32, "p1_audio_views": 64,
        "candidate_events": sum(len(json.loads(project_path(PROJECT_ROOT / t["candidate_cache"]).read_text())["events"]) for t in tracks if t["candidate_cache"]),
        "example_counts": dict(Counter(e["role"] for e in examples)),
        "supervised_group_counts": {r: sum(e["role"] == r and e["completion_supervised"] for e in examples) for r in ("train", "internal")},
        "missing_pitch_targets": {r: sum(len(e["target_pitches"]) for e in examples if e["role"] == r and e["completion_supervised"]) for r in ("train", "internal")},
        "unknown_group_masks": dict(Counter(e["mask_reason"] for e in examples if e["mask_reason"])),
        "sampling_sizes": {k: len(v) for k, v in sampling.items()},
        "manual_review_required": False, "human_review_fabricated": False,
        "G0_passed": True, "G1_research_training_passed": True,
        "G1_independent_evaluation_passed": False, "P2_audio_opened": False,
        "P2_quality_metrics_observed": False, "protected_assets_opened": False,
        "model_metrics_observed_at_freeze": False,
    }
    write_json(run / "commitment.json", report)
    print(json.dumps({k: report[k] for k in ("existing_tracks", "p1_audio_views", "supervised_group_counts", "missing_pitch_targets", "sampling_sizes")}), flush=True)
    return report


def verify_commitment(run: Path) -> tuple[dict, dict, list[dict], list[dict], dict]:
    run = project_path(run)
    report = json.loads((run / "commitment.json").read_text())
    for name, expected in report["files"].items():
        if digests(run / name)["sha256"] != expected:
            raise ValueError("Frozen training input file changed")
    for name, expected in report["code_sha256"].items():
        if digests(PROJECT_ROOT / name)["sha256"] != expected:
            raise ValueError("Training implementation changed after input freeze")
    if digests(PROJECT_ROOT / RECIPE)["sha256"] != report["recipe_source_sha256"]:
        raise ValueError("Training recipe changed after freeze")
    return report, json.loads((run / "recipe.json").read_text()), read_lines(run / "tracks.jsonl"), read_lines(run / "examples.jsonl"), json.loads((run / "sampling.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    prepare(args.run)


if __name__ == "__main__":
    main()
