"""Evidence supplements and P1 review gates; no model or P2 quality analysis."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
import soundfile

from .download_guitar_techs_polyphonic import digests, project_path, write_json
from .pitch_completion_v2_data import (
    AGPT_NAME, FORMAL_SHA256, GUITARSET_NAME, eligible_starting_pool, symbolic_identity, value_digest,
)


IMMUTABLE_REVIEW_FIELDS = (
    "sample_id", "recording_id", "modality", "content_type", "raw_onset_seconds",
    "estimated_onset_seconds", "clip_start_seconds", "clip_file", "waveform_file",
    "clip_sha256", "waveform_sha256", "source_audio_sha256",
)
COMPLETENESS_EVIDENCE_FIELDS = (
    "recording_id", "modality", "archive", "member", "duration",
    "source_audio_sha256", "source_midi_sha256", "raw_events_sha256",
)
COMPLETENESS_CHECKS = (
    "missed_notes_reviewed", "extra_notes_reviewed",
    "repeated_attacks_reviewed", "string_fret_positions_reviewed",
)


def parent_metadata_exposure(
    rows: list[dict[str, object]], manifest: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Compare train metadata only; never open a consumed parent's audio or events."""
    manifest = project_path(manifest)
    if digests(manifest)["sha256"] != FORMAL_SHA256:
        raise ValueError("Parent evidence requires the frozen formal manifest")
    eligible_ids = {row["track_id"] for row in rows}
    originals: dict[str, list[dict[str, object]]] = defaultdict(list)
    with manifest.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            provenance = row.get("provenance", {})
            if provenance.get("dataset") != "GuitarSet" or "derived_from_audio_sha256" in provenance:
                continue
            identity = provenance.get("audio_sha256")
            if identity:
                originals[identity].append({
                    "track_id": row["track_id"],
                    "historical_partition": (
                        "eligible729" if row["track_id"] in eligible_ids else "consumed268"
                    ),
                })
    records = []
    for child in rows:
        provenance = child["provenance"]
        identity = provenance.get("derived_from_audio_sha256")
        if provenance.get("dataset") != "GuitarSet" or not identity:
            continue
        parents = originals.get(identity, [])
        records.append({
            "track_id": child["track_id"], "declared_parent_audio_sha256": identity,
            "matched_parent_metadata": parents,
            "parent_metadata_hash_matched": bool(parents),
            "consumed_parent_exposure": any(
                parent["historical_partition"] == "consumed268" for parent in parents
            ),
            "parent_audio_opened_by_this_supplement": False,
            "parent_annotations_analyzed": False,
        })
    return {
        "kind": "pitch-completion-v2-parent-metadata-exposure-supplement",
        "formal_manifest_sha256": FORMAL_SHA256,
        "derivative_records": len(records),
        "declared_parent_hash_matched": sum(row["parent_metadata_hash_matched"] for row in records),
        "derivatives_with_consumed_parent": sum(row["consumed_parent_exposure"] for row in records),
        "unmatched_parent_metadata": sum(not row["parent_metadata_hash_matched"] for row in records),
        "evidence_level": "frozen-train-metadata-only",
        "consumed_parent_audio_rehashed": 0,
        "consumed_parent_annotations_analyzed": False,
        "consumed_parent_fresh_validation_eligible": False,
        "consumed_records_reclassified": False,
        "eligible_membership_changed": False,
        "protected_assets_opened": False, "model_metrics_observed": False,
        "P2_quality_metrics_observed": False, "G1_passed": False,
    }, records


def supplement_parent_exposure(manifest: Path, output: Path) -> dict[str, object]:
    """Extend previous evidence without repeating audio audits or changing raw ledgers."""
    output = project_path(output)
    rows, commitment = eligible_starting_pool(manifest)
    summary, records = parent_metadata_exposure(rows, manifest)
    summary["old_partition"] = commitment
    write_json(output / "parent-metadata-exposure-supplement.json", summary)
    write_json(output / "parent-metadata-exposure-private-records.json", records)
    lineage_path = output / "lineage-evidence-supplement.json"
    lineage = json.loads(lineage_path.read_text())
    lineage["parent_metadata_exposure"] = summary
    # Existing primary hashes and unresolved actual-parent-audio count remain unchanged.
    write_json(lineage_path, lineage)
    progress_path = output / "gate-progress-audit.json"
    progress = json.loads(progress_path.read_text())
    progress["source_lineage"] = lineage
    progress["supporting_report_sha256"]["lineage-evidence-supplement.json"] = digests(
        lineage_path,
    )["sha256"]
    progress["supporting_report_sha256"]["parent-metadata-exposure-supplement.json"] = digests(
        output / "parent-metadata-exposure-supplement.json",
    )["sha256"]
    write_json(progress_path, progress)
    return summary


def synthetic_recipe_evidence(row: dict[str, object]) -> dict[str, object]:
    provenance = row["provenance"]
    recipe = provenance.get("generator_recipe")
    if (
        provenance.get("rights_basis") != "original"
        or provenance.get("generator") != "physical-fret-training-v1"
        or not isinstance(recipe, dict)
        or recipe.get("generator") != "physical-fret-training-v1"
        or value_digest(recipe) != provenance.get("generator_recipe_sha256")
    ):
        raise ValueError("Synthetic input lacks a verified original generator recipe")
    specs = recipe.get("event_specs")
    events = row.get("events")
    if not isinstance(specs, list) or not isinstance(events, list) or len(specs) != len(events):
        raise ValueError("Synthetic recipe and annotation have different event populations")
    for spec, event in zip(specs, events, strict=True):
        if not isinstance(spec, list) or len(spec) != 3 or not isinstance(event, dict):
            raise ValueError("Synthetic recipe event is malformed")
        onset, string, fret = spec
        observed_onset = event.get("onset")
        if (
            not isinstance(onset, (int, float)) or not math.isfinite(onset)
            or not isinstance(observed_onset, (int, float)) or not math.isfinite(observed_onset)
            or abs(observed_onset - onset) > 1e-6
            or event.get("string") != string or event.get("fret") != fret
        ):
            raise ValueError("Synthetic annotation differs from its original symbolic recipe")
    return {
        "performer": "not-applicable-original-synthesis",
        "session": "not-applicable-original-synthesis",
        "work": "verified-original-symbolic-recipe",
        "recording": "verified-generated-audio-identity",
        "derivation": "verified-recipe-and-output-identity",
        "generator_random_state": "historical-rng-state-not-recorded-in-recipe",
        "recipe_sha256": provenance["generator_recipe_sha256"],
        "symbolic_content_sha256": symbolic_identity(row),
    }


def validate_mixture_metadata(
    provenance: dict[str, object], metadata: dict[str, object], actual_audio_sha256: str,
) -> None:
    expected = {
        "generator": provenance["mixture_generator"],
        "seed": provenance["mixture_seed"], "target_snr_db": provenance["target_snr_db"],
        "source_audio_sha256": provenance["derived_from_audio_sha256"],
        "mixture_sha256": provenance["mixture_sha256"],
        "separation_model": provenance["separation_model"], "stem_sha256": actual_audio_sha256,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Mixture chain metadata differs from committed source or output identity")
    if not isinstance(metadata["target_snr_db"], (int, float)) or not math.isfinite(
        metadata["target_snr_db"],
    ):
        raise ValueError("Mixture SNR metadata must be finite")


def lineage_evidence(
    rows: list[dict[str, object]], manifest: Path, additions: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Resolve evidence from eligible records only; keep unknown ancestry explicit."""
    manifest = project_path(manifest)
    primary_hashes: dict[Path, str] = {}
    verified_midi: dict[Path, str] = {}
    original_hashes = {
        row["provenance"]["audio_sha256"] for row in rows
        if row["provenance"].get("dataset") == "GuitarSet"
        and "derived_from_audio_sha256" not in row["provenance"]
    }
    details = []
    for row in rows:
        provenance = row["provenance"]
        source = str(provenance.get("dataset"))
        reference = Path(row["audio"])
        audio = project_path(reference if reference.is_absolute() else manifest.parent / reference)
        if audio not in primary_hashes:
            primary_hashes[audio] = digests(audio)["sha256"]
        actual = primary_hashes[audio]
        expected = (
            provenance.get("audio_sha256") or provenance.get("generated_audio_sha256")
            or provenance.get("source_audio_sha256")
        )
        if expected != actual:
            raise ValueError("Eligible primary audio differs from its declared identity")
        evidence = {"primary_audio_sha256": actual}
        if source == "stringtrace-symbolic-synthetic":
            evidence.update(synthetic_recipe_evidence(row))
        elif source == "GuitarSet":
            match = GUITARSET_NAME.match(str(row["track_id"]))
            if match is None:
                raise ValueError("GuitarSet recording identity is not resolvable")
            evidence.update({
                "performer": "documented-source-performer",
                "work": "official-piece-name-rule",
                "recording": "official-player-piece-tempo-key-arrangement-rule",
                "session": "unresolved-source-session",
            })
            if "derived_from_audio_sha256" in provenance:
                parent_verified = provenance["derived_from_audio_sha256"] in original_hashes
                metadata_path = project_path(
                    audio.parent.parent / "metadata" / (audio.stem + ".json"),
                )
                metadata = json.loads(metadata_path.read_text())
                validate_mixture_metadata(provenance, metadata, actual)
                mixture_path = project_path(
                    audio.parent.parent / ".demucs-work" / "mixtures" / audio.name,
                )
                retained = mixture_path.is_file()
                if retained and digests(mixture_path)["sha256"] != provenance["mixture_sha256"]:
                    raise ValueError("Retained mixture differs from its declared identity")
                evidence.update({
                    "derivation": "partially-verified-mixture-and-separation-chain",
                    "clean_parent_identity": (
                        "verified-in-eligible-original-pool" if parent_verified
                        else "unresolved-outside-eligible-original-subset"
                    ),
                    "mixture_identity": (
                        "verified-retained-mixture-audio" if retained else "not-retained-hash-declaration-only"
                    ),
                    "mixture_metadata": "source-generator-parameters-and-output-consistent",
                    "mixture_metadata_sha256": digests(metadata_path)["sha256"],
                })
            else:
                evidence["derivation"] = "verified-source-audio-identity"
        elif source == "AG-PT-set":
            match = AGPT_NAME.match(str(row["track_id"]))
            if match is None:
                raise ValueError("AG-PT recording name lacks its exercise and session identity")
            evidence.update({
                "performer": "documented-source-performer",
                "work": "official-exercise-name-rule",
                "recording": "verified-source-file-and-audio-identity",
                "session": "source-performer-and-recording-date-rule",
                "derivation": "verified-source-audio-identity",
            })
        elif source == "Guitar-TECHS":
            modality = str(provenance["audio_modality"])
            prefix = modality + "_"
            if not audio.stem.startswith(prefix):
                raise ValueError("Legacy Guitar-TECHS source filename and modality differ")
            label = audio.stem.removeprefix(prefix)
            declared_label = provenance.get("source_label")
            if declared_label is not None and declared_label != label:
                raise ValueError("Legacy Guitar-TECHS source label differs from the audio identity")
            directory = audio.parents[2]
            if not directory.name.startswith(str(provenance["player"]) + "_"):
                raise ValueError("Legacy Guitar-TECHS source folder differs from performer")
            midi = project_path(directory / "midi" / f"midi_{label}.mid")
            if midi not in verified_midi:
                verified_midi[midi] = digests(midi)["sha256"]
            if verified_midi[midi] != provenance["source_midi_sha256"]:
                raise ValueError("Legacy Guitar-TECHS MIDI differs from its source identity")
            evidence.update({
                "performer": "documented-source-performer",
                "work": "verified-source-folder-and-label",
                "recording": "verified-performer-content-paired-MIDI-and-audio",
                "session": "unresolved-source-session",
                "derivation": "verified-source-audio-identity",
                "source_midi_sha256": verified_midi[midi],
                "content_metadata": (
                    "recovered-from-verified-source-filename" if declared_label is None
                    else "verified-existing-content-metadata"
                ),
            })
        else:
            raise ValueError("Unsupported source in the frozen eligible pool")
        details.append({"track_id": row["track_id"], "source": source, **evidence})
    for row in additions:
        if row["proposed_role"] != "P1-training-eligible":
            continue
        details.append({
            "track_id": row["recording_id"], "source": "Guitar-TECHS",
            "performer": "documented-source-performer",
            "work": "verified-archive-content-label",
            "recording": "verified-paired-view-source-recording",
            "session": "unresolved-source-session",
            "derivation": "verified-archive-source-identity",
        })
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in details:
        for relation in ("performer", "work", "recording", "session", "derivation"):
            counts[relation][str(row[relation])] += 1
    summary = {
        "kind": "pitch-completion-v2-lineage-evidence-supplement",
        "candidate_rows": len(details), "primary_old_audio_rehashed": len(primary_hashes),
        "legacy_MIDI_files_rehashed": len(verified_midi),
        "relation_evidence_counts": {key: dict(value) for key, value in counts.items()},
        "synthetic_not_applicable_records": sum(
            row["performer"] == "not-applicable-original-synthesis" for row in details
        ),
        "legacy_content_metadata_recovered": sum(
            row.get("content_metadata") == "recovered-from-verified-source-filename" for row in details
        ),
        "mixture_parent_identity_verified_in_eligible_pool": sum(
            row.get("clean_parent_identity") == "verified-in-eligible-original-pool" for row in details
        ),
        "mixture_parent_identity_unresolved": sum(
            row.get("clean_parent_identity") == "unresolved-outside-eligible-original-subset"
            for row in details
        ),
        "mixture_metadata_records_verified": sum("mixture_metadata" in row for row in details),
        "mixture_audio_not_retained": sum(
            row.get("mixture_identity") == "not-retained-hash-declaration-only" for row in details
        ),
        "synthetic_historical_random_state": "not-recorded-no-reproducibility-claim",
        "raw_manifests_modified": False, "partition_roles_changed": False,
        "lineage_gate_passed": False, "G1_passed": False,
        "P2_quality_metrics_observed": False, "model_metrics_observed": False,
        "protected_assets_opened": False,
    }
    return summary, details


def evaluate_manual_review(
    baseline: list[dict[str, str]], reviewed: list[dict[str, str]],
    clip_durations: dict[str, float], attestation: dict[str, object] | None,
    reviewed_sha256: str,
) -> dict[str, object]:
    """Read signed human observations; never replace them with automatic estimates."""
    expected = {row["sample_id"]: row for row in baseline}
    actual = {row["sample_id"]: row for row in reviewed}
    if (
        not baseline or len(expected) != len(baseline) or len(actual) != len(reviewed)
        or expected.keys() != actual.keys()
    ):
        raise ValueError("Human review changed the frozen sample population")
    pending, rejected, residuals = 0, 0, []
    reviewers = set()
    for sample_id, row in actual.items():
        if any(row[key] != expected[sample_id][key] for key in IMMUTABLE_REVIEW_FIELDS):
            raise ValueError("Human review changed immutable sample or source evidence")
        decision, reviewer, observed = row["decision"].strip(), row["reviewer"].strip(), row[
            "reviewed_audio_onset_seconds"
        ].strip()
        if not decision and not reviewer and not observed:
            pending += 1
            continue
        if decision not in ("approve", "reject", "unresolved") or not reviewer:
            raise ValueError("Review needs a named reviewer and an explicit decision")
        reviewers.add(reviewer)
        if decision != "approve":
            rejected += 1
            continue
        try:
            value = float(observed)
        except ValueError as error:
            raise ValueError("Approved review lacks an observed source-audio onset") from error
        start = float(row["clip_start_seconds"])
        if not math.isfinite(value) or not start <= value <= start + clip_durations[sample_id]:
            raise ValueError("Observed onset is nonfinite or outside its frozen listening clip")
        residuals.append(abs(value - float(row["estimated_onset_seconds"])))
    attested = bool(
        attestation and attestation.get("method") == "human-audio-and-waveform-review"
        and attestation.get("human_observations_confirmed") is True
        and attestation.get("review_csv_sha256") == reviewed_sha256
        and isinstance(attestation.get("reviewers"), list)
        and reviewers and reviewers == set(attestation["reviewers"])
    )
    complete = not pending and not rejected and len(residuals) == len(baseline) and attested
    median = float(np.median(residuals)) if complete else None
    percentile95 = float(np.percentile(residuals, 95)) if complete else None
    return {
        "samples": len(baseline), "pending": pending, "rejected_or_unresolved": rejected,
        "approved_observations": len(residuals), "human_attestation_verified": attested,
        "manual_review_complete": complete, "median_absolute_residual_seconds": median,
        "p95_absolute_residual_seconds": percentile95,
        "manual_alignment_gate_passed": bool(
            complete and median is not None and percentile95 is not None
            and median <= 0.020 and percentile95 <= 0.050
        ),
        "automatic_estimate_used_as_truth": False,
    }


def audit_review_materials(
    directory: Path, reviewed_csv: Path | None = None, attestation_path: Path | None = None,
) -> dict[str, object]:
    directory = project_path(directory)
    material_report = json.loads((directory / "review-materials-audit.json").read_text())
    baseline_path = project_path(directory / "manual-review.csv")
    if digests(baseline_path)["sha256"] != material_report["blank_review_sha256"]:
        raise ValueError("Frozen blank review ledger was changed; use a separate completed CSV")
    if digests(directory / "review-recipe.json")["sha256"] != material_report["recipe_sha256"]:
        raise ValueError("Frozen review recipe was changed")
    with baseline_path.open(encoding="utf-8-sig", newline="") as stream:
        baseline = list(csv.DictReader(stream))
    if len(baseline) != material_report["samples"]:
        raise ValueError("Review ledger count differs from the frozen material report")
    durations = {}
    for row in baseline:
        if not row["recording_id"].startswith("guitar-techs:P1:"):
            raise ValueError("P1 review package unexpectedly contains another role")
        clip = project_path(directory / row["clip_file"])
        waveform = project_path(directory / row["waveform_file"])
        if (
            digests(clip)["sha256"] != row["clip_sha256"]
            or digests(waveform)["sha256"] != row["waveform_sha256"]
        ):
            raise ValueError("Frozen listening or waveform material was modified")
        durations[row["sample_id"]] = float(soundfile.info(clip).duration)
    reviewed_path = project_path(reviewed_csv) if reviewed_csv else baseline_path
    with reviewed_path.open(encoding="utf-8-sig", newline="") as stream:
        reviewed = list(csv.DictReader(stream))
    attestation = (
        json.loads(project_path(attestation_path).read_text()) if attestation_path else None
    )
    return {
        "kind": "pitch-completion-v2-P1-manual-alignment-gate",
        **evaluate_manual_review(
            baseline, reviewed, durations, attestation, digests(reviewed_path)["sha256"],
        ),
        "clip_and_waveform_hashes_verified": len(baseline),
        "recipe_sha256": material_report["recipe_sha256"],
        "scope": "P1-training-candidates-only",
        "full_annotation_completeness_review": "pending",
        "G1_passed": False, "CPU_training_permitted": False,
        "P2_quality_metrics_observed": False,
    }


def completeness_template(additions: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for row in additions:
        if row["proposed_role"] != "P1-training-eligible":
            continue
        for view in row["views"]:
            result.append({
                "recording_id": row["recording_id"], "modality": view["modality"],
                "archive": row["archive"], "member": view["member"], "duration": view["duration"],
                "source_audio_sha256": view["audio_sha256"], "source_midi_sha256": row["midi_sha256"],
                "raw_events_sha256": row["raw_events_sha256"],
                "scope": "entire-source-audio-view",
                "human_audio_review_confirmed": False,
                **{check: False for check in COMPLETENESS_CHECKS},
                "reviewer": "", "decision": "", "issues": [], "notes": "",
            })
    return result


def evaluate_completeness(
    baseline: list[dict[str, object]], reviewed: list[dict[str, object]],
) -> dict[str, object]:
    def key(row: dict[str, object]) -> tuple[object, object]:
        return row["recording_id"], row["modality"]
    expected, actual = {key(row): row for row in baseline}, {key(row): row for row in reviewed}
    if (
        not baseline or len(expected) != len(baseline) or len(actual) != len(reviewed)
        or expected.keys() != actual.keys()
    ):
        raise ValueError("Completeness review changed the required audio-view population")
    pending, approved, rejected = 0, 0, 0
    for identity, row in actual.items():
        if any(row.get(field) != expected[identity][field] for field in COMPLETENESS_EVIDENCE_FIELDS):
            raise ValueError("Completeness review changed its source evidence")
        decision = row.get("decision", "")
        if not decision:
            pending += 1
            continue
        if decision not in ("approve", "reject", "unresolved") or not str(row.get("reviewer", "")).strip():
            raise ValueError("Completeness review needs a named reviewer and an explicit decision")
        issues = row.get("issues")
        if not isinstance(issues, list):
            raise ValueError("Completeness review needs an explicit issue list")
        if decision != "approve":
            rejected += 1
            continue
        if (
            row.get("scope") != "entire-source-audio-view"
            or row.get("human_audio_review_confirmed") is not True
            or not all(row.get(check) is True for check in COMPLETENESS_CHECKS) or issues
        ):
            raise ValueError("Approved completeness review lacks full-audio checks or has unresolved issues")
        approved += 1
    return {
        "kind": "pitch-completion-v2-P1-full-annotation-review-gate",
        "required_audio_views": len(baseline), "pending": pending,
        "approved": approved, "rejected_or_unresolved": rejected,
        "annotation_completeness_gate_passed": approved == len(baseline),
        "scope": "P1-training-candidates-only", "G1_passed": False,
        "CPU_training_permitted": False, "P2_quality_metrics_observed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--review-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed-csv", type=Path)
    parser.add_argument("--attestation", type=Path)
    parser.add_argument("--completeness-review", type=Path)
    parser.add_argument("--parent-metadata-only", action="store_true")
    args = parser.parse_args()
    if args.parent_metadata_only:
        print(json.dumps(supplement_parent_exposure(args.formal_manifest, args.output)))
        return
    contract, output = project_path(args.contract), project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    acquisition = json.loads((contract / "data-acquisition-audit.json").read_text())
    index = contract / "raw-recordings.jsonl"
    if digests(index)["sha256"] != acquisition["outputs"]["raw-recordings.jsonl"]:
        raise ValueError("Raw recording index differs from acquisition identity")
    recipe_path = project_path(args.review_directory / "review-recipe.json")
    recipe = json.loads(recipe_path.read_text())
    if (
        recipe["source_contract_sha256"] != digests(contract / "data-acquisition-audit.json")["sha256"]
        or recipe["raw_index_sha256"] != acquisition["outputs"]["raw-recordings.jsonl"]
        or recipe["correction_index_sha256"] != digests(contract / "alignment-corrections.jsonl")["sha256"]
    ):
        raise ValueError("Manual review materials refer to a different source contract")
    additions = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    rows, commitment = eligible_starting_pool(args.formal_manifest)
    summary, details = lineage_evidence(rows, args.formal_manifest, additions)
    parent_summary, parent_records = parent_metadata_exposure(rows, args.formal_manifest)
    summary["parent_metadata_exposure"] = parent_summary
    write_json(output / "parent-metadata-exposure-supplement.json", parent_summary)
    write_json(output / "parent-metadata-exposure-private-records.json", parent_records)
    summary["old_partition"] = commitment
    summary["source_recording_index_sha256"] = digests(index)["sha256"]
    write_json(output / "lineage-evidence-supplement.json", summary)
    write_json(output / "lineage-evidence-private-records.json", details)
    manual = audit_review_materials(args.review_directory, args.reviewed_csv, args.attestation)
    write_json(output / "P1-manual-review-gate.json", manual)
    completed_csv = project_path(args.review_directory / "manual-review.completed.csv")
    if not completed_csv.exists():
        completed_csv.write_bytes(
            project_path(args.review_directory / "manual-review.csv").read_bytes(),
        )
    full_baseline = completeness_template(additions)
    full_template = output / "P1-completeness-review-template.json"
    if not full_template.exists():
        write_json(full_template, full_baseline)
    full_review = (
        json.loads(project_path(args.completeness_review).read_text())
        if args.completeness_review else full_baseline
    )
    full_result = evaluate_completeness(full_baseline, full_review)
    write_json(output / "P1-completeness-review-gate.json", full_result)
    attestation_template = output / "review-attestation-template.json"
    if not attestation_template.exists():
        write_json(attestation_template, {
            "method": "human-audio-and-waveform-review", "human_observations_confirmed": False,
            "review_csv_sha256": "", "reviewers": [], "review_completed_at": "",
        })
    evidence_files = (
        "lineage-evidence-supplement.json", "P1-manual-review-gate.json",
        "P1-completeness-review-gate.json", "parent-metadata-exposure-supplement.json",
    )
    write_json(output / "gate-progress-audit.json", {
        "kind": "pitch-completion-v2-data-gate-progress",
        "old_partition": commitment,
        "source_lineage": summary,
        "P1_manual_alignment": manual,
        "P1_full_annotation_review": full_result,
        "G1_passed": False, "CPU_recipe_frozen": False,
        "CPU_training_started": False, "GPU_training_started": False,
        "P2_quality_metrics_observed": False,
        "P2_isolated_population_and_review_gate": "pending",
        "partition_roles_changed": False,
        "supporting_report_sha256": {
            name: digests(output / name)["sha256"] for name in evidence_files
        },
    })
    print(json.dumps({
        "synthetic_not_applicable": summary["synthetic_not_applicable_records"],
        "legacy_content_recovered": summary["legacy_content_metadata_recovered"],
        "pending_human_samples": manual["pending"], "G1_passed": False,
        "pending_full_audio_views": full_result["pending"],
    }))


if __name__ == "__main__":
    main()
