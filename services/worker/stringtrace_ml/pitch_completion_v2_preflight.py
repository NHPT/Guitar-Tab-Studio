"""Recompute v2 data blockers and hash training-source ancestors; never train."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import subprocess

from .download_guitar_techs_polyphonic import digests, project_path, write_json
from .pitch_completion_v2_data import (
    FORMAL_SHA256, cross_pool_audit, eligible_starting_pool,
)
from .pitch_completion_v2_gate_audit import (
    audit_review_materials, completeness_template, evaluate_completeness,
    parent_metadata_exposure,
)


def verify_source_ancestors(
    rows: list[dict[str, object]], manifest: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Hash original TRAIN audio only, without labels, metrics, or role changes."""
    manifest = project_path(manifest)
    if digests(manifest)["sha256"] != FORMAL_SHA256:
        raise ValueError("Source verification requires the frozen formal manifest")
    eligible_ids = {row["track_id"] for row in rows}
    required = {
        row["provenance"]["derived_from_audio_sha256"] for row in rows
        if row["provenance"].get("dataset") == "GuitarSet"
        and row["provenance"].get("derived_from_audio_sha256")
    }
    originals = {}
    with manifest.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            provenance = row.get("provenance", {})
            identity = provenance.get("audio_sha256")
            if (
                provenance.get("dataset") == "GuitarSet"
                and not provenance.get("derived_from_audio_sha256")
                and identity in required
            ):
                reference = Path(row["audio"])
                originals.setdefault(identity, []).append({
                    "track_id": row["track_id"],
                    "audio": reference if reference.is_absolute() else manifest.parent / reference,
                    "consumed_parent": row["track_id"] not in eligible_ids,
                })
    observations = {}
    details = []
    for child in rows:
        provenance = child["provenance"]
        identity = provenance.get("derived_from_audio_sha256")
        if provenance.get("dataset") != "GuitarSet" or not identity:
            continue
        parents = originals.get(identity, [])
        verified = []
        for parent in parents:
            audio = project_path(parent["audio"])
            if audio not in observations:
                observations[audio] = digests(audio)["sha256"]
            if observations[audio] != identity:
                raise ValueError("Original training source audio differs from the declared parent identity")
            verified.append({
                "parent_track_id": parent["track_id"],
                "parent_audio_sha256": observations[audio],
                "historical_partition": "consumed268" if parent["consumed_parent"] else "eligible729",
                "observation": "audio-bytes-hash-only",
                "parent_annotations_analyzed": False,
            })
        details.append({
            "track_id": child["track_id"],
            "declared_parent_audio_sha256": identity,
            "verified_parent_audio": verified,
        })
    consumed_ids = {
        parent["parent_track_id"] for row in details for parent in row["verified_parent_audio"]
        if parent["historical_partition"] == "consumed268"
    }
    return {
        "kind": "pitch-completion-v2-training-source-ancestor-audio-verification",
        "formal_manifest_sha256": FORMAL_SHA256,
        "derivative_records": len(details),
        "derivatives_with_verified_source_audio": sum(bool(row["verified_parent_audio"]) for row in details),
        "unresolved_derivative_source_audio": sum(not row["verified_parent_audio"] for row in details),
        "unique_training_source_audio_files_rehashed": len(observations),
        "consumed_original_source_records_rehashed": len(consumed_ids),
        "scope": "declared-original-TRAIN-source-audio-bytes-only",
        "parent_annotations_analyzed": False,
        "historical_test_or_review_audio_opened": False,
        "consumed_records_used_for_model_training": False,
        "consumed_records_reclassified": False,
        "consumed_records_fresh_validation_eligible": False,
        "eligible_membership_changed": False,
        "intermediate_mixtures_recreated": False,
        "intermediate_mixture_audio_rehashed": False,
        "model_metrics_observed": False,
        "P2_quality_metrics_observed": False,
        "G1_passed": False,
    }, details


def alignment_contract_audit(
    recordings: list[dict[str, object]], corrections: list[dict[str, object]],
) -> dict[str, object]:
    eligible = [
        row for row in recordings
        if row["proposed_role"] in ("P1-training-eligible", "P2-unread-gate")
    ]
    expected = {
        (row["recording_id"], view["modality"]): (row, view)
        for row in eligible for view in row["views"]
    }
    actual = {}
    duplicates = 0
    for correction in corrections:
        key = correction["recording_id"], correction["modality"]
        if key not in expected:
            continue
        if key in actual:
            duplicates += 1
        actual[key] = correction
    failures = Counter()
    if duplicates:
        failures["duplicate_correction_records"] = duplicates
    for key, (recording, view) in expected.items():
        correction = actual.get(key)
        if correction is None:
            failures["missing_correction_records"] += 1
            continue
        offset = correction.get("offset_seconds")
        if (
            isinstance(offset, bool) or not isinstance(offset, (int, float))
            or not math.isfinite(offset) or abs(offset) > .150 + 1e-9
        ):
            failures["invalid_or_excessive_correction"] += 1
            continue
        if (
            correction.get("method") != "onset-strength-grid-search-v1"
            or correction.get("step_seconds") != .005
            or correction.get("maximum_offset_seconds") != .150
            or correction.get("raw_timestamps_immutable") is not True
            or correction.get("source_audio_sha256") != view["audio_sha256"]
            or correction.get("source_midi_sha256") != recording["midi_sha256"]
        ):
            failures["correction_recipe_or_source_identity_mismatch"] += 1
        raw, effective = recording["raw_events"], correction.get("effective_events")
        if not isinstance(effective, list) or len(raw) != len(effective):
            failures["raw_event_population_changed"] += 1
            continue
        for index, (event, corrected) in enumerate(zip(raw, effective, strict=True)):
            if corrected.get("raw_event_index") != index or any(
                corrected.get(field) != event[field] for field in ("pitch", "string", "fret")
            ):
                failures["raw_event_identity_changed"] += 1
                break
            onset, end = corrected.get("onset"), corrected.get("offset")
            if (
                isinstance(onset, bool) or not isinstance(onset, (int, float))
                or not math.isfinite(onset)
                or isinstance(end, bool) or not isinstance(end, (int, float))
                or not math.isfinite(end)
                or abs(onset - (event["raw_onset"] + offset)) > 1e-8
                or abs(end - (event["raw_offset"] + offset)) > 1e-8
            ):
                failures["correction_not_applied_as_declared"] += 1
                break
    return {
        "kind": "pitch-completion-v2-alignment-contract-structural-audit",
        "required_audio_midi_pairs": len(expected),
        "correction_records_found": len(actual),
        "failure_counts": dict(failures),
        "deterministic_correction_contract_passed": bool(expected) and not failures,
        "manual_alignment_accuracy_proven": False,
        "P2_audio_opened": False, "P2_quality_metrics_observed": False,
    }


def p2_structural_inventory(recordings: list[dict[str, object]]) -> dict[str, object]:
    held = [row for row in recordings if row["proposed_role"] == "P2-unread-gate"]
    raw_notes = sum(len(row["raw_events"]) for row in held)
    range_notes = sum(
        sum(
            event.get("position_valid") is True
            and 40 <= event["pitch"] <= 88
            and 1 <= event["string"] <= 6 and 0 <= event["fret"] <= 24
            for event in row["raw_events"]
        ) for row in held
    )
    return {
        "kind": "pitch-completion-v2-P2-structural-population-inventory",
        "recordings": len(held), "audio_views": sum(len(row["views"]) for row in held),
        "distinct_content": len({row["content_id"] for row in held}),
        "raw_reference_events_per_underlying_recording": raw_notes,
        "position_and_pitch_range_valid_reference_events": range_notes,
        "required_eligible_missing_pitch_targets": 200,
        "eligible_missing_pitch_targets": None,
        "minimum_missing_pitch_population_proven": False,
        "paired_views_counted_as_independent_recordings": False,
        "candidate_groups_or_predictions_loaded": False,
        "P2_audio_opened": False,
        "P2_quality_metrics_observed": False,
        "note": "Reference-note counts do not establish missing pitches absent from the frozen candidate frontend.",
    }


def runtime_inventory() -> dict[str, object]:
    import torch

    cpu = torch.zeros((8, 8), device="cpu")
    mps = torch.backends.mps.is_available()
    gpu = torch.zeros((8, 8), device="mps") if mps else None
    return {
        "architecture": platform.machine(),
        "torch_version": torch.__version__,
        "logical_cpus": int(subprocess.check_output(["sysctl", "-n", "hw.logicalcpu"]).decode()),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode()),
        "cpu_tensor_allocation_verified": tuple(cpu.shape) == (8, 8),
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": torch.cuda.device_count(),
        "mps_available": mps,
        "mps_tensor_allocation_verified": gpu is not None and tuple(gpu.shape) == (8, 8),
        "training_or_model_forward_executed": False,
    }


def launch_blockers(
    manual: dict[str, object], full: dict[str, object], alignment: dict[str, object],
    cross: dict[str, object], source: dict[str, object], p2: dict[str, object],
    lineage: dict[str, object], partition_frozen: bool, cpu_recipe_frozen: bool,
) -> list[str]:
    failures = []
    for passed, name in (
        (alignment.get("deterministic_correction_contract_passed") is True, "deterministic_alignment_contract_failed"),
        (cross.get("identity_gate_passed") is True, "cross_role_identity_conflict"),
        (source.get("unresolved_derivative_source_audio") == 0, "unverified_training_source_ancestor_audio"),
        (partition_frozen, "final_partition_and_input_hashes_not_frozen"),
        (cpu_recipe_frozen, "exact_CPU_recipe_not_frozen"),
    ):
        if not passed:
            failures.append(name)
    return failures


def run_preflight(root: Path, manifest: Path, output: Path) -> dict[str, object]:
    root, manifest, output = map(project_path, (root, manifest, output))
    contract, review, evidence = root / "contract", root / "P1-alignment-review", root / "gate-evidence"
    acquisition_path = project_path(contract / "data-acquisition-audit.json")
    acquisition = json.loads(acquisition_path.read_text())
    recipe = json.loads(project_path(review / "review-recipe.json").read_text())
    if recipe["source_contract_sha256"] != digests(acquisition_path)["sha256"]:
        raise ValueError("Source contract differs from the frozen review commitment")
    for name in ("raw-recordings.jsonl", "alignment-corrections.jsonl"):
        index_hash = digests(contract / name)["sha256"]
        recipe_key = "raw_index_sha256" if name == "raw-recordings.jsonl" else "correction_index_sha256"
        if index_hash != acquisition["outputs"][name] or index_hash != recipe[recipe_key]:
            raise ValueError("Frozen source index identity changed")
    recordings = [
        json.loads(line) for line in (contract / "raw-recordings.jsonl").read_text().splitlines()
        if line.strip()
    ]
    corrections = [
        json.loads(line) for line in (contract / "alignment-corrections.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows, commitment = eligible_starting_pool(manifest)
    source, source_private = verify_source_ancestors(rows, manifest)
    source["old_partition"] = commitment
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training-source-ancestor-audio-verification.json", source)
    write_json(output / "training-source-ancestor-audio-private-records.json", source_private)
    metadata, _ = parent_metadata_exposure(rows, manifest)
    alignment = alignment_contract_audit(recordings, corrections)
    p2 = p2_structural_inventory(recordings)
    cross = cross_pool_audit(rows, recordings)
    attestation = evidence / "review-attestation.completed.json"
    completed = review / "manual-review.completed.csv"
    manual = audit_review_materials(
        review, completed, attestation if attestation.exists() else None,
    )
    full_path = evidence / "P1-completeness-review.completed.json"
    full_baseline = completeness_template(recordings)
    full = evaluate_completeness(
        full_baseline, json.loads(full_path.read_text()) if full_path.exists() else full_baseline,
    )
    lineage = json.loads((evidence / "lineage-evidence-supplement.json").read_text())
    previous = json.loads((evidence / "gate-progress-audit.json").read_text())
    # User-authorized pre-metric amendment: review and independent evaluation
    # remain separate evidence, not research startup prerequisites.
    frozen_run = project_path(Path("apps/api/data/training/pitch-completion-v2-run"))
    partition_frozen = cpu_recipe_frozen = False
    if (frozen_run / "commitment.json").exists():
        from .pitch_completion_v2_inputs import verify_commitment
        frozen, _, _, _, _ = verify_commitment(frozen_run)
        partition_frozen = frozen["partition"]["research_partition_admitted"] is True
        cpu_recipe_frozen = True
    lineage["training_source_ancestor_audio_verification"] = source
    lineage["mixture_parent_identity_unresolved"] = source["unresolved_derivative_source_audio"]
    lineage["mixture_parent_identity_verified_outside_eligible_pool"] = source[
        "consumed_original_source_records_rehashed"
    ]
    write_json(evidence / "lineage-evidence-supplement.json", lineage)
    failures = launch_blockers(
        manual, full, alignment, cross, source, p2, lineage,
        partition_frozen=partition_frozen, cpu_recipe_frozen=cpu_recipe_frozen,
    )
    report = {
        "kind": "pitch-completion-v2-training-start-preflight",
        "status": "blocked" if failures else "data_ready",
        "requested_execution": "CPU-implementation-and-pilot-then-GPU-training",
        "user_authorized_CPU_and_GPU_training": True,
        "old_partition": commitment, "runtime": runtime_inventory(),
        "P1_manual_alignment": manual,
        "P1_full_annotation_review": full,
        "deterministic_alignment_contract": alignment,
        "training_source_ancestor_audio": source,
        "historical_parent_metadata": metadata,
        "P2_structural_inventory": p2,
        "cross_pool_identity": cross,
        "remaining_launch_blockers": failures,
        "remaining_G1_blockers": [
            name for name in failures if name != "exact_CPU_recipe_not_frozen"
        ],
        "v2_training_implementation_present": project_path(Path(
            "services/worker/stringtrace_ml/train_pitch_completion_v2.py",
        )).exists(),
        "existing_train_pitch_completion_module": "closed-residual-pitch-completion-v1",
        "CPU_recipe_frozen": cpu_recipe_frozen,
        "manual_review_required_for_training": False,
        "G1_research_training_passed": not failures,
        "G1_independent_evaluation_passed": False,
        "independent_evaluation_pending": ["P2-population-and-independence-after-checkpoint-freeze"],
        "CPU_training_started": False,
        "GPU_training_started": False,
        "G1_passed": False,
        "P2_quality_metrics_observed": False,
        "protected_assets_opened": False,
        "partition_roles_changed": False,
        "observed_input_sha256": {
            "formal_manifest": FORMAL_SHA256,
            "raw_recording_index": digests(contract / "raw-recordings.jsonl")["sha256"],
            "correction_index": digests(contract / "alignment-corrections.jsonl")["sha256"],
            "P1_completed_review": digests(completed)["sha256"],
            "lineage_supplement": digests(evidence / "lineage-evidence-supplement.json")["sha256"],
        },
    }
    if (frozen_run / "status.json").exists():
        actual = json.loads((frozen_run / "status.json").read_text())
        report["status"] = actual["state"]
        report["CPU_training_started"] = actual["CPU_training_started"]
        report["GPU_training_started"] = actual["GPU_training_started"]
        report["training_status"] = actual
    write_json(output / "alignment-contract-structural-audit.json", alignment)
    write_json(output / "P2-structural-population-inventory.json", p2)
    write_json(output / "training-start-preflight.json", report)
    write_json(evidence / "P1-manual-review-gate.json", manual)
    write_json(evidence / "P1-completeness-review-gate.json", full)
    previous["source_lineage"] = lineage
    previous["P1_manual_alignment"] = manual
    previous["P1_full_annotation_review"] = full
    previous["remaining_G1_blockers"] = report["remaining_G1_blockers"]
    previous["remaining_launch_blockers"] = failures
    previous["CPU_and_GPU_training_authorized"] = True
    previous["training_runtime"] = report["runtime"]
    for name in (
        "lineage-evidence-supplement.json", "P1-manual-review-gate.json",
        "P1-completeness-review-gate.json",
    ):
        previous["supporting_report_sha256"][name] = digests(evidence / name)["sha256"]
    for name in (
        "training-source-ancestor-audio-verification.json",
        "alignment-contract-structural-audit.json", "P2-structural-population-inventory.json",
        "training-start-preflight.json",
    ):
        if output == evidence:
            previous["supporting_report_sha256"][name] = digests(output / name)["sha256"]
    write_json(evidence / "gate-progress-audit.json", previous)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("apps/api/data/training/guitar-techs-polyphonic-v2"))
    parser.add_argument("--formal-manifest", type=Path, default=Path(
        "apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl",
    ))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_preflight(
        args.root, args.formal_manifest, args.output or args.root / "gate-evidence",
    )
    print(json.dumps({
        "status": report["status"],
        "source_ancestor_audio_verified": report["training_source_ancestor_audio"]["derivatives_with_verified_source_audio"],
        "correction_contract_passed": report["deterministic_alignment_contract"]["deterministic_correction_contract_passed"],
        "pending_onsets": report["P1_manual_alignment"]["pending"],
        "pending_full_audio_views": report["P1_full_annotation_review"]["pending"],
        "remaining_launch_blockers": report["remaining_launch_blockers"],
        "CPU_training_started": report["CPU_training_started"],
        "GPU_training_started": report["GPU_training_started"],
    }))


if __name__ == "__main__":
    main()
