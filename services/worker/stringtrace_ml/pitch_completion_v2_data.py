"""Data contracts only; this module never loads a model or evaluation assets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

from .download_guitar_techs_polyphonic import project_path, write_json, digests
from .schema import STANDARD_TUNING_LIST


FORMAL_SHA256 = "cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d"
CONSUMED_KEY_SHA256 = "c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f"
GUITARSET_NAME = re.compile(r"^(\d\d)_([A-Za-z]+\d)-(\d+)-([A-G][b#]?)_(solo|comp)(?:-|$)")
AGPT_NAME = re.compile(r"^agpt-(.+)_(?:f|mf|p)_([A-Za-z0-9]+)_(\d{8})(?:-|$)")


def value_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def symbolic_identity(row: dict[str, object]) -> str:
    """Compare physical string/fret sequences even when old events lack pitch."""
    tuning = row.get("tuning", STANDARD_TUNING_LIST)
    if not isinstance(tuning, list) or len(tuning) != 6:
        raise ValueError("Symbolic identity requires six-string tuning")
    events = row.get("raw_events", row.get("events", []))
    if not isinstance(events, list):
        raise ValueError("Symbolic identity requires an event list")
    sequence = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Symbolic identity contains an invalid event")
        string, fret = event.get("string"), event.get("fret")
        if not isinstance(string, int) or not 1 <= string <= 6 or not isinstance(fret, int):
            raise ValueError("Symbolic identity has no physical string/fret position")
        pitch = event.get("pitch", tuning[string - 1] + fret)
        if pitch != tuning[string - 1] + fret:
            raise ValueError("Symbolic pitch differs from physical string/fret position")
        sequence.append([string, fret, pitch])
    return value_digest(sequence) if sequence else ""


def safe_zip_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Validate before reading or extracting; do not follow ZIP symlinks."""
    infos = archive.infolist()
    seen = set()
    total_size = 0
    for info in infos:
        path = PurePosixPath(info.filename)
        mode = info.external_attr >> 16
        if (
            "\\" in info.filename or "\x00" in info.filename or path.is_absolute()
            or ".." in path.parts or not path.parts or ":" in path.parts[0]
            or stat.S_ISLNK(mode) or info.flag_bits & 1
        ):
            raise ValueError("ZIP contains an unsafe, linked, or encrypted entry")
        name = path.as_posix().rstrip("/")
        if name in seen:
            raise ValueError("ZIP contains duplicate normalized member names")
        seen.add(name)
        total_size += info.file_size
        if info.file_size > 2 * 1024**3 or total_size > 16 * 1024**3:
            raise ValueError("ZIP expanded size exceeds the acquisition budget")
    return infos


def eligible_starting_pool(manifest: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    # Reconstruct the old boundary only. No v1 model, cache, or metric is used.
    from .candidate_margin import calibration_partition_digest, stratified_calibration_partition
    from .schema import TrackAnnotation

    manifest = project_path(manifest)
    if digests(manifest)["sha256"] != FORMAL_SHA256:
        raise ValueError("Formal manifest changed from the frozen input identity")
    annotations = []
    with manifest.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == "train":
                annotations.append(TrackAnnotation.from_dict(row))
    if len(annotations) != 997:
        raise ValueError("Frozen formal training population changed")
    partitionable = [row for row in annotations if row.group_id != "guitar-techs-P3"]
    selected, keys, _ = stratified_calibration_partition(
        partitionable, fraction=0.2, seed=20261122, stratify_by_group_datasets={"GuitarSet"},
    )
    if calibration_partition_digest(keys) != CONSUMED_KEY_SHA256:
        raise ValueError("Consumed partition commitment changed")
    consumed_ids = {partitionable[index].track_id for index in selected}
    pool = [row.to_dict() for row in annotations if row.track_id not in consumed_ids]
    if len(pool) != 729 or len(consumed_ids) != 268:
        raise ValueError("Old partition membership is not 729 / 268")
    return pool, {
        "formal_manifest_sha256": FORMAL_SHA256,
        "consumed_selected_key_sha256": CONSUMED_KEY_SHA256,
        "eligible_records": len(pool), "consumed_records": len(consumed_ids),
        "consumed_reclassified_to_training": False,
        "eligible_membership_sha256": value_digest(sorted(row["track_id"] for row in pool)),
    }


@dataclass
class Components:
    parents: list[int]

    def root(self, index: int) -> int:
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, left: int, right: int) -> None:
        left, right = self.root(left), self.root(right)
        self.parents[max(left, right)] = min(left, right)


def lineage_tokens(row: dict[str, object]) -> tuple[set[str], set[str]]:
    provenance = row.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("Record provenance must be an object")
    source = str(provenance.get("source_id", provenance.get("dataset", "unknown")))
    tokens = {f"group:{source}:{row['group_id']}"}
    present = set()
    for relation, keys in {
        "performer": ("performer_id", "player_id", "player"),
        "work": ("work_id", "piece_id", "song_id", "content_id"),
        "recording": ("recording_id",),
        "session": ("session_id",),
        "derivation": ("lineage_id", "derivation_id", "generator_recipe_sha256"),
    }.items():
        for key in keys:
            value = provenance.get(key)
            if value is not None and str(value).strip():
                tokens.add(f"{relation}:{source}:{value}")
                present.add(relation)
    for key, value in provenance.items():
        if isinstance(value, str) and value and (
            key.endswith("audio_sha256") or key in ("annotation_sha256", "source_midi_sha256")
        ):
            relation = "annotation" if key in ("annotation_sha256", "source_midi_sha256") else "audio"
            tokens.add(f"{relation}:{value}")
            present.add(relation)
    track_id = str(row["track_id"])
    if provenance.get("dataset") == "GuitarSet":
        match = GUITARSET_NAME.match(track_id)
        if match is None:
            raise ValueError("GuitarSet name cannot be resolved to its official piece identity")
        player, piece, tempo, key, arrangement = match.groups()
        # Tempo, player, and arrangement are variations of the same progression.
        tokens.add(f"work:{source}:{piece}:{key}")
        tokens.add(f"recording:{source}:{player}:{piece}:{tempo}:{key}:{arrangement}")
        present.update(("work", "recording"))
    elif provenance.get("dataset") == "AG-PT-set":
        match = AGPT_NAME.match(track_id)
        if match is not None:
            exercise, performer, date = match.groups()
            tokens.add(f"work:{source}:{exercise}")
            tokens.add(f"session:{source}:{performer}:{date}")
            present.update(("work", "session"))
    if provenance.get("dataset") == "Guitar-TECHS":
        content = provenance.get("source_label") or provenance.get("content_id")
        if content:
            tokens.add(f"work:{source}:{provenance.get('content_type', 'unknown')}:{content}")
            present.add("work")
    # Exact symbolic sequence identifies copied exercises despite different timing.
    sequence = symbolic_identity(row)
    if sequence:
        tokens.add(f"content-sequence:{sequence}")
    return tokens, present


def component_audit(rows: list[dict[str, object]], *, seed: int = 20261125) -> dict[str, object]:
    components = Components(list(range(len(rows))))
    owners: dict[str, int] = {}
    missing: Counter[str] = Counter()
    relations: Counter[str] = Counter()
    for index, row in enumerate(rows):
        tokens, present = lineage_tokens(row)
        for relation in ("performer", "work", "recording", "session", "derivation"):
            if relation not in present:
                missing[relation] += 1
        for token in sorted(tokens):
            relations[token.partition(":")[0]] += 1
            if token in owners:
                components.join(index, owners[token])
            else:
                owners[token] = index
    groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[components.root(index)].append(row)
    source_components: dict[str, list[int]] = defaultdict(list)
    for values in groups.values():
        counts = Counter(str(row["provenance"].get("dataset", "unknown")) for row in values)
        for source, count in counts.items():
            source_components[source].append(count)
    identities = {
        root: value_digest(sorted(str(row["track_id"]) for row in values))
        for root, values in groups.items()
    }
    ranked = sorted(groups, key=lambda root: value_digest([seed, identities[root]]))
    number = max(1, int(len(ranked) * 0.2 + 0.5)) if ranked else 0
    proposed = ranked[:number]
    # Feasibility proposal only. Never write training roles from a failed audit.
    selection_ids = {str(row["track_id"]) for root in proposed for row in groups[root]}
    train_counts: Counter[str] = Counter()
    selection_counts: Counter[str] = Counter()
    for row in rows:
        source = str(row["provenance"].get("dataset", "unknown"))
        (selection_counts if row["track_id"] in selection_ids else train_counts)[source] += 1
    failures = []
    if not proposed or number == len(groups):
        failures.append("no_nonempty_disjoint_train_and_internal_selection")
    guitarset_total = sum(source_components.get("GuitarSet", []))
    if guitarset_total and train_counts.get("GuitarSet", 0) / guitarset_total < 0.70:
        failures.append("proposal_cannot_retain_at_least_70_percent_guitarset_targets")
    if missing:
        failures.append("required_lineage_relations_not_fully_documented")
    return {
        "kind": "pitch-completion-v2-existing-pool-component-feasibility",
        "seed": seed, "records": len(rows), "components": len(groups),
        "component_membership_sha256": value_digest(sorted(identities.values())),
        "source_component_sizes": {key: sorted(value, reverse=True) for key, value in source_components.items()},
        "missing_relation_records": dict(missing),
        "join_relation_counts": dict(relations),
        "warnings": (
            ["guitarset_cannot_contribute_to_both_train_and_selection"]
            if len(source_components.get("GuitarSet", [])) == 1 else []
        ),
        "proposal": {
            "frozen": False, "selection_components": number,
            "train_source_records": dict(train_counts), "selection_source_records": dict(selection_counts),
            "selected_component_sha256": value_digest(sorted(identities[root] for root in proposed)),
        },
        "passed": not failures, "failures": failures,
        "model_metrics_observed": False, "protected_assets_opened": False,
        "note": "Aggregate data-feasibility evidence; no training or selection split has been admitted.",
    }


def cross_pool_audit(
    existing: list[dict[str, object]], additions: list[dict[str, object]],
) -> dict[str, object]:
    """Check declared asset hashes and canonical content; never open held-out audio."""
    owners: dict[str, set[str]] = defaultdict(set)
    identities_by_family: Counter[str] = Counter()
    for row in existing:
        provenance = row.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("Existing provenance must be an object")
        identities = {
            f"audio:{value}" for key, value in provenance.items()
            if isinstance(value, str) and value and (
                key.endswith("audio_sha256") or key == "mixture_sha256"
            )
        }
        midi = provenance.get("source_midi_sha256")
        if midi:
            identities.add(f"midi:{midi}")
        sequence = symbolic_identity(row)
        if sequence:
            identities.add("symbolic:" + sequence)
        for identity in identities:
            owners[identity].add("existing-development")
            identities_by_family[identity.partition(":")[0]] += 1
    role_counts: Counter[str] = Counter()
    for row in additions:
        role = row.get("proposed_role")
        if role == "quarantine-content-counterpart":
            continue
        if role not in ("P1-training-eligible", "P2-unread-gate"):
            raise ValueError("Unknown role in held-contract index")
        role_counts[role] += 1
        views = row.get("views")
        if not isinstance(views, list) or len(views) != 2:
            raise ValueError("Expected two audio views per underlying recording")
        identities = {
            "content:" + str(row["content_id"]),
            "recording:" + str(row["recording_id"]),
            "midi:" + str(row["midi_sha256"]),
            *("audio:" + str(view["audio_sha256"]) for view in views),
        }
        sequence = symbolic_identity(row)
        if sequence:
            identities.add("symbolic:" + sequence)
        for identity in identities:
            owners[identity].add(str(role))
    conflicts: Counter[str] = Counter()
    conflicting_roles: Counter[str] = Counter()
    for identity, roles in owners.items():
        # Existing and P1 are both development candidates; report their duplicates
        # too, so they cannot later be split into train and internal selection.
        if len(roles) > 1:
            conflicts[identity.partition(":")[0]] += 1
            conflicting_roles["|".join(sorted(roles))] += 1
    return {
        "kind": "pitch-completion-v2-cross-pool-identity-audit",
        "existing_records": len(existing), "addition_roles": dict(role_counts),
        "existing_identity_observations": dict(identities_by_family),
        "cross_role_conflicts_by_identity": dict(conflicts),
        "cross_role_conflicts_by_role_pair": dict(conflicting_roles),
        "declared_old_asset_hashes_used": True, "old_audio_rehashed_by_this_comparison": False,
        "new_hashes_source": "verified-archive-full-member-SHA256-index",
        "symbolic_identity": "ordered-physical-string-fret-derived-pitch-without-timing",
        "session_isolation": "unverified",
        "performer_independent_P2": False,
        "identity_gate_passed": not conflicts,
        "G1_passed": False, "training_permitted": False,
        "P2_quality_metrics_observed": False, "model_metrics_observed": False,
        "protected_assets_opened": False,
    }


def joint_development_rows(
    existing: list[dict[str, object]], additions: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Alias the verified official source, then join P1 views as one recording."""
    sources = {
        str(row["provenance"]["source_id"]) for row in existing
        if row["provenance"].get("dataset") == "Guitar-TECHS"
    }
    if len(sources) != 1:
        raise ValueError("The old Guitar-TECHS source namespace must be unambiguous")
    source = next(iter(sources))
    result = list(existing)
    for row in additions:
        if row["proposed_role"] != "P1-training-eligible":
            continue
        provenance = row.get("provenance", {})
        if (
            provenance.get("source_id") != "guitar-techs-zenodo-14963133"
            or provenance.get("license") != "CC-BY-4.0"
            or row.get("performer_id") != "P1"
        ):
            raise ValueError("New development input lacks the approved P1 source lineage")
        views = row["views"]
        result.append({
            "track_id": row["recording_id"], "group_id": "guitar-techs-P1",
            "tuning": row["tuning"], "events": row["raw_events"],
            "provenance": {
                "dataset": "Guitar-TECHS", "source_id": source, "player": "P1",
                "source_record_identity": "zenodo:14963133",
                "content_type": str(row["content_id"]).partition(":")[0],
                "content_id": row["content_id"], "recording_id": row["recording_id"],
                "session_id": row["session_id"],
                "source_midi_sha256": row["midi_sha256"],
                **{f"{view['modality']}_audio_sha256": view["audio_sha256"] for view in views},
            },
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--additions", type=Path)
    parser.add_argument("--cross-pool-report", type=Path)
    args = parser.parse_args()
    rows, commitment = eligible_starting_pool(args.formal_manifest)
    report = {**component_audit(rows), "old_partition": commitment}
    write_json(args.report, report)
    if args.additions or args.cross_pool_report:
        if not args.additions or not args.cross_pool_report:
            parser.error("--additions and --cross-pool-report must be supplied together")
        addition_path = project_path(args.additions)
        additions = [
            json.loads(line) for line in addition_path.read_text().splitlines() if line.strip()
        ]
        cross = {
            **cross_pool_audit(rows, additions),
            "old_partition": commitment,
            "addition_index_sha256": digests(addition_path)["sha256"],
            "joint_development_component_audit": component_audit(
                joint_development_rows(rows, additions),
            ),
        }
        write_json(args.cross_pool_report, cross)
    print(json.dumps({key: report[key] for key in ("records", "components", "passed", "failures")}))


if __name__ == "__main__":
    main()
