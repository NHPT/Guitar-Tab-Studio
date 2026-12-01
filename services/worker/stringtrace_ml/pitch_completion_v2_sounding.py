"""Versioned sounding semantics without changing any frozen v2 implementation."""
from __future__ import annotations

from bisect import bisect_left
import copy
import json
from pathlib import Path

from .download_guitar_techs_polyphonic import digests, project_path
from .pitch_completion_v2_inputs import excluded, group_indexes

SEMANTICS = "pitch-completion-v2-sounding-v1"
NODE_INTERVALS = {5: 24, 7: 19, 12: 12}


def natural_scope(track: dict) -> bool:
    return track["source"] == "AG-PT-set" and "naturalharmonics" in track["track_id"]


def resolve_event(track: dict, event: dict, evidence: dict | None = None) -> dict:
    """No fallback to a stopped-note formula for ambiguous harmonics."""
    result = copy.deepcopy(event)
    result["position_pitch"] = track["tuning"][event["string"] - 1] + event["fret"]
    technique = event.get("technique", "")
    if natural_scope(track):
        if technique != "harmonic" or event["fret"] not in NODE_INTERVALS or track.get("capo", 0):
            raise ValueError("Natural harmonic node semantics are ambiguous")
        theoretical = track["tuning"][event["string"] - 1] + NODE_INTERVALS[event["fret"]]
        result["harmonic_node"] = event["fret"]
        result["theoretical_sounding_pitch"] = theoretical
        supported = evidence is not None and evidence["supported"]
        if evidence is not None and evidence["theoretical_sounding_pitch"] != theoretical:
            raise ValueError("Evidence and physical node disagree")
        result["sounding_pitch"] = theoretical if supported else None
        result["pitch_semantics"] = "natural-node-spectral-supported" if supported else "unresolved-natural"
    elif "harmonic" in technique:
        result["sounding_pitch"] = None
        result["pitch_semantics"] = "unresolved-harmonic-order"
    else:
        # P1's native MIDI fields must not be derived again from its positions.
        result["sounding_pitch"] = event["pitch"]
        result["pitch_semantics"] = "native-p1-pitch" if track["p1_addition"] else "legacy-nonharmonic-nominal"
    if result["sounding_pitch"] is None:
        result["positive_label_valid"] = False
    else:
        result["pitch"] = result["sounding_pitch"]
    return result


def corrected_track(track: dict, evidence: dict[int, dict]) -> dict:
    result = copy.deepcopy(track)
    result["sounding_semantics"] = SEMANTICS
    result["events"] = [resolve_event(track, event, evidence.get(i)) for i, event in enumerate(track["events"])]
    intervals = list(result.get("unknown_string_intervals", []))
    intervals.extend([event["onset"], event["offset"]] for event in result["events"]
                     if event["sounding_pitch"] is None)
    result["unknown_string_intervals"] = intervals
    return result


def sounding_examples(track: dict, candidates: list[dict], recipe: dict) -> list[dict]:
    """Same fixed groups and reference assignment; corrected known pitch targets."""
    ranges = track.get("excluded_ranges", [])
    references = [e for e in track["events"] if not excluded(e["onset"], ranges)]
    valid = [i for i, e in enumerate(candidates) if not excluded(e["onset"], ranges)]
    eligible = [candidates[i] for i in valid]
    groups = group_indexes(eligible, recipe["candidate_group_tolerance"])
    onsets = [eligible[g[0]]["onset"] for g in groups]
    assigned: list[list[dict]] = [[] for _ in groups]
    for ids in group_indexes(references, recipe["candidate_group_tolerance"], distinct_strings=True):
        onset = references[ids[0]]["onset"]
        at = bisect_left(onsets, onset)
        nearby = [i for i in (at - 1, at) if 0 <= i < len(groups)]
        if nearby:
            nearest = min(nearby, key=lambda i: (abs(onsets[i] - onset), i))
            if abs(onsets[nearest] - onset) <= recipe["reference_match_tolerance"]:
                assigned[nearest].extend(references[i] for i in ids)
    result = []
    for group, reference in zip(groups, assigned):
        onset = float(eligible[group[0]]["onset"])
        pitches = {int(eligible[i]["pitch"]) for i in group}
        known = [e for e in reference if e["sounding_pitch"] is not None and e.get("positive_label_valid", True)]
        reference_pitches = {e["sounding_pitch"] for e in known}
        targets = reference_pitches - pitches
        unresolved = any(e["sounding_pitch"] is None for e in reference) or any(
            e["sounding_pitch"] is None and
            e["onset"] - recipe["reference_match_tolerance"] <= onset < e["offset"] + recipe["reference_match_tolerance"]
            for e in references)
        collision = len({e["string"] for e in reference}) != len(reference)
        in_range = all(recipe["pitch_min"] <= p <= recipe["pitch_max"] for p in reference_pitches)
        complete = track["label_policy"] == "complete"
        supervised = (complete or bool(known)) and in_range and len(targets) <= 6 and not collision and not unresolved
        durations = sorted(eligible[i]["offset"] - eligible[i]["onset"] for i in group)
        middle = len(durations) // 2
        duration = durations[middle] if len(durations) % 2 else sum(durations[middle - 1:middle + 1]) / 2
        result.append({
            "track_id": track["track_id"], "source": track["source"], "onset": onset,
            "candidate_indexes": [valid[i] for i in group], "candidate_pitches": sorted(pitches),
            "candidate_duration": duration,
            "target_pitches": sorted(targets) if in_range and len(targets) <= 6 and not unresolved else [],
            "completion_supervised": supervised, "auxiliary_only": False, "role": track["role"],
            "mask_reason": "unresolved-sounding-pitch" if unresolved else (
                "reference-string-collision" if collision else (
                    "unknown-label-region" if not complete and not known else (
                        "out-of-range-or-cardinality" if not in_range or len(targets) > 6 else None))),
        })
    return result


def verify_sounding_contract(run: Path) -> tuple[dict, dict, list[dict], list[dict], dict]:
    """This contract must not round-trip through schema-v1 TrackAnnotation."""
    run = project_path(run)
    report = json.loads((run / "contract.json").read_text())
    if report["sounding_semantics"] != SEMANTICS:
        raise ValueError("Unknown sounding semantics")
    for name, expected in report["files"].items():
        if digests(run / name)["sha256"] != expected:
            raise ValueError("Sounding contract file changed")
    tracks = [json.loads(x) for x in (run / "tracks.jsonl").read_text().splitlines()]
    for track in tracks:
        if track.get("sounding_semantics") != SEMANTICS:
            raise ValueError("Sounding fields lost through legacy serialization")
        for event in track["events"]:
            if "sounding_pitch" not in event or "pitch_semantics" not in event:
                raise ValueError("Sounding event fields are missing")
            if event["sounding_pitch"] is None:
                if event.get("positive_label_valid", True):
                    raise ValueError("Unresolved harmonic supplies positive supervision")
            elif event["pitch"] != event["sounding_pitch"]:
                raise ValueError("Model pitch differs from sounding pitch")
    return (report, json.loads((run / "recipe.json").read_text()), tracks,
            [json.loads(x) for x in (run / "examples.jsonl").read_text().splitlines()],
            json.loads((run / "sampling.json").read_text()))
