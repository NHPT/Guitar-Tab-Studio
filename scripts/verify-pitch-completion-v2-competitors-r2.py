#!/usr/bin/env python3
"""Repair only the verifier's cache-population check; preserve registered source."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json  # noqa: E402

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
ORIGINAL = ROOT / "scripts/verify-pitch-completion-v2-competitors.py"


def main():
    plan = json.loads((RUN / "plan.json").read_text())
    assert digests(ORIGINAL)["sha256"] == plan["artifact_sha256"][str(ORIGINAL.relative_to(ROOT))]
    amendment = RUN / "verification-r2-amendment.json"
    assert not amendment.exists(), "Preserve registered verification repair"
    write_json(amendment, {
        "reason": "Producer hashes all sampled candidate tracks; original verifier's lazy annotations "
                  "loaded only positive-target and complete-label tracks for its final population assertion.",
        "metric_or_output_changed": False,
        "original_verifier_sha256": digests(ORIGINAL)["sha256"],
        "repair_sha256": digests(Path(__file__).resolve())["sha256"],
        "replacement": "independently hash every sampled candidate track, rather than compare a lazy cache size",
    })
    examples = [json.loads(line) for line in (SOURCE / "examples.jsonl").open()]
    tracks = {t["track_id"]: t for t in (json.loads(line) for line in (SOURCE / "tracks.jsonl").open())}
    ids = {i for values in plan["subsets"].values() for i in values}
    track_ids = {examples[i]["track_id"] for i in ids}
    for tid in track_ids:
        track = tracks[tid]
        assert digests(project_path(ROOT / track["candidate_cache"]))["sha256"] == track["candidate_sha256"]
    source = ORIGINAL.read_text()
    old = '    assert summary["candidate_tracks_verified"] == len(candidates)'
    new = '    assert summary["candidate_tracks_verified"] == all_sampled_candidate_tracks_verified'
    assert source.count(old) == 1
    namespace = {"__name__": "__main__", "__file__": str(ORIGINAL),
                 "all_sampled_candidate_tracks_verified": len(track_ids)}
    exec(compile(source.replace(old, new), str(ORIGINAL), "exec"), namespace)


if __name__ == "__main__":
    main()
