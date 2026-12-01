#!/usr/bin/env python3
"""Amend only time serialization in the preserved independent verifier."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-muted-v1"
ORIGINAL = ROOT / "scripts/verify-pitch-completion-v2-muted.py"


def main():
    source = ORIGINAL.read_text()
    before = '    times = [k / 200 for k in range(-38, 99)]'
    after = '    times = read(RUN / "plan.json")["envelope_centers"]'
    assert source.count(before) == 1
    plan = json.loads((RUN / "plan.json").read_text())
    original_sha = hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()
    assert original_sha == plan["artifact_sha256"][str(ORIGINAL.relative_to(ROOT))]
    amendment = {
        "kind": "independent-verifier-canonical-time-amendment",
        "original_sha256": original_sha,
        "amended_runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "replacement_before": before, "replacement_after": after,
        "reason": "k/200 and serialized k*0.005 can differ at half-sample rounding boundaries; use the frozen canonical centers.",
        "producer_or_audio_changes": False, "tolerance_changes": False, "metric_changes": False,
        "original_failure_log": "verification.log"}
    path = RUN / "verification-r2-amendment.json"
    assert not path.exists()
    path.write_text(json.dumps(amendment, indent=2) + "\n")
    namespace = {"__name__": "independent_muted_r2", "__file__": str(ORIGINAL)}
    exec(compile(source.replace(before, after), str(ORIGINAL), "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
