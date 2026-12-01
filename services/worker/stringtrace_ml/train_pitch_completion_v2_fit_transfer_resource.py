"""Preserve the resource failure and execute the unchanged paired study."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
from pathlib import Path
import resource
import shutil
import time

from .download_guitar_techs_polyphonic import PROJECT_ROOT, digests, project_path, write_json
from . import train_pitch_completion_v2_fit_transfer as original


DESTINATION = Path("apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1")
DOCUMENT = Path("pitch-completion-v2-fit-transfer-resource-amendment.md")
AUDITOR = Path("scripts/verify-pitch-completion-v2-fit-transfer.py")
PARENT_ARTIFACTS = (
    "commitment.json", "status.json", "execution.log",
    "reports/training.jsonl", "reports/resource-cleanup.json",
)


def freeze(destination: Path):
    parent = project_path(original.DESTINATION)
    state = original.read(parent / "status.json")
    if state["state"] != "failed" or state["internal_audio_opened"]:
        raise ValueError("Resource amendment requires the preserved pre-evaluation failure")
    if state["optimizer_steps"] != {"budget": 89, "budget_p1": 89}:
        raise ValueError("Unexpected failed execution budget")
    if "Paired study breached the free-space reserve" not in (parent / "execution.log").read_text():
        raise ValueError("Prior failure was not the observed disk reserve failure")
    if any((parent / f"{arm}-recovery.pt").exists() for arm in original.ARMS):
        raise ValueError("Prior run has a checkpoint; a new initialization is not the committed recovery")
    spec = copy.deepcopy(original.read(parent / "commitment.json"))
    source = project_path(PROJECT_ROOT / spec["source_run"])
    original.verify_commitment(source)
    if original.original_hashes(source) != spec["source_artifacts_sha256"]:
        raise ValueError("Original source evidence changed")
    if digests(Path(original.__file__))["sha256"] != spec["implementation_sha256"]:
        raise ValueError("Original study implementation changed")
    if digests(PROJECT_ROOT / original.DOCUMENT)["sha256"] != spec["preregistration_sha256"]:
        raise ValueError("Original preregistration changed")
    destination = project_path(destination)
    if destination.exists():
        raise FileExistsError("Resource-amended study already exists")
    minimum = 3 * 1024**3
    available = shutil.disk_usage(destination.parent).free
    if available < minimum:
        raise RuntimeError("Resource-amended study needs three GiB available before initialization")
    spec.update({
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "training_feature_cache_mib": 2048,
        "resource_amendment": {
            "document": str(DOCUMENT),
            "document_sha256": digests(PROJECT_ROOT / DOCUMENT)["sha256"],
            "implementation_sha256": digests(Path(__file__))["sha256"],
            "auditor_sha256": digests(PROJECT_ROOT / AUDITOR)["sha256"],
            "parent_run": str(original.DESTINATION),
            "parent_artifacts_sha256": {name: digests(parent / name)["sha256"] for name in PARENT_ARTIFACTS},
            "parent_steps_per_arm": state["optimizer_steps"],
            "parent_training_metrics_observed": False,
            "restart_reason": "pre-metric-resource-failure",
            "minimum_start_free_bytes": minimum,
            "free_bytes_at_freeze": available,
            "changed_execution_parameters": {"training_feature_cache_mib": {"before": 4096, "after": 2048}},
        },
    })
    destination.mkdir(parents=True)
    write_json(destination / "commitment.json", spec)
    print(json.dumps({"event": "resource-amendment-frozen", "feature_cache_mib": 2048,
                      "free_bytes": available, **spec["metadata"]}), flush=True)


class ResourceStudy(original.Study):
    def verify(self):
        super().verify()
        amendment = self.spec["resource_amendment"]
        if digests(Path(__file__))["sha256"] != amendment["implementation_sha256"]:
            raise ValueError("Resource wrapper changed after freeze")
        if digests(PROJECT_ROOT / DOCUMENT)["sha256"] != amendment["document_sha256"]:
            raise ValueError("Resource amendment changed after freeze")
        if digests(PROJECT_ROOT / AUDITOR)["sha256"] != amendment["auditor_sha256"]:
            raise ValueError("Result auditor changed after freeze")
        parent = project_path(PROJECT_ROOT / amendment["parent_run"])
        for name, expected in amendment["parent_artifacts_sha256"].items():
            if digests(parent / name)["sha256"] != expected:
                raise ValueError("Preserved resource failure changed")

    def event(self, stage, **values):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        available = shutil.disk_usage(self.run).free
        super().event(stage, peak_rss_bytes=peak, free_bytes=available, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("freeze", "run"))
    parser.add_argument("--run", type=Path, default=DESTINATION)
    args = parser.parse_args()
    destination = project_path(args.run)
    if args.phase == "freeze":
        freeze(destination)
        return
    with (destination / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (destination / "status.json").exists():
            raise SystemExit("Resource-amended study already started; do not repeat it")
        study = None
        try:
            study = ResourceStudy(destination)
            study.execute()
        except Exception as error:
            if study is not None:
                study.state["state"] = "failed"
                study.event("failed", failure_type=type(error).__name__)
            raise


if __name__ == "__main__":
    main()
