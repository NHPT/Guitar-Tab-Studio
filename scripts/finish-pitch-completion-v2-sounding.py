#!/usr/bin/env python3
"""Check deliverables and remove only this completed task's reproducible intermediates."""
# ruff: noqa: E402 -- establish the project package import path
import json
from pathlib import Path
import re
import shutil
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

RUN = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
FAILED = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1"


def main():
    verification = json.loads((RUN / "verification.json").read_text())
    assert verification["passed"]
    verify_sounding_contract(RUN)
    plan = json.loads((RUN / "plan.json").read_text())
    for path, expected in plan["artifacts_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected
    score = json.loads((RUN / "score-freeze.json").read_text())
    for name, expected in score["files"].items():
        assert digests(RUN / name)["sha256"] == expected
    assert score["plan_sha256"] == digests(RUN / "plan.json")["sha256"]
    controls = json.loads((RUN / "local-activity-controls.json").read_text())
    control_plan = json.loads((RUN / "local-activity-control-plan.json").read_text())
    assert controls["plan_sha256"] == digests(RUN / "local-activity-control-plan.json")["sha256"]
    assert control_plan["script_sha256"] == digests(ROOT / "scripts/audit-pitch-completion-v2-local-controls.py")["sha256"]
    report = ROOT / "pitch-completion-v2-sounding-result.md"
    svg = ROOT / "pitch-completion-v2-sounding-results.svg"
    png = ROOT / "pitch-completion-v2-sounding-results.png"
    text = report.read_text()
    links = re.findall(r"\]\(([^)]+)\)", text)
    for path in links:
        assert project_path(ROOT / path).is_file(), path
    tree = ElementTree.parse(svg)
    ids = {node.get("id") for node in tree.iter()}
    assert {"axes_1", "axes_2", "axes_3", "axes_4"} <= ids
    assert str(ROOT) not in svg.read_text() and str(ROOT) not in text
    from PIL import Image
    with Image.open(png) as image:
        dimensions = image.size
        assert dimensions[0] >= 1600 and dimensions[1] >= 1000
        image.verify()
    # Keep the failed registration, checksums, logs and producer snapshots.
    # The failed data itself is reproducible from preserved source inputs.
    old_plan = json.loads((FAILED / "plan.json").read_text())
    for name in ("correct-pitch-completion-v2-sounding.py", "verify-pitch-completion-v2-sounding.py"):
        assert digests(FAILED / "failed-producer-snapshot" / name)["sha256"] == old_plan["artifacts_sha256"][f"scripts/{name}"]
    obsolete = [
        FAILED / name for name in ("tracks.jsonl", "examples.jsonl", "event-ledger.jsonl",
                                   "group-changes.jsonl", "residual-groups.jsonl",
                                   "residual-targets.jsonl", "prediction-exclusions.jsonl")
    ]
    removed, total = [], 0
    for path in obsolete:
        path = project_path(path)
        if path.exists():
            size = path.stat().st_size
            removed.append({"path": str(path.relative_to(ROOT)), "bytes": size, **digests(path)})
            total += size
            path.unlink()
    write_json(FAILED / "failed-contract-status.json", {
        "valid_contract": False, "reason": "Producer omitted frozen example_id; independent verification failed at group 0",
        "successful_replacement": str(RUN.relative_to(ROOT)),
        "retained": "registration, contract hashes, summaries, error log and original producer scripts",
        "removed_reproducible_intermediates": removed,
    })
    for directory in (ROOT / ".tmp/sounding-v1-checks", ROOT / ".tmp/sounding-v1-plot"):
        directory = project_path(directory)
        if not directory.exists():
            continue
        if directory.name == "sounding-v1-checks":
            for path in directory.iterdir():
                assert digests(path) == digests(RUN / "logs" / path.name)
        else:
            assert all(p.name.startswith("fontlist-v") for p in directory.iterdir())
        size = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
        total += size
        shutil.rmtree(directory)
        removed.append({"path": str(directory.relative_to(ROOT)), "bytes": size})
    names = ("plan.json", "contract.json", "score-freeze.json", "verification.json",
             "local-activity-control-plan.json", "local-activity-controls.json")
    outputs = {str(path.relative_to(ROOT)): {"bytes": path.stat().st_size, **digests(path)}
               for path in (report, svg, png, *(RUN / name for name in names))}
    checks = {"passed": True, "original_inputs_and_model_hashes_unchanged": True,
              "report_local_links_checked": len(links), "scientific_plot_panels_checked": 4,
              "png_checked": True, "png_dimensions": list(dimensions),
              "report_and_svg_contain_no_physical_project_path": True,
              "removed_intermediates": removed, "cleanup_bytes": total, "outputs": outputs}
    write_json(RUN / "delivery-verification.json", checks)
    print(json.dumps({"passed": True, "report_links": len(links), "plot_panels": 4,
                      "cleanup_mib": round(total / 1024**2, 2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
