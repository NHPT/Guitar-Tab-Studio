#!/usr/bin/env python3
"""Independently check supplementary summaries, report assets and task-only cleanup."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"


def safe(path):
    p = path.resolve()
    assert p.is_relative_to(ROOT)
    return p


def sha(path):
    h = hashlib.sha256()
    with safe(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(safe(path).read_text())


def lines(path):
    return [json.loads(line) for line in safe(path).read_text().splitlines()]


def main():
    verification = read(RUN / "verification.json")
    assert verification["passed"]
    for name, digest in verification["output_sha256"].items():
        assert sha(RUN / name) == digest
    plan = read(RUN / "plan.json")
    for name, digest in plan["artifact_sha256"].items():
        assert sha(ROOT / name) == digest
    amendment = read(RUN / "verification-r2-amendment.json")
    assert sha(ROOT / "scripts/verify-pitch-completion-v2-competitors-r2.py") == amendment["repair_sha256"]
    targets = lines(RUN / "targets.jsonl")
    acoustic = {a["index"]: a["windows"] for a in lines(RUN / "acoustic.jsonl")}
    tracks = {t["track_id"]: t for t in lines(SOURCE / "tracks.jsonl")}
    supplement = read(RUN / "descriptive-supplement.json")
    for arm in ("budget", "budget_p1"):
        selected = [r for r in targets if r["arm"] == arm and r["subset"] == "internal"]
        expected = supplement["arms"][arm]
        assert expected["targets"] == len(selected) == 150
        visible_count = 0
        causes = Counter()
        tech = {}
        visible_harmonic = 0
        exemplars = {}
        for r in selected:
            post = acoustic[r["index"]]["post"]
            visible = post["rms"] >= 1e-5 and post["bands"][r["pitch"] - 40]["relative_db"] >= -30
            visible_count += visible
            relations = r["competitors"][0]["harmonic_relations"]
            if r["blocked"]:
                if any(h["source"] == "reference_activity" for h in relations):
                    causes["blocked_reference_harmonic"] += 1
                elif relations:
                    causes["blocked_candidate_only_harmonic"] += 1
                else:
                    causes["blocked_without_harmonic"] += 1
                visible_harmonic += bool(relations) and r["strongest_acoustic"]["visible_band_energy"]
            label = "+".join(sorted(set(tracks[r["track_id"]]["events"][i].get("technique", "unknown")
                                        for i in r["target_state"]["assigned_event_ids"])))
            v = tech.setdefault(label, Counter(targets=0, blocked=0, visible_competitor=0,
                                              target_visible=0, blocked_target_visible=0))
            v["targets"] += 1
            v["blocked"] += r["blocked"]
            v["visible_competitor"] += r["strongest_acoustic"]["visible_band_energy"]
            v["target_visible"] += visible
            v["blocked_target_visible"] += r["blocked"] and visible
            key = (r["blocked"], r["strongest_acoustic"]["visible_band_energy"])
            if key not in exemplars or (r["index"], r["pitch"]) < (exemplars[key]["index"], exemplars[key]["pitch"]):
                exemplars[key] = r
        assert expected["target_visible"] == visible_count
        for k in ("blocked_reference_harmonic", "blocked_candidate_only_harmonic", "blocked_without_harmonic"):
            assert expected[k] == causes[k]
        assert expected["blocked_visible_harmonic"] == visible_harmonic
        assert expected["techniques"] == {k: dict(v) for k, v in tech.items()}
        for case in expected["cases"]:
            r = exemplars[(case["blocked"], case["visible_competitor"])]
            assert case["index"] == r["index"] and case["target"] == r["pitch"]
            q = r["competitors"][0]["pitch"]
            assert case["competitor"] == q
            assert case["target_score"] == r["score"]
            assert case["competitor_score"] == r["competitors"][0]["dense_score"]
            bands = acoustic[r["index"]]["post"]["bands"]
            ratio = 20 * math.log10(max(bands[q - 40]["amplitude"], 1e-12) /
                                   max(bands[r["pitch"] - 40]["amplitude"], 1e-12))
            assert math.isclose(case["competitor_to_target_db"], ratio)
        assert len(expected["cases"]) == len(exemplars)
    report_path = ROOT / "pitch-completion-v2-competitor-result.md"
    report = safe(report_path).read_text()
    destinations = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", report)
    for destination in destinations:
        assert safe(ROOT / destination).is_file(), destination
    assert len(re.findall(r"^## \d+\.", report, re.MULTILINE)) == 7
    png = safe(ROOT / "pitch-completion-v2-competitor-results.png")
    svg = safe(ROOT / "pitch-completion-v2-competitor-results.svg")
    with png.open("rb") as stream:
        header = stream.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    dimensions = struct.unpack(">II", header[16:24])
    assert dimensions == (2040, 1410)
    tree = ET.fromstring(svg.read_text())
    assert tree.tag.endswith("svg")
    assert all(s in svg.read_text() for s in (
        "Training complete labels", "GuitarSet", "Internal", "Complete labels"))
    for content in (report, svg.read_text()):
        assert str(ROOT) not in content
        assert not re.search(r"(?:file|computer)://|/Users/|[A-Z]:\\\\", content)
    cache = ROOT / ".tmp/competitor-v1-plot"
    cleanup = dict(files=0, bytes=0)
    if cache.exists():
        cache = safe(cache)
        for p in cache.rglob("*"):
            p = safe(p)
            if p.is_file():
                cleanup["files"] += 1
                cleanup["bytes"] += p.stat().st_size
        shutil.rmtree(cache)
    assets = [report_path, png, svg, ROOT / "scripts/report-pitch-completion-v2-competitors.py",
              Path(__file__).resolve(), RUN / "descriptive-supplement.json", RUN / "verification-r2-amendment.json"]
    result = dict(passed=True, independent_supplement_verified=True, linked_files=len(destinations),
                  plot_panels=4, png_dimensions=list(dimensions), report_and_plot_paths_private=True,
                  task_only_cleanup=cleanup, files_sha256={str(p.relative_to(ROOT)): sha(p) for p in assets})
    safe(RUN / "delivery-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
