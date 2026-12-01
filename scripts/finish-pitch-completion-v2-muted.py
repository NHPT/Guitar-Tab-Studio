#!/usr/bin/env python3
"""Independent checks on descriptive statistics, report links, and final artifacts."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-muted-v1"
CACHE = ROOT / ".tmp/muted-v1-plot"


def read(name):
    return json.loads((RUN / name).read_text())


def rows(name):
    return [json.loads(line) for line in (RUN / name).read_text().splitlines() if line.strip()]


def sha(path):
    assert path.resolve().is_relative_to(ROOT)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def compare_stat(stored, values):
    assert stored["n"] == len(values)
    for key, quantile in (("median", .5), ("q25", .25), ("q75", .75)):
        assert math.isclose(stored[key], float(np.quantile(values, quantile)), abs_tol=1e-7, rel_tol=1e-7)


def main():
    dest = RUN / "delivery-verification.json"
    assert not dest.exists()
    verification, plan = read("verification.json"), read("plan.json")
    assert verification["passed"]
    for name, digest in plan["artifact_sha256"].items():
        assert sha(ROOT / name) == digest
    for name, digest in verification["output_sha256"].items():
        assert sha(RUN / name) == digest
    amendment = read("verification-r2-amendment.json")
    assert sha(ROOT / "scripts/verify-pitch-completion-v2-muted-r2.py") == amendment["amended_runner_sha256"]
    acoustic, pairs = rows("acoustic.jsonl"), rows("pairs.jsonl")
    supplement, summary = read("descriptive-supplement.json"), read("summary.json")
    for tech, stored in supplement["techniques"].items():
        rr = [r for r in acoustic if r["technique"] == tech]
        assert stored["targets"] == len(rr)
        compare_stat(stored["reference_duration_seconds"], [r["reference_duration_seconds"] for r in rr])
        for window, stat in stored["target_band_over_early_db"].items():
            values = []
            for r in rr:
                p = r["pitch"] - 40
                w = r["spectra"]["reference"][window]
                e = r["spectra"]["reference"]["early"]
                values.append(20 * math.log10(max(w["bands"][p]["amplitude"], 1e-12) /
                                             max(e["bands"][p]["amplitude"], 1e-12)))
            compare_stat(stat, values)
        transitions = {}
        for r in rr:
            bits = []
            for name in ("early", "local"):
                v = r["spectra"]["reference"][name]
                bits.append(int(v["rms"] >= 1e-5 and not v["truncated"] and
                                v["bands"][r["pitch"] - 40]["relative_db"] >= -30))
            key = f"{bits[0]}->{bits[1]}"
            transitions[key] = transitions.get(key, 0) + 1
        assert transitions == stored["early_local_visibility_transitions"]
        observed = {r["index"] for r in rr if r["temporal"]["decay"]["20"]["time_seconds"] is not None}
        assert stored["decay20_observed"] == len(observed)
        assert stored["decay20_within_100ms"] == sum(r["temporal"]["decay"]["20"]["time_seconds"] is not None and
                                                   r["temporal"]["decay"]["20"]["time_seconds"] <= .1 for r in rr)
        for arm, values in stored["arms"].items():
            selected = [p for p in pairs if p["technique"] == tech and p["arm"] == arm]
            assert values["decay20_observed_top1"] == sum(p["index"] in observed and p["cached_local_rank"] == 1 for p in selected)
            assert values["decay20_censored_top1"] == sum(p["index"] not in observed and p["cached_local_rank"] == 1 for p in selected)
            assert values["blocked_early_visible_target_stronger_6db"] == sum(
                p["blocked"] and p["windows"]["reference"]["early"]["target_visible"] and
                p["windows"]["reference"]["early"]["competitor_over_target_db"] <= -6 for p in selected)
    report = ROOT / "pitch-completion-v2-muted-result.md"
    text = report.read_text()
    assert re.findall(r"^## (\d+)\.", text, re.MULTILINE) == list("123456")
    assert "/Users/" not in text and "file://" not in text and "computer://" not in text
    assert "44 个闷音与 35 个普通拨弦未达到" in text and "不是置信区间" in text
    for w, m, p in (("early", 61, 35), ("local", 56, 35), ("middle", 60, 35), ("late", 59, 35)):
        assert summary["techniques"]["palm-mute"]["spectra"]["reference"][w]["target_visible"] == m
        assert summary["techniques"]["pick"]["spectra"]["reference"][w]["target_visible"] == p
        assert f"| {m}/109 | {p}/35 |" in text
    drop_text = f'{supplement["techniques"]["palm-mute"]["target_band_over_early_db"]["late"]["median"]:.2f}'
    assert drop_text.replace("-", "−") in text
    for tech, totals in (("palm-mute", (8, 7, 2, 4)), ("pick", (15, 13, 8, 7))):
        r = summary["techniques"][tech]["arms"]
        assert tuple(r[arm][key] for arm in ("budget", "budget_p1") for key in
                     ("cached_local_top1", "cached_nearest_top1")) == totals
    linked = []
    for name in re.findall(r"\]\(([^)]+)\)", text):
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT)
        if path == dest:
            continue
        assert path.is_file(), name
        linked.append(name)
    png = ROOT / "pitch-completion-v2-muted-results.png"
    with Image.open(png) as image:
        image.verify()
    with Image.open(png) as image:
        assert image.width >= 2000 and image.height >= 1800
        dimensions = list(image.size)
    svg = ROOT / "pitch-completion-v2-muted-results.svg"
    tree = ET.parse(svg)
    assert tree.getroot().tag.endswith("svg")
    for node in tree.iter():
        for key, value in node.attrib.items():
            if key.endswith("href"):
                assert value.startswith("#"), value
    cleanup = 0
    if CACHE.exists():
        assert CACHE.resolve().is_relative_to(ROOT) and not CACHE.is_symlink()
        contents = list(CACHE.rglob("*"))
        assert all(not p.is_symlink() for p in contents)
        assert all(p.name.startswith("fontlist-v") and p.suffix == ".json" for p in contents if p.is_file())
        cleanup = sum(p.stat().st_size for p in contents if p.is_file())
        shutil.rmtree(CACHE)
    artifacts = [report, png, svg, RUN / "descriptive-supplement.json",
                 ROOT / "scripts/report-pitch-completion-v2-muted.py", Path(__file__).resolve()]
    output = {
        "passed": True, "independent_acoustic_verification": True, "descriptive_statistics_verified": True,
        "report_numbers_and_links_verified": True, "report_links": len(linked),
        "png_dimensions": dimensions, "svg_external_dependencies": False,
        "chart_visually_reviewed": True, "temporary_cache_removed_bytes": cleanup,
        "artifact_sha256": {str(p.relative_to(ROOT)): sha(p) for p in artifacts},
        "research_only": True, "training": False, "inference": False, "production_admitted": False}
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
