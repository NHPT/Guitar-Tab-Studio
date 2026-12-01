#!/usr/bin/env python3
"""Independently verify band-intervention summaries and report exports."""
# ruff: noqa: E402
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

BASE = ROOT / "apps/api/data/training"
RUN = BASE / "pitch-completion-v2-band-intervention-v1"
FRAME = BASE / "pitch-completion-v2-frames-v1"
MUTED = BASE / "pitch-completion-v2-muted-v1"
SOURCE = BASE / "pitch-completion-v2-sounding-v1-r2"
REPORT = ROOT / "pitch-completion-v2-band-intervention-result.md"
FIGURE = ROOT / "pitch-completion-v2-band-intervention-results.png"
SVG = ROOT / "pitch-completion-v2-band-intervention-results.svg"
ARMS = ("budget", "budget_p1")
VARIANTS = (
    "target_fundamental", "target_harmonics", "target_all",
    "competitor_fundamental", "competitor_harmonics", "competitor_all",
    "target_unique", "competitor_unique", "shared",
    "target_all_pre", "competitor_all_pre",
)
MAIN = VARIANTS[:6]


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frozen(plan):
    for path, expected in plan["artifact_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected, path


def distribution(values):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"n": 0}
    return {
        "n": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
        "p10": float(np.quantile(array, .1)), "p25": float(np.quantile(array, .25)),
        "p75": float(np.quantile(array, .75)), "p90": float(np.quantile(array, .9)),
    }


def rank(values, example, target):
    permitted = [pitch for pitch in range(40, 89)
                 if pitch not in example["candidate_pitches"]
                 and (pitch == target or pitch not in example["target_pitches"])]
    return sorted(permitted, key=lambda pitch: (-float(values[pitch - 40]), pitch)).index(target) + 1


def decode(raw, cardinality, example, threshold):
    count = int(np.argmax(cardinality))
    joint = raw * (1 - cardinality[0])
    available = [pitch for pitch in range(40, 89)
                 if pitch not in example["candidate_pitches"]]
    order = sorted(available, key=lambda pitch: (-float(joint[pitch - 40]), pitch))
    return [pitch for pitch in order[:count] if joint[pitch - 40] >= threshold]


def summarize_targets(records):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            result[arm][technique] = {}
            for variant in VARIANTS:
                selected = [row for row in records
                            if row["arm"] == arm and row["variant"] == variant
                            and (technique == "all" or row["technique"] == technique)]
                result[arm][technique][variant] = {
                    "targets": len(selected),
                    "target_delta": distribution([row["target_delta"] for row in selected]),
                    "competitor_delta": distribution(
                        [row["competitor_delta"] for row in selected]),
                    "specificity_delta": distribution(
                        [row["specificity_delta"] for row in selected]),
                    "target_decreased_more": sum(
                        row["specificity_delta"] < 0 for row in selected),
                    "target_abs_change_ge_005": sum(
                        abs(row["target_delta"]) >= .05 for row in selected),
                    "competitor_abs_change_ge_005": sum(
                        abs(row["competitor_delta"]) >= .05 for row in selected),
                    "rank_improved": sum(
                        row["variant_rank"] < row["baseline_rank"] for row in selected),
                    "rank_worsened": sum(
                        row["variant_rank"] > row["baseline_rank"] for row in selected),
                    "baseline_top1": sum(row["baseline_rank"] == 1 for row in selected),
                    "variant_top1": sum(row["variant_rank"] == 1 for row in selected),
                    "baseline_target_decoded": sum(
                        row["baseline_target_decoded"] for row in selected),
                    "variant_target_decoded": sum(
                        row["variant_target_decoded"] for row in selected),
                    "count_changed": sum(
                        row["baseline_count"] != row["variant_count"] for row in selected),
                    "completion_target_delta": distribution(
                        [row["completion_target_delta"] for row in selected]),
                    "completion_competitor_delta": distribution(
                        [row["completion_competitor_delta"] for row in selected]),
                }
    return result


def assert_value(actual, expected):
    if isinstance(expected, float):
        assert abs(actual - expected) < 1e-7
    else:
        assert actual == expected


def main():
    assert not (RUN / "delivery-verification.json").exists()
    plan, inference, summary, verification = (
        read(RUN / name) for name in
        ("plan.json", "inference.json", "summary.json", "verification.json"))
    assert inference["passed"] and verification["passed"]
    frozen(plan)
    for name, expected in {**inference["output_sha256"], **summary["output_sha256"]}.items():
        assert digests(RUN / name)["sha256"] == expected
    _, _, _, examples, _ = verify_sounding_contract(SOURCE)
    output, baseline = {}, {}
    for arm in ARMS:
        with np.load(RUN / f"{arm}.npz", allow_pickle=False) as source:
            output[arm] = {key: np.asarray(source[key]) for key in source.files}
        with np.load(FRAME / f"{arm}.npz", allow_pickle=False) as source:
            baseline[arm] = {key: np.asarray(source[key]) for key in source.files}
    baseline_position = {int(index): pos for pos, index in enumerate(baseline["budget"]["ids"])}
    output_position = {index: pos for pos, index in enumerate(plan["reliable_target_ids"])}
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    competitors = {(row["arm"], row["index"]): row["competitor"]
                   for row in rows(MUTED / "pairs.jsonl")}
    times = baseline["budget"]["times"]
    stored_records = rows(RUN / "targets.jsonl")
    stored = {(row["index"], row["arm"], row["variant"]): row for row in stored_records}
    assert len(stored) == 147 * 2 * 11
    recomputed = []
    for index in plan["reliable_target_ids"]:
        example = examples[index]
        target = example["target_pitches"][0]
        anchor = acoustic[index]["reference_group_delta_seconds"] + \
            acoustic[index]["temporal"]["attack_proxy_seconds"]
        frames = np.flatnonzero((times - anchor >= 0) & (times - anchor <= .08))
        for arm in ARMS:
            competitor = competitors[(arm, index)]
            baseline_pos, output_pos = baseline_position[index], output_position[index]
            base_score = baseline[arm]["pitch"][baseline_pos, frames].mean(0)
            base_completion = baseline[arm]["raw"][baseline_pos]
            base_cardinality = baseline[arm]["cardinality"][baseline_pos]
            base_decoded = decode(base_completion, base_cardinality, example, plan["threshold"])
            for variant_pos, variant in enumerate(VARIANTS):
                changed = output[arm]["pitch"][output_pos, variant_pos, frames].mean(0)
                completion = output[arm]["completion"][output_pos, variant_pos]
                cardinality = output[arm]["cardinality"][output_pos, variant_pos]
                decoded = decode(completion, cardinality, example, plan["threshold"])
                target_delta = float(changed[target - 40] - base_score[target - 40])
                competitor_delta = float(
                    changed[competitor - 40] - base_score[competitor - 40])
                row = {
                    "index": index, "arm": arm, "variant": variant,
                    "technique": acoustic[index]["technique"],
                    "target": target, "competitor": competitor,
                    "anchor_seconds": anchor, "frames": frames.tolist(),
                    "baseline_target": float(base_score[target - 40]),
                    "variant_target": float(changed[target - 40]),
                    "target_delta": target_delta,
                    "baseline_competitor": float(base_score[competitor - 40]),
                    "variant_competitor": float(changed[competitor - 40]),
                    "competitor_delta": competitor_delta,
                    "specificity_delta": target_delta - competitor_delta,
                    "baseline_rank": rank(base_score, example, target),
                    "variant_rank": rank(changed, example, target),
                    "completion_target_delta": float(
                        completion[target - 40] - base_completion[target - 40]),
                    "completion_competitor_delta": float(
                        completion[competitor - 40] - base_completion[competitor - 40]),
                    "baseline_count": int(np.argmax(base_cardinality)),
                    "variant_count": int(np.argmax(cardinality)),
                    "baseline_decoded": base_decoded,
                    "variant_decoded": decoded,
                    "baseline_target_decoded": target in base_decoded,
                    "variant_target_decoded": target in decoded,
                }
                expected = stored[(index, arm, variant)]
                assert row.keys() == expected.keys()
                for key, value in row.items():
                    assert_value(value, expected[key])
                recomputed.append(row)
    assert summarize_targets(recomputed) == summary["target_summary"]
    diagnostic_rows = rows(RUN / "diagnostics.jsonl")
    diagnostic_keys = set()
    for row in diagnostic_rows:
        key = (row["arm"], row["position"], row["variant"])
        assert key not in diagnostic_keys
        diagnostic_keys.add(key)
        index = plan["reliable_target_ids"][row["position"]]
        assert row["index"] == index
        assert row["variant_position"] == VARIANTS.index(row["variant"])
        assert row["target"] == examples[index]["target_pitches"][0]
        assert row["competitor"] == competitors[(row["arm"], index)]
        expected_anchor = (acoustic[index]["reference_group_delta_seconds"] +
                           acoustic[index]["temporal"]["attack_proxy_seconds"])
        assert row["anchor_seconds"] == expected_anchor
        if row["empty_mask"]:
            variant_pos = VARIANTS.index(row["variant"])
            output_pos, baseline_pos = output_position[index], baseline_position[index]
            for tensor, baseline_tensor in (
                ("pitch", "pitch"), ("completion", "raw"), ("cardinality", "cardinality")):
                error = float(np.max(np.abs(
                    output[row["arm"]][tensor][output_pos, variant_pos] -
                    baseline[row["arm"]][baseline_tensor][baseline_pos])))
                assert error <= plan["identity_tolerance"]
    assert len(diagnostic_keys) == 147 * 2 * 11
    diagnostics = {}
    for arm in ARMS:
        diagnostics[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            diagnostics[arm][technique] = {}
            ids = {index for index in plan["reliable_target_ids"]
                   if technique == "all" or acoustic[index]["technique"] == technique}
            for variant in VARIANTS:
                selected = [row for row in diagnostic_rows
                            if row["arm"] == arm and row["variant"] == variant
                            and row["index"] in ids]
                diagnostics[arm][technique][variant] = {
                    "records": len(selected),
                    "empty_masks": sum(row["empty_mask"] for row in selected),
                    "frequency_bins": distribution(
                        [sum(row["masked_frequency_bins"]) for row in selected]),
                    "complex_cells": distribution(
                        [sum(row["complex_cells"]) for row in selected]),
                    "fallback_harmonics": distribution(
                        [sum(row["fallback_harmonics"]) for row in selected]),
                    "removed_power_fraction_mean": distribution(
                        [float(np.mean(row["removed_power_fraction"])) for row in selected]),
                    "feature_mean_abs_change": distribution(
                        [row["feature_mean_abs_change"] for row in selected]),
                    "feature_max_abs_change": distribution(
                        [row["feature_max_abs_change"] for row in selected]),
                }
    assert diagnostics == summary["diagnostics"]
    contrasts = {}
    for arm in ARMS:
        contrasts[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            selected = [row for row in recomputed if row["arm"] == arm
                        and (technique == "all" or row["technique"] == technique)]
            by_key = {(row["index"], row["variant"]): row for row in selected}
            ids = sorted({row["index"] for row in selected})
            cross = [by_key[(index, "target_all")]["specificity_delta"] -
                     by_key[(index, "competitor_all")]["specificity_delta"]
                     for index in ids]
            target_time = [by_key[(index, "target_all")]["specificity_delta"] -
                           by_key[(index, "target_all_pre")]["specificity_delta"]
                           for index in ids]
            competitor_time = [by_key[(index, "competitor_all")]["specificity_delta"] -
                               by_key[(index, "competitor_all_pre")]["specificity_delta"]
                               for index in ids]
            contrasts[arm][technique] = {
                "target_minus_competitor_selectivity": distribution(cross),
                "correct_direction": sum(value < 0 for value in cross),
                "target_attack_minus_pre": distribution(target_time),
                "competitor_attack_minus_pre": distribution(competitor_time),
            }
    assert contrasts == summary["contrasts"]
    text = REPORT.read_text()
    assert "/Users/" not in text and "file://" not in text and "computer://" not in text
    links = re.findall(r"\]\(([^)]+)\)", text)
    for link in links:
        target = (ROOT / link).resolve()
        assert target.is_relative_to(ROOT) and target.is_file(), link
    arm_labels = {"budget": "固定预算", "budget_p1": "固定预算＋P1"}
    variant_labels = {
        "target_fundamental": "目标基频", "target_harmonics": "目标谐波",
        "target_all": "目标全部", "competitor_fundamental": "竞争音基频",
        "competitor_harmonics": "竞争音谐波", "competitor_all": "竞争音全部",
        "target_unique": "目标独有", "competitor_unique": "竞争音独有",
        "shared": "共享频带",
    }
    muted = summary["target_summary"]
    for arm, arm_label in arm_labels.items():
        for variant in MAIN:
            value = muted[arm]["palm-mute"][variant]
            row = (
                f"|{arm_label}|{variant_labels[variant]}|"
                f"{value['target_delta']['p10']:+.3f} / "
                f"{value['target_delta']['median']:+.3f} / "
                f"{value['target_delta']['p90']:+.3f}|"
                f"{value['competitor_delta']['p10']:+.3f} / "
                f"{value['competitor_delta']['median']:+.3f} / "
                f"{value['competitor_delta']['p90']:+.3f}|"
                f"{value['specificity_delta']['p10']:+.3f} / "
                f"{value['specificity_delta']['median']:+.3f} / "
                f"{value['specificity_delta']['p90']:+.3f}|"
                f"{value['target_decreased_more']}/109|"
                f"{value['target_abs_change_ge_005']} / "
                f"{value['competitor_abs_change_ge_005']}|"
                f"{value['rank_improved']} / {value['rank_worsened']}|"
                f"{value['baseline_top1']}→{value['variant_top1']}|")
            assert row in text
        contrast = summary["contrasts"][arm]["palm-mute"]
        contrast_row = (
            f"|{arm_label}|"
            f"{muted[arm]['palm-mute']['target_all']['specificity_delta']['median']:+.4f}|"
            f"{muted[arm]['palm-mute']['competitor_all']['specificity_delta']['median']:+.4f}|"
            f"{contrast['target_minus_competitor_selectivity']['median']:+.4f}|"
            f"{contrast['correct_direction']}/109|"
            f"{contrast['target_attack_minus_pre']['median']:+.4f}|"
            f"{contrast['competitor_attack_minus_pre']['median']:+.4f}|")
        assert contrast_row in text
        for variant in ("target_unique", "competitor_unique", "shared"):
            value = muted[arm]["palm-mute"][variant]
            diagnostic = summary["diagnostics"][arm]["palm-mute"][variant]
            unique_row = (
                f"|{arm_label}|{variant_labels[variant]}|"
                f"{value['specificity_delta']['median']:+.4f}|"
                f"{100 * diagnostic['removed_power_fraction_mean']['median']:.3f}%|"
                f"{diagnostic['frequency_bins']['median']:.1f}|"
                f"{diagnostic['empty_masks']}/109|")
            assert unique_row in text
        for variant in MAIN:
            diagnostic = summary["diagnostics"][arm]["palm-mute"][variant]
            energy_row = (
                f"|{arm_label}|{variant_labels[variant]}|"
                f"{100 * diagnostic['removed_power_fraction_mean']['median']:.3f}%|"
                f"{diagnostic['frequency_bins']['median']:.1f}|"
                f"{diagnostic['fallback_harmonics']['median']:.1f}|"
                f"{diagnostic['feature_mean_abs_change']['median']:.6f}|")
            assert energy_row in text
        for variant in ("target_all", "competitor_all", "target_unique",
                        "competitor_unique", "shared"):
            value = muted[arm]["palm-mute"][variant]
            decoder_row = (
                f"|{arm_label}|{variant_labels[variant]}|"
                f"{value['completion_target_delta']['median']:+.4f}|"
                f"{value['completion_competitor_delta']['median']:+.4f}|"
                f"{value['baseline_target_decoded']}→{value['variant_target_decoded']}|"
                f"{value['count_changed']}/109|")
            assert decoder_row in text
    from PIL import Image
    with Image.open(FIGURE) as image:
        image.verify()
    with Image.open(FIGURE) as image:
        assert image.size == (2048, 1408)
    svg = SVG.read_text()
    assert "<svg" in svg and "/Users/" not in svg
    assert not any(line.endswith((" ", "\t")) for line in svg.splitlines())
    exports = {}
    for path in (REPORT, FIGURE, SVG):
        exports[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {
        "passed": True,
        "target_records_checked": len(recomputed),
        "diagnostic_records_checked": len(diagnostic_rows),
        "report_links_checked": len(links),
        "report_metric_rows_checked": 42,
        "figure_dimensions": [2048, 1408],
        "export_sha256": exports,
        "frozen_artifacts_unchanged": True,
        "delivery_script_sha256": digests(Path(__file__).resolve())["sha256"],
    }
    frozen(plan)
    write_json(RUN / "delivery-verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
