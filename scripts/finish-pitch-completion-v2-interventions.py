#!/usr/bin/env python3
"""Independently verify intervention summaries, report tables, and figures."""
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
from stringtrace_ml.pitch_completion_v2_model import dense_targets
from stringtrace_ml.pitch_completion_v2_sounding import verify_sounding_contract

BASE = ROOT / "apps/api/data/training"
RUN = BASE / "pitch-completion-v2-intervention-v1"
FRAME = BASE / "pitch-completion-v2-frames-v1"
MUTED = BASE / "pitch-completion-v2-muted-v1"
SOURCE = BASE / "pitch-completion-v2-sounding-v1-r2"
REPORT = ROOT / "pitch-completion-v2-intervention-result.md"
FIGURE = ROOT / "pitch-completion-v2-intervention-results.png"
SVG = ROOT / "pitch-completion-v2-intervention-results.svg"
ARMS = ("budget", "budget_p1")
VARIANTS = ("pre_fixed", "attack_fixed", "decay_fixed", "attack_recomputed")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frozen(plan):
    for path, expected in plan["artifact_sha256"].items():
        assert digests(ROOT / path)["sha256"] == expected, path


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


def distribution(values):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"n": 0}
    return {
        "n": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
        "p10": float(np.quantile(array, .1)), "p25": float(np.quantile(array, .25)),
        "p75": float(np.quantile(array, .75)), "p90": float(np.quantile(array, .9)),
    }


def metric(predicted, truth, mask):
    return {
        "tp": int((predicted & truth & mask).sum()),
        "fp": int((predicted & ~truth & mask).sum()),
        "fn": int((~predicted & truth & mask).sum()),
        "tn": int((~predicted & ~truth & mask).sum()),
    }


def summarize_targets(records):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for technique in ("all", "palm-mute", "pick", "harmonic", "unknown"):
            result[arm][technique] = {}
            for variant in VARIANTS:
                selected = [row for row in records if row["arm"] == arm
                            and row["variant"] == variant
                            and (technique == "all" or row["technique"] == technique)]
                result[arm][technique][variant] = {
                    "targets": len(selected),
                    "target_delta": distribution([row["target_delta"] for row in selected]),
                    "competitor_delta": distribution([row["competitor_delta"] for row in selected]),
                    "specificity_delta": distribution([row["specificity_delta"] for row in selected]),
                    "target_decreased": sum(row["target_delta"] < 0 for row in selected),
                    "competitor_decreased": sum(row["competitor_delta"] < 0 for row in selected),
                    "target_decreased_more": sum(row["specificity_delta"] < 0 for row in selected),
                    "target_abs_change_ge_005": sum(abs(row["target_delta"]) >= .05
                                                    for row in selected),
                    "competitor_abs_change_ge_005": sum(abs(row["competitor_delta"]) >= .05
                                                        for row in selected),
                    "rank_improved": sum(row["variant_rank"] < row["baseline_rank"]
                                         for row in selected),
                    "rank_worsened": sum(row["variant_rank"] > row["baseline_rank"]
                                         for row in selected),
                    "baseline_top1": sum(row["baseline_rank"] == 1 for row in selected),
                    "variant_top1": sum(row["variant_rank"] == 1 for row in selected),
                    "baseline_target_decoded": sum(row["baseline_target_decoded"] for row in selected),
                    "variant_target_decoded": sum(row["variant_target_decoded"] for row in selected),
                    "count_changed": sum(row["baseline_count"] != row["variant_count"]
                                         for row in selected),
                    "completion_target_delta": distribution(
                        [row["completion_target_delta"] for row in selected]),
                    "completion_competitor_delta": distribution(
                        [row["completion_competitor_delta"] for row in selected]),
                }
    return result


def assert_close(actual, expected):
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
    _, recipe, track_rows, examples, _ = verify_sounding_contract(SOURCE)
    tracks = {track["track_id"]: track for track in track_rows}
    outputs, baseline = {}, {}
    for arm in ARMS:
        with np.load(RUN / f"{arm}.npz", allow_pickle=False) as source:
            outputs[arm] = {key: np.asarray(source[key]) for key in source.files}
        with np.load(FRAME / f"{arm}.npz", allow_pickle=False) as source:
            baseline[arm] = {key: np.asarray(source[key]) for key in source.files}
    candidate_position = {index: pos for pos, index in enumerate(plan["candidate_ids"])}
    reliable_position = {index: pos for pos, index in enumerate(plan["reliable_target_ids"])}
    baseline_position = {int(index): pos for pos, index in enumerate(baseline["budget"]["ids"])}
    acoustic = {row["index"]: row for row in rows(MUTED / "acoustic.jsonl")}
    competitors = {(row["arm"], row["index"]): row["competitor"]
                   for row in rows(MUTED / "pairs.jsonl")}
    times = baseline["budget"]["times"]
    recomputed_records = []
    stored_records = rows(RUN / "targets.jsonl")
    stored_by_key = {(row["index"], row["arm"], row["variant"]): row
                     for row in stored_records}
    assert len(stored_by_key) == 147 * 2 * 4
    for index in plan["reliable_target_ids"]:
        example = examples[index]
        target = example["target_pitches"][0]
        anchor = acoustic[index]["reference_group_delta_seconds"] + \
            acoustic[index]["temporal"]["attack_proxy_seconds"]
        frames = np.flatnonzero((times - anchor >= 0) & (times - anchor <= .08))
        for arm in ARMS:
            competitor = competitors[(arm, index)]
            baseline_pos, output_pos = baseline_position[index], reliable_position[index]
            base_score = baseline[arm]["pitch"][baseline_pos, frames].mean(0)
            base_completion = baseline[arm]["raw"][baseline_pos]
            base_cardinality = baseline[arm]["cardinality"][baseline_pos]
            base_decoded = decode(base_completion, base_cardinality, example, plan["threshold"])
            for variant_pos, variant in enumerate(VARIANTS):
                changed = outputs[arm]["acoustic_pitch"][output_pos, variant_pos, frames].mean(0)
                completion = outputs[arm]["acoustic_completion"][output_pos, variant_pos]
                cardinality = outputs[arm]["acoustic_cardinality"][output_pos, variant_pos]
                decoded = decode(completion, cardinality, example, plan["threshold"])
                target_delta = float(changed[target - 40] - base_score[target - 40])
                competitor_delta = float(changed[competitor - 40] - base_score[competitor - 40])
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
                    "baseline_completion_target": float(base_completion[target - 40]),
                    "variant_completion_target": float(completion[target - 40]),
                    "completion_target_delta": float(completion[target - 40] -
                                                     base_completion[target - 40]),
                    "baseline_completion_competitor": float(base_completion[competitor - 40]),
                    "variant_completion_competitor": float(completion[competitor - 40]),
                    "completion_competitor_delta": float(completion[competitor - 40] -
                                                         base_completion[competitor - 40]),
                    "baseline_count": int(np.argmax(base_cardinality)),
                    "variant_count": int(np.argmax(cardinality)),
                    "baseline_decoded": base_decoded,
                    "variant_decoded": decoded,
                    "baseline_target_decoded": target in base_decoded,
                    "variant_target_decoded": target in decoded,
                }
                expected = stored_by_key[(index, arm, variant)]
                assert row.keys() == expected.keys()
                for key, value in row.items():
                    assert_close(value, expected[key])
                recomputed_records.append(row)
    assert summarize_targets(recomputed_records) == summary["target_summary"]
    # Recompute complete-label controls from raw intervention arrays.
    frame_summary = read(FRAME / "summary.json")["controls"]
    controls = {}
    control_record_count = 0
    for subset, ids in (
        ("training", plan["training_complete_ids"]),
        ("internal", sorted(set(plan["control_ids"]) - set(plan["training_complete_ids"]))),
    ):
        controls[subset] = {}
        truth_rows, mask_rows = [], []
        local_frames = np.flatnonzero((times >= 0) & (times <= .16))
        attack_frames = np.flatnonzero((times >= 0) & (times <= .08))
        for index in ids:
            example = examples[index]
            dense = dense_targets(
                tracks[example["track_id"]], example["onset"],
                times + recipe["pre_onset_seconds"], recipe)
            truth = dense["dense_pitch"][local_frames].numpy().astype(bool).any(0)
            mask = dense["pitch_mask"][local_frames].numpy().all(0)
            mask[np.asarray(example["candidate_pitches"], int) - 40] = False
            truth_rows.append(truth)
            mask_rows.append(mask)
        truth, mask = np.asarray(truth_rows), np.asarray(mask_rows)
        for arm in ARMS:
            controls[subset][arm] = {}
            base_positions = [baseline_position[index] for index in ids]
            output_positions = [candidate_position[index] for index in ids]
            for score_name, frame_ids, legacy in (
                ("attack", attack_frames, "attack_mean"),
                ("local", local_frames, "local_mean"),
            ):
                base_scores = baseline[arm]["pitch"][base_positions][:, frame_ids].mean(1)
                base_metric = metric(base_scores >= .5, truth, mask)
                assert base_metric == {
                    key: frame_summary[subset][arm][legacy]["activity"][key]
                    for key in ("tp", "fp", "fn", "tn")
                }
                controls[subset][arm][score_name] = {"baseline": base_metric}
                values = outputs[arm][f"candidate_{score_name}"][output_positions]
                for variant_pos, variant in enumerate(VARIANTS):
                    counts = metric(values[:, variant_pos] >= .5, truth, mask)
                    controls[subset][arm][score_name][variant] = counts
                    control_record_count += 1
    assert controls == summary["controls"]
    assert control_record_count == summary["control_records"]
    # Recompute diagnostics, including the normalization-only control.
    diagnostic_rows = rows(RUN / "diagnostics.jsonl")
    diagnostic_by_key = {
        (row["alignment"], row["position"], row["variant"]): row
        for row in diagnostic_rows
    }
    for alignment, ids in (
        ("candidate", plan["candidate_ids"]),
        ("acoustic", plan["reliable_target_ids"]),
    ):
        for position in range(len(ids)):
            fixed = diagnostic_by_key[(alignment, position, "attack_fixed")]
            recomputed = diagnostic_by_key[(alignment, position, "attack_recomputed")]
            for key in ("index", "anchor_seconds", "original_rms", "gated_rms",
                        "minimum_gain", "attenuated_samples", "rms_delta_db"):
                assert fixed[key] == recomputed[key]
            assert fixed["normalization_amplitude"] == max(.001, fixed["original_rms"])
            assert recomputed["normalization_amplitude"] == max(.001, recomputed["gated_rms"])
    diagnostics = {}
    for alignment in ("candidate", "acoustic"):
        diagnostics[alignment] = {}
        for variant in VARIANTS:
            selected = [row for row in diagnostic_rows
                        if row["alignment"] == alignment and row["variant"] == variant]
            diagnostics[alignment][variant] = {
                "records": len(selected),
                "rms_delta_db": distribution([row["rms_delta_db"] for row in selected]),
                "normalization_changed": sum(
                    abs(row["normalization_amplitude"] - max(.001, row["original_rms"])) > 1e-12
                    for row in selected),
                "minimum_gain": sorted({row["minimum_gain"] for row in selected}),
                "attenuated_samples": distribution(
                    [row["attenuated_samples"] for row in selected]),
            }
    assert diagnostics == summary["diagnostics"]
    text = REPORT.read_text()
    assert "/Users/" not in text and "file://" not in text and "computer://" not in text
    links = re.findall(r"\]\(([^)]+)\)", text)
    for link in links:
        target = (ROOT / link).resolve()
        assert target.is_relative_to(ROOT) and target.is_file(), link
    arm_labels = {"budget": "固定预算", "budget_p1": "固定预算＋P1"}
    variant_labels = {
        "pre_fixed": "移除攻击前", "attack_fixed": "移除攻击段",
        "decay_fixed": "移除衰减段", "attack_recomputed": "攻击段＋重算RMS",
    }
    muted = summary["target_summary"]
    for arm, arm_label in arm_labels.items():
        for variant, variant_label in variant_labels.items():
            value = muted[arm]["palm-mute"][variant]
            target_row = (
                f"|{arm_label}|{variant_label}|"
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
            assert target_row in text
            completion_row = (
                f"|{arm_label}|{variant_label}|"
                f"{value['completion_target_delta']['median']:+.4f}|"
                f"{value['completion_competitor_delta']['median']:+.4f}|"
                f"{value['baseline_target_decoded']}→{value['variant_target_decoded']}|"
                f"{value['count_changed']}/109|")
            assert completion_row in text
        fixed = muted[arm]["palm-mute"]["attack_fixed"]
        recomputed = muted[arm]["palm-mute"]["attack_recomputed"]
        rms_row = (
            f"|{arm_label}|{fixed['target_delta']['median']:+.4f}|"
            f"{recomputed['target_delta']['median']:+.4f}|"
            f"{fixed['specificity_delta']['median']:+.4f}|"
            f"{recomputed['specificity_delta']['median']:+.4f}|")
        assert rms_row in text
        selected = [row for row in recomputed_records
                    if row["arm"] == arm and row["technique"] == "palm-mute"]
        by_key = {(row["index"], row["variant"]): row for row in selected}
        target_extra, specificity_extra = [], []
        for index in sorted({row["index"] for row in selected}):
            fixed_row = by_key[(index, "attack_fixed")]
            recomputed_row = by_key[(index, "attack_recomputed")]
            target_extra.append(recomputed_row["target_delta"] - fixed_row["target_delta"])
            specificity_extra.append(
                recomputed_row["specificity_delta"] - fixed_row["specificity_delta"])
        pair_row = (
            f"|{arm_label}|{np.median(target_extra):+.4f}|"
            f"{np.quantile(np.abs(target_extra), .9):.4f}|"
            f"{np.median(specificity_extra):+.4f}|"
            f"{np.quantile(np.abs(specificity_extra), .9):.4f}|")
        assert pair_row in text
    for subset, subset_label in (("training", "训练完整标签"), ("internal", "内部完整标签")):
        for arm, arm_label in arm_labels.items():
            values = [summary["controls"][subset][arm]["attack"]["baseline"]]
            values.extend(summary["controls"][subset][arm]["attack"][variant]
                          for variant in VARIANTS)
            control_row = (
                f"|{subset_label}|{arm_label}|" +
                "|".join(f"{value['tp']} / {value['fp']}" for value in values) + "|")
            assert control_row in text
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
        "target_records_checked": len(recomputed_records),
        "control_records_checked": control_record_count,
        "diagnostic_records_checked": len(diagnostic_rows),
        "report_links_checked": len(links),
        "report_metric_rows_checked": 24,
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
