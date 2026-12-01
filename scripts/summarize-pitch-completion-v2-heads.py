#!/usr/bin/env python3
"""Extract report facts once independent verification is published."""
from collections import Counter
import json
import os
from pathlib import Path
import select
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
queue, fd = select.kqueue(), os.open(RUN, os.O_RDONLY)
deadline = time.monotonic() + 7200
try:
    queue.control([select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                                 flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                 fflags=select.KQ_NOTE_WRITE)], 0, 0)
    while not (RUN / "verification.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Independent verification was not published")
        queue.control(None, 1, min(60, deadline - time.monotonic()))
finally:
    queue.close()
    os.close(fd)
summary = json.loads((RUN / "summary.json").read_text())
audit = json.loads((RUN / "verification.json").read_text())
assert audit["passed"]
targets = [json.loads(line) for line in (RUN / "targets.jsonl").read_text().splitlines()]
facts = {"verification": audit, "runtime": {k: summary[k] for k in
         ("elapsed_seconds", "peak_rss_gib", "maximum_count_decomposition_error", "frames")},
         "summaries": {}, "target_coverage": {}}
weight = json.loads((RUN / "weight-description.json").read_text())
with (RUN / "groups.jsonl").open() as stream:
    mask_margins = {}
    positive_groups = {}
    for line in stream:
        row = json.loads(line)
        if not row["target_pitches"]:
            continue
        key = row["subset"], row["arm"]
        positive_groups[row["subset"], row["arm"], row["index"]] = row
        mask_margins.setdefault(key, []).append(row["count_terms"]["mask"][0] - row["count_terms"]["mask"][1])
for subset in ("training", "internal"):
    facts["summaries"][subset] = {}
    facts["target_coverage"][subset] = {}
    for arm in ("budget", "budget_p1"):
        r = summary["summaries"][subset][arm]
        facts["summaries"][subset][arm] = {k: r[k] for k in
            ("groups", "positive_groups", "targets", "ranking", "positive_count_histogram",
             "negative_count_histogram", "positive_p0", "negative_p0", "count_accuracy_relative_known_labels",
             "decoder", "sequential_rejections", "scaling", "count_ablation", "zero_margin_terms")}
        values = mask_margins[subset, arm]
        assert abs(sum(values) / len(values) - weight[arm]["mask_margin_by_subset"][subset + "_positive"]["mean"]) < 1e-5
        tr = [t for t in targets if t["subset"] == subset and t["arm"] == arm]
        coverage = Counter(t["local_target_coverage"] for t in tr)
        facts["target_coverage"][subset][arm] = {
            "local_coverage_histogram": dict(coverage),
            "zero_local_target_coverage": sum(t["local_target_coverage"] == 0 for t in tr),
            "no_near_reference": sum(not t["near_reference_events"] for t in tr),
            "nearest_active_and_valid": sum(t["nearest_target_active"] and t["nearest_target_valid"] for t in tr),
            "mean_local_target_coverage": sum(t["local_target_coverage"] for t in tr) / len(tr),
            "mean_valid_local_target_coverage": sum(t["local_valid_positive_coverage"] for t in tr) / len(tr),
        }
facts["head_ablations"] = summary["head_ablations"]
facts["weight_description_reconciled_with_inference"] = True
harmonics = [json.loads(line) for line in (RUN / "harmonic-audit-targets.jsonl").read_text().splitlines()]
wrong_ids = {r["index"] for r in harmonics if r["label_differs_from_theoretical"]}
already_present = {r["index"] for r in harmonics if r["label_differs_from_theoretical"] and r["theoretical_pitch_already_candidate"]}
assert len(wrong_ids) == 221 and len(already_present) == 220
facts["posthoc_strata"] = {}
for arm in ("budget", "budget_p1"):
    internal_targets = [t for t in targets if t["subset"] == "internal" and t["arm"] == arm]
    facts["posthoc_strata"][arm] = {}
    for name, tr in (
        ("harmonic_pitch_mismatch_221", [t for t in internal_targets if t["index"] in wrong_ids]),
        ("correct_sounding_pitch_already_candidate_220", [t for t in internal_targets if t["index"] in already_present]),
        ("remaining_original_targets_149", [t for t in internal_targets if t["index"] not in wrong_ids]),
    ):
        ranks = {k: [t[k] for t in tr] for k in ("completion_rank", "dense_local_rank", "dense_nearest_rank", "dense_context_rank")}
        stage = Counter(count_zero=0, rank=0, threshold=0, recovered=0)
        for t in tr:
            if t["predicted_count"] == 0:
                stage["count_zero"] += 1
            elif t["completion_rank"] > t["predicted_count"]:
                stage["rank"] += 1
            elif t["joint"] < .5:
                stage["threshold"] += 1
            else:
                stage["recovered"] += 1
        def median(v):
            v = sorted(v)
            return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
        facts["posthoc_strata"][arm][name] = {
            "targets": len(tr), "sequential_rejections": dict(stage),
            "ranking": {k: {"top1": sum(v == 1 for v in rr), "top3": sum(v <= 3 for v in rr),
                            "median": median(rr), "mrr": sum(1 / v for v in rr) / len(rr)} for k, rr in ranks.items()},
            "raw_pass_at_half": sum(t["raw"] >= .5 for t in tr),
            "joint_pass_at_half": sum(t["joint"] >= .5 for t in tr),
            "dense_local_pass_at_half": sum(t["dense_local"] >= .5 for t in tr),
            "mean_p0": sum(t["p0"] for t in tr) / len(tr),
            "count_without_mask_zero": sum(max(range(7), key=positive_groups["internal", arm, t["index"]]["count_without_mask"].__getitem__) == 0 for t in tr),
            "count_without_audio_zero": sum(max(range(7), key=positive_groups["internal", arm, t["index"]]["count_without_audio"].__getitem__) == 0 for t in tr),
            "exploratory_not_independent_evaluation": True,
        }
path = RUN / "review-facts.json"
if path.exists():
    raise FileExistsError("Preserve report review facts")
path.write_text(json.dumps(facts, indent=2) + "\n")
print(json.dumps(facts, indent=2))
