#!/usr/bin/env python3
"""Verify exploratory strata and quantify competing frozen dense hypotheses."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
facts = json.loads((RUN / "review-facts.json").read_text())
harmonics = [json.loads(x) for x in (RUN / "harmonic-audit-targets.jsonl").read_text().splitlines()]
wrong = {r["index"] for r in harmonics if r["label_differs_from_theoretical"]}
targets = [json.loads(x) for x in (RUN / "targets.jsonl").read_text().splitlines()]
result = {"passed": True, "strata_are_exploratory": True, "strata": {}, "remaining_dense_competitors": {}}
for arm in ("budget", "budget_p1"):
    observed = [r for r in targets if r["arm"] == arm and r["subset"] == "internal"]
    result["strata"][arm] = {}
    for name, rows in (("harmonic_pitch_mismatch_221", [r for r in observed if r["index"] in wrong]),
                       ("remaining_original_targets_149", [r for r in observed if r["index"] not in wrong])):
        saved = facts["posthoc_strata"][arm][name]
        assert len(rows) == saved["targets"]
        calculated = dict(count_zero=0, rank=0, threshold=0, recovered=0)
        for r in rows:
            stage = "count_zero" if r["predicted_count"] == 0 else (
                "rank" if r["completion_rank"] > r["predicted_count"] else
                "threshold" if r["joint"] < .5 else "recovered")
            calculated[stage] += 1
        assert calculated == saved["sequential_rejections"]
        for key in ("completion_rank", "dense_local_rank", "dense_nearest_rank", "dense_context_rank"):
            rr = [r[key] for r in rows]
            assert saved["ranking"][key]["top1"] == rr.count(1)
            assert saved["ranking"][key]["top3"] == sum(x <= 3 for x in rr)
            assert saved["ranking"][key]["median"] == statistics.median(rr)
        result["strata"][arm][name] = calculated
    a, b = (facts["posthoc_strata"][arm][k] for k in ("harmonic_pitch_mismatch_221", "remaining_original_targets_149"))
    assert a["targets"] + b["targets"] == 370
    assert all(a["sequential_rejections"][k] + b["sequential_rejections"][k] ==
               facts["summaries"]["internal"][arm]["sequential_rejections"][k]
               for k in ("count_zero", "rank", "threshold", "recovered"))
    target_scores, competitor_scores, hypotheses = [], [], []
    with (RUN / "groups.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["arm"] != arm or r["subset"] != "internal" or r["index"] in wrong or not r["target_pitches"]:
                continue
            p = r["target_pitches"][0] - 40
            candidates = set(r["candidate_pitches"])
            other = [r["dense_local"][j] for j in range(49) if j != p and j + 40 not in candidates]
            assert other
            target_scores.append(r["dense_local"][p])
            competitor_scores.append(max(other))
            hypotheses.append(sum(v >= .5 for v in other))
    assert len(target_scores) == 149
    result["remaining_dense_competitors"][arm] = {
        "targets": 149, "mean_target_score": statistics.mean(target_scores),
        "mean_max_other_absent_pitch_score": statistics.mean(competitor_scores),
        "mean_other_absent_pitch_hypotheses_above_half": statistics.mean(hypotheses),
        "median_other_absent_pitch_hypotheses_above_half": statistics.median(hypotheses),
    }
path = RUN / "strata-verification.json"
assert not path.exists()
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
