#!/usr/bin/env python3
"""Independently recompute the saved frozen head diagnosis, without loading audio."""
# ruff: noqa: E402
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment

RUN = Path("apps/api/data/training/pitch-completion-v2-head-diagnosis")
PAIR = Path("apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1")
ARMS = ("budget", "budget_p1")


def read(path):
    return json.loads(project_path(ROOT / path).read_text())


def lines(path):
    with project_path(ROOT / path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with project_path(ROOT / path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def order(scores, present):
    return sorted((p for p in range(49) if p + 40 not in present),
                  key=lambda p: (-scores[p], p))


def softmax(values):
    x = np.asarray(values, dtype=np.float64)
    y = np.exp(x - x.max())
    return y / y.sum()


def main():
    plan, summary = read(RUN / "plan.json"), read(RUN / "summary.json")
    assert summary["completed"]
    assert all(digest(Path(path)) == sha for path, sha in plan["artifact_sha256"].items())
    _, recipe, tracks, examples, _ = verify_commitment(ROOT / DEFAULT_RUN)
    groups, targets, ablations = lines(RUN / "groups.jsonl"), lines(RUN / "targets.jsonl"), lines(RUN / "ablations.jsonl")
    expected = {(a, s, i) for a in ARMS for s, ids in plan["subsets"].items() for i in ids}
    observed = [(r["arm"], r["subset"], r["index"]) for r in groups]
    assert len(observed) == len(set(observed)) == 23208 and set(observed) == expected
    expected_t = {(a, s, i, p) for a in ARMS for s, ids in plan["subsets"].items() for i in ids for p in examples[i]["target_pitches"]}
    observed_t = [(r["arm"], r["subset"], r["index"], r["pitch"]) for r in targets]
    assert len(observed_t) == len(set(observed_t)) == 2024 and set(observed_t) == expected_t
    expected_ab = {(a, s, i) for a in ARMS for s, ids in plan["head_ablation_ids"].items() for i in ids}
    observed_ab = [(r["arm"], r["subset"], r["index"]) for r in ablations]
    assert len(observed_ab) == len(set(observed_ab)) == 1736 and set(observed_ab) == expected_ab
    target_lookup = {(r["arm"], r["subset"], r["index"], r["pitch"]): r for r in targets}
    group_lookup = {(r["arm"], r["subset"], r["index"]): r for r in groups}
    prior_targets = {(r["arm"], r["example_index"], r["target_pitch"]): r
                     for r in lines(PAIR / "reports/internal-targets.jsonl")}
    base = read(PAIR / "reports/result.json")
    recomputed = {}
    max_prob_error = 0.
    for subset in plan["subsets"]:
        recomputed[subset] = {}
        for arm in ARMS:
            rows = [r for r in groups if r["arm"] == arm and r["subset"] == subset]
            cm = np.zeros((7, 7), dtype=int)
            counts = Counter(tp=0, fp=0, fn=0)
            stage = Counter(count_zero=0, rank=0, threshold=0, recovered=0)
            ranks_by_name = {k: [] for k in ("raw", "dense_local", "dense_nearest", "dense_context", "onset_local")}
            for r in rows:
                e = examples[r["index"]]
                assert r["source"] == e["source"] and r["candidate_pitches"] == e["candidate_pitches"]
                assert r["target_pitches"] == e["target_pitches"] and e["completion_supervised"]
                card = np.asarray(r["count_probability"])
                assert len(card) == 7 and abs(card.sum() - 1) < 1e-6
                assert np.isfinite(card).all() and np.all((card >= 0) & (card <= 1))
                for name in ranks_by_name:
                    values = np.asarray(r[name])
                    assert values.shape == (49,) and np.isfinite(values).all()
                    assert np.all((values >= 0) & (values <= 1))
                terms = r["count_terms"]
                total = np.asarray(terms["audio"]) + np.asarray(terms["mask"]) + np.asarray(terms["fixed"])
                max_prob_error = max(max_prob_error, float(np.abs(softmax(total) - card).max()))
                for field, remove in (("count_without_mask", "mask"), ("count_without_audio", "audio")):
                    max_prob_error = max(max_prob_error, float(np.abs(softmax(total - terms[remove]) - r[field]).max()))
                count = int(card.argmax())
                cm[len(e["target_pitches"]), count] += 1
                joint = np.asarray(r["raw"], dtype=np.float32) * np.float32(1 - np.float32(card[0]))
                ordered = order(joint.tolist(), r["candidate_pitches"])
                additions = {p + 40 for p in ordered[:count] if joint[p] >= .5}
                truth = set(r["target_pitches"])
                counts.update(tp=len(additions & truth), fp=len(additions - truth), fn=len(truth - additions))
                for pitch in truth:
                    tr = target_lookup[(arm, subset, r["index"], pitch)]
                    position = ordered.index(pitch - 40) + 1
                    assert tr["completion_rank"] == position and tr["predicted_count"] == count
                    assert abs(tr["raw"] - r["raw"][pitch - 40]) < 1e-7
                    assert abs(tr["joint"] - joint[pitch - 40]) < 1e-7
                    if subset == "internal":
                        old_target = prior_targets[(arm, r["index"], pitch)]
                        assert old_target["predicted_count"] == count and old_target["absent_rank"] == position
                        assert abs(old_target["raw_probability"] - tr["raw"]) < 1e-6
                        assert abs(old_target["joint_probability"] - tr["joint"]) < 1e-6
                    if count == 0:
                        stage["count_zero"] += 1
                    elif position > count:
                        stage["rank"] += 1
                    elif joint[pitch - 40] < .5:
                        stage["threshold"] += 1
                    else:
                        stage["recovered"] += 1
                    for name in ranks_by_name:
                        pp = order(r[name], r["candidate_pitches"]).index(pitch - 40) + 1
                        ranks_by_name[name].append(pp)
                        if name != "raw":
                            assert tr[name + "_rank"] == pp
            saved = summary["summaries"][subset][arm]
            assert saved["count_confusion"] == cm.tolist()
            assert saved["sequential_rejections"] == dict(stage)
            assert saved["decoder"]["original"]["tp"] == counts["tp"]
            assert saved["decoder"]["original"]["fp_relative_known_labels"] == counts["fp"]
            assert saved["decoder"]["original"]["fn"] == counts["fn"]
            old = base["training_metrics" if subset == "training" else "internal_metrics"][arm]["thresholds"]["0.5"]
            assert all(counts[k] == old[k] for k in ("tp", "fp", "fn")), "Baseline inference differs from frozen paired study"
            for name, values in ranks_by_name.items():
                assert saved["ranking"][name]["top1"] == sum(x == 1 for x in values)
                assert saved["ranking"][name]["top3"] == sum(x <= 3 for x in values)
                assert saved["ranking"][name]["top6"] == sum(x <= 6 for x in values)
                assert saved["ranking"][name]["median"] == float(np.median(values))
                assert abs(saved["ranking"][name]["mrr"] - float(np.mean(1 / np.asarray(values)))) < 1e-12
            recomputed[subset][arm] = {"tp": counts["tp"], "fp_relative_known_labels": counts["fp"], "fn": counts["fn"],
                                      "sequential_rejections": dict(stage),
                                      "completion_top1": saved["ranking"]["raw"]["top1"],
                                      "dense_local_top1": saved["ranking"]["dense_local"]["top1"]}
    assert max_prob_error < 1e-5
    for abr in ablations:
        row = group_lookup[(abr["arm"], abr["subset"], abr["index"])]
        for name, original in (("mask_zero", "count_without_mask"), ("encoded_zero", "count_without_audio")):
            assert np.max(np.abs(np.asarray(abr[name]["count_probability"]) - row[original])) < 1e-5
    for subset in plan["head_ablation_ids"]:
        for arm in ARMS:
            abr = [r for r in ablations if r["subset"] == subset and r["arm"] == arm]
            for name in ("mask_zero", "encoded_zero"):
                rr = [order(r[name]["raw"], r["candidate_pitches"]).index(p - 40) + 1
                      for r in abr for p in r["target_pitches"]]
                saved = summary["head_ablations"][subset][arm][name]["intervened"]
                assert saved["top1"] == sum(x == 1 for x in rr)
                assert saved["median"] == float(np.median(rr))
    assert not summary["P2_audio_opened"] and not summary["protected_assets_opened"]
    assert not summary["production_admitted"] and not summary["independent_evaluation"]
    assert not (ROOT / RUN / "diagnostic-features").exists()
    assert all(digest(Path(path)) == sha for path, sha in plan["artifact_sha256"].items())
    output = {
        "passed": True, "group_rows": len(groups), "target_rows": len(targets), "head_ablation_rows": len(ablations),
        "exact_manifest_accounting": True, "baseline_matches_frozen_pair": True,
        "ranking_independently_recomputed": True, "count_confusion_independently_recomputed": True,
        "count_probability_decomposition_max_error": max_prob_error,
        "artifacts_unchanged": True, "audio_loaded_by_auditor": False,
        "recomputed": recomputed, "auditor_sha256": digest(Path(__file__).relative_to(ROOT)),
        "output_sha256": {name: digest(RUN / name) for name in ("groups.jsonl", "targets.jsonl", "ablations.jsonl", "summary.json")},
    }
    path = ROOT / RUN / "verification.json"
    if path.exists():
        raise FileExistsError("Preserve verification evidence")
    write_json(path, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
