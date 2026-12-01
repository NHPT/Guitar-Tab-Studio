#!/usr/bin/env python3
"""Inference-only dense/completion ranking and exact cardinality decomposition."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import digests, project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment

PAIR = Path("apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1")
DEST = Path("apps/api/data/training/pitch-completion-v2-head-diagnosis")
DOC = Path("pitch-completion-v2-head-diagnosis-preregistration.md")
ARMS = ("budget", "budget_p1")
SEED = 20261125


def read(path):
    return json.loads(project_path(ROOT / path).read_text())


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hashes():
    pair = read(PAIR / "commitment.json")
    paths = [PAIR / name for name in (
        "commitment.json", "checkpoint-freeze.json", "budget-recovery.pt",
        "budget_p1-recovery.pt", "reports/result.json", "reports/execution-audit.json")]
    paths += [Path(pair["source_run"]) / name for name in pair["source_artifacts_sha256"]]
    paths += [Path(__file__).relative_to(ROOT), DOC]
    return {str(path): digests(project_path(ROOT / path))["sha256"] for path in paths}


def ordered(ids, label):
    return sorted(ids, key=lambda i: value_hash([SEED, label, i]))


def freeze():
    run = project_path(ROOT / DEST)
    if run.exists():
        raise FileExistsError("Preserve existing head diagnosis")
    _, recipe, tracks, examples, sampling = verify_commitment(ROOT / DEFAULT_RUN)
    pair, checkpoint = read(PAIR / "commitment.json"), read(PAIR / "checkpoint-freeze.json")
    audit = read(PAIR / "reports/execution-audit.json")
    assert audit["passed"] and checkpoint["epoch"] == 40
    assert recipe == pair["numeric_recipe"]
    for name, sha in pair["source_artifacts_sha256"].items():
        assert digests(ROOT / DEFAULT_RUN / name)["sha256"] == sha
    for arm, sha in checkpoint["checkpoint_sha256"].items():
        assert digests(ROOT / PAIR / f"{arm}-recovery.pt")["sha256"] == sha
    subsets = {"training": pair["training_ids"], "internal": pair["internal_ids"]}
    assert len(subsets["training"]) == 1024 and len(subsets["internal"]) == 10580
    assert not set(subsets["training"]) & set(subsets["internal"])
    assert subsets["internal"] == sampling["internal"]
    assert sum(len(examples[i]["target_pitches"]) for i in subsets["training"]) == 642
    assert sum(len(examples[i]["target_pitches"]) for i in subsets["internal"]) == 370
    ablations = {}
    for name, ids in subsets.items():
        positives = [i for i in ids if examples[i]["target_pitches"]]
        negatives = [i for i in ids if not examples[i]["target_pitches"]]
        limit = 64 if name == "training" else 370
        ablations[name] = ordered(positives, name + "-positive")[:limit] + ordered(negatives, name + "-negative")[:limit]
        assert len(ablations[name]) == 2 * limit
        assert all(examples[i]["completion_supervised"] and not examples[i]["auxiliary_only"]
                   and examples[i]["role"] == ("train" if name == "training" else "internal") for i in ids)
        assert all(not set(examples[i]["candidate_pitches"]) & set(examples[i]["target_pitches"]) for i in ids)
    run.mkdir(parents=True)
    plan = {
        "kind": "frozen-v2-head-inference-diagnosis", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "subsets": subsets, "head_ablation_ids": ablations,
        "subsets_sha256": {k: value_hash(v) for k, v in subsets.items()},
        "artifact_sha256": hashes(), "recipe": recipe, "threshold": .5,
        "primary_window": [0, .16], "onset_window": [-.05, .05],
        "threads": 4, "batch_size": 8, "maximum_seconds": 7200, "maximum_rss_gib": 6,
        "feature_cache_mib": 384, "free_space_reserve_bytes": 1024**3,
        "training": False, "threshold_selection": False, "checkpoint_selection": False,
        "P2_audio_opened": False, "protected_assets_opened": False, "production_admitted": False,
        "internal_is_independent": False,
    }
    write_json(run / "plan.json", plan)
    print(json.dumps({"frozen": True, "groups": {k: len(v) for k, v in subsets.items()},
                      "head_ablation_groups": {k: len(v) for k, v in ablations.items()}}), flush=True)


def rank(scores, present):
    import numpy as np
    scores = np.asarray(scores).copy()
    scores[present] = -1
    order = np.argsort(-scores, axis=-1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(49), order.shape), axis=-1)
    return ranks


def distribution(values):
    import numpy as np
    if not values:
        return {"n": 0}
    v = np.asarray(values, dtype=float)
    return {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.quantile(v, .1)), "p90": float(np.quantile(v, .9))}


def metric(predicted, target):
    tp, fp, fn = int((predicted & target).sum()), int((predicted & ~target).sum()), int((~predicted & target).sum())
    return {"tp": tp, "fp_relative_known_labels": fp, "fn": fn,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "precision_relative_known_labels": tp / (tp + fp) if tp + fp else 0,
            "f1_relative_known_labels": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}


def summarize(rows):
    import numpy as np
    raw = np.asarray([r["raw"] for r in rows])
    card = np.asarray([r["count_probability"] for r in rows])
    present, target = np.zeros_like(raw, dtype=bool), np.zeros_like(raw, dtype=bool)
    for j, row in enumerate(rows):
        present[j, np.asarray(row["candidate_pitches"], dtype=int) - 40] = True
        target[j, np.asarray(row["target_pitches"], dtype=int) - 40] = True
    count, truth = card.argmax(-1), target.sum(-1)
    positives = truth > 0
    joint = raw * (1 - card[:, 0:1])
    ranks, raw_ranks = rank(joint, present), rank(raw, present)
    cm = np.zeros((7, 7), dtype=int)
    np.add.at(cm, (truth, count), 1)
    result = {
        "groups": len(rows), "positive_groups": int(positives.sum()), "targets": int(target.sum()),
        "count_confusion": cm.tolist(),
        "count_accuracy_relative_known_labels": float((truth == count).mean()),
        "positive_count_histogram": dict(Counter(count[positives].tolist())),
        "negative_count_histogram": dict(Counter(count[~positives].tolist())),
        "positive_p0": distribution(card[positives, 0].tolist()),
        "negative_p0": distribution(card[~positives, 0].tolist()),
        "target_raw": distribution(raw[target].tolist()), "target_joint": distribution(joint[target].tolist()),
        "ranking": {}, "decoder": {}, "count_ablation": {},
    }
    score_names = ["raw", "dense_local", "dense_nearest", "dense_context", "onset_local"]
    for name in score_names:
        values = np.asarray([r[name] for r in rows])
        rr = rank(values, present)
        positions = rr[target] + 1
        result["ranking"][name] = {**distribution(positions.tolist()),
            "top1": int((positions <= 1).sum()), "top3": int((positions <= 3).sum()),
            "top6": int((positions <= 6).sum()), "mrr": float((1 / positions).mean()) if len(positions) else 0,
            "target_score": distribution(values[target].tolist())}
    eligible = ~present
    dense = np.asarray([r["dense_local"] for r in rows])
    dr = rank(dense, present)
    methods = {
        "original": (ranks < count[:, None]) & (joint >= .5),
        "no_threshold": ranks < count[:, None],
        "no_count_cap": joint >= .5,
        "oracle_count_joint": (ranks < truth[:, None]) & (joint >= .5),
        "oracle_count_raw": (raw_ranks < truth[:, None]) & (raw >= .5),
        "oracle_count_no_threshold": ranks < truth[:, None],
        "raw_no_count_cap": raw >= .5,
        "dense_predicted_count": (dr < count[:, None]) & (dense >= .5),
        "dense_oracle_count": (dr < truth[:, None]) & (dense >= .5),
        "dense_oracle_count_no_threshold": dr < truth[:, None],
    }
    result["decoder"] = {k: metric(v & eligible, target) for k, v in methods.items()}
    result["sequential_rejections"] = {
        "count_zero": int((target & (count[:, None] == 0)).sum()),
        "rank": int((target & (count[:, None] > 0) & (ranks >= count[:, None])).sum()),
        "threshold": int((target & (ranks < count[:, None]) & (joint < .5)).sum()),
        "recovered": int((target & methods["original"]).sum()),
    }
    result["scaling"] = {
        "positive_groups_p0_at_least_half": int((positives & (card[:, 0] >= .5)).sum()),
        "targets_raw_at_least_half": int((target & (raw >= .5)).sum()),
        "targets_joint_at_least_half": int((target & (joint >= .5)).sum()),
        "target_rank_ok_raw_pass_joint_fail": int((target & (ranks < count[:, None]) & (raw >= .5) & (joint < .5)).sum()),
        "dense_top1_completion_not_top1": int((target & (dr == 0) & (ranks > 0)).sum()),
        "both_top1": int((target & (dr == 0) & (ranks == 0)).sum()),
        "dense_top1_count_zero": int((target & (dr == 0) & (count[:, None] == 0)).sum()),
    }
    for name in ("count_without_mask", "count_without_audio"):
        probs = np.asarray([r[name] for r in rows])
        cc = probs.argmax(-1)
        result["count_ablation"][name] = {
            "positive_count_histogram": dict(Counter(cc[positives].tolist())),
            "negative_count_histogram": dict(Counter(cc[~positives].tolist())),
            "positive_p0": distribution(probs[positives, 0].tolist()),
            "changed_groups": int((cc != count).sum()),
            "positive_zero_to_nonzero": int((positives & (count == 0) & (cc > 0)).sum()),
            "positive_nonzero_to_zero": int((positives & (count > 0) & (cc == 0)).sum()),
        }
    for name in ("audio", "mask", "fixed"):
        terms = np.asarray([r["count_terms"][name] for r in rows])
        # Use the originally most probable nonzero class; contributions sum to its margin.
        competitor = card[:, 1:].argmax(-1) + 1
        margin = terms[np.arange(len(rows)), 0] - terms[np.arange(len(rows)), competitor]
        result.setdefault("zero_margin_terms", {})[name] = {
            "positive": distribution(margin[positives].tolist()),
            "negative": distribution(margin[~positives].tolist()),
        }
    return result


def infer():
    import numpy as np
    import torch
    from torch.nn import functional as F
    from stringtrace_ml.pitch_completion_v2_model import V2Dataset, V2Model, decode_masks
    run = project_path(ROOT / DEST)
    plan = read(DEST / "plan.json")
    if (run / "groups.jsonl").exists():
        raise FileExistsError("Never overwrite inference evidence")
    assert hashes() == plan["artifact_sha256"]
    _, recipe, tracks, examples, _ = verify_commitment(ROOT / DEFAULT_RUN)
    torch.set_num_threads(plan["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    allowed_tracks = {examples[i]["track_id"] for ids in plan["subsets"].values() for i in ids}
    tracks = [t for t in tracks if t["track_id"] in allowed_tracks]
    dataset = V2Dataset(tracks, examples, recipe, run, diagnostic_ids=[])
    dataset.cache_budget = plan["feature_cache_mib"] * 1024**2
    times = dataset.times - recipe["pre_onset_seconds"]
    local = np.flatnonzero((times >= 0) & (times <= .16)).tolist()
    onset = np.flatnonzero((times >= -.05) & (times <= .05)).tolist()
    near = int(np.abs(times).argmin())
    models, encoded_store = {}, {}
    for arm in ARMS:
        checkpoint = torch.load(ROOT / PAIR / f"{arm}-recovery.pt", map_location="cpu", weights_only=True)
        assert checkpoint["epoch"] == 40 and checkpoint["optimizer_steps"] == 5120
        assert checkpoint["numeric_recipe"] == recipe and not checkpoint["production_admitted"]
        assert checkpoint["study_commitment_sha256"] == plan["artifact_sha256"][str(PAIR / "commitment.json")]
        model = V2Model(recipe, reduced=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        model.project.register_forward_hook(lambda module, args, out, arm=arm: encoded_store.__setitem__(arm, out))
        models[arm] = model
        del checkpoint
    rows_by_subset = {s: {a: [] for a in ARMS} for s in plan["subsets"]}
    max_error, started = 0., time.monotonic()
    ablation_rows, target_rows = [], []

    def budget():
        assert time.monotonic() - started <= plan["maximum_seconds"], "Runtime budget exceeded"
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3 <= plan["maximum_rss_gib"], "RSS budget exceeded"
        assert shutil.disk_usage(run).free > plan["free_space_reserve_bytes"], "Free-space reserve"

    def head(model, encoded, mask):
        rel = model.relative_time[:encoded.shape[1]][None].expand(len(mask), -1, -1)
        context = (encoded + model.condition(torch.cat((mask[:, None].expand(-1, encoded.shape[1], -1), rel), -1)))
        context = context[:, model.context_start:model.context_stop]
        query = model.queries[None].expand(len(mask), -1, -1)
        for layer in model.layers:
            query = layer(query, context)
        return model.absent(query).squeeze(-1).sigmoid(), model.cardinality(context.mean(1)).softmax(-1)

    with (run / "groups.jsonl").open("x") as stream, (run / "ablations.jsonl").open("x") as abs_stream, \
            (run / "targets.jsonl").open("x") as tar_stream, torch.inference_mode():
        for subset, ids in plan["subsets"].items():
            ablation_ids = set(plan["head_ablation_ids"][subset])
            for start in range(0, len(ids), plan["batch_size"]):
                budget()
                indexes = ids[start:start + plan["batch_size"]]
                batch = dataset.batch(indexes, "cpu")
                assert all((batch["target"][j].nonzero().flatten() + 40).tolist() == examples[i]["target_pitches"]
                           for j, i in enumerate(indexes))
                assert bool(batch["completion_weight"].all())
                assert torch.equal(batch["cardinality"], batch["target"].sum(-1).long())
                for arm, model in models.items():
                    output = model(batch["features"], batch["candidate_mask"])
                    assert all(bool(torch.isfinite(v).all()) for v in output.values())
                    encoded = encoded_store[arm]
                    raw, card = output["completion"].sigmoid(), output["cardinality"].softmax(-1)
                    pitch, attack = output["pitch"].sigmoid(), output["onset"].sigmoid()
                    scores = {
                        "dense_local": pitch[:, local].mean(1), "dense_nearest": pitch[:, near],
                        "dense_context": pitch[:, model.context_start:model.context_stop].mean(1),
                        "onset_local": attack[:, onset].amax(1),
                    }
                    pooled = encoded[:, model.context_start:model.context_stop].mean(1)
                    audio_term = F.linear(pooled, model.cardinality.weight, None)
                    combined = model.cardinality.weight @ model.condition.weight
                    mask_term = F.linear(batch["candidate_mask"], combined[:, :49], None)
                    relmean = model.relative_time[model.context_start:model.context_stop].mean(0)
                    fixed_term = combined[:, 49:] @ relmean + model.cardinality.weight @ model.condition.bias + model.cardinality.bias
                    terms = audio_term + mask_term + fixed_term
                    error = float((terms - output["cardinality"]).abs().max())
                    max_error = max(max_error, error)
                    assert error < 1e-4, "Cardinality decomposition differs"
                    no_mask = (output["cardinality"] - mask_term).softmax(-1)
                    no_audio = (output["cardinality"] - audio_term).softmax(-1)
                    decoded, joint = decode_masks(output, batch["candidate_mask"], .5)
                    ranks = rank(joint.numpy(), batch["candidate_mask"].bool().numpy())
                    manual = (ranks < card.argmax(-1).numpy()[:, None]) & (joint.numpy() >= .5) & ~batch["candidate_mask"].bool().numpy()
                    assert np.array_equal(manual, decoded.numpy())
                    selected = [j for j, i in enumerate(indexes) if i in ablation_ids]
                    interventions = {}
                    if selected:
                        enc, mask = encoded[selected], batch["candidate_mask"][selected]
                        interventions["mask_zero"] = head(model, enc, torch.zeros_like(mask))
                        interventions["encoded_zero"] = head(model, torch.zeros_like(enc), mask)
                    for j, index in enumerate(indexes):
                        example = examples[index]
                        row = {
                            "arm": arm, "subset": subset, "index": index, "source": example["source"],
                            "candidate_pitches": example["candidate_pitches"], "target_pitches": example["target_pitches"],
                            "raw": raw[j].tolist(), "count_probability": card[j].tolist(),
                            **{k: v[j].tolist() for k, v in scores.items()},
                            "count_terms": {"audio": audio_term[j].tolist(), "mask": mask_term[j].tolist(), "fixed": fixed_term.tolist()},
                            "count_without_mask": no_mask[j].tolist(), "count_without_audio": no_audio[j].tolist(),
                        }
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                        rows_by_subset[subset][arm].append(row)
                        for target_pitch in example["target_pitches"]:
                            p = target_pitch - 40
                            present = batch["candidate_mask"][j].bool().numpy()[None]
                            tr = {
                                "arm": arm, "subset": subset, "index": index, "source": example["source"], "pitch": target_pitch,
                                "completion_rank": int(ranks[j, p]) + 1,
                                **{k + "_rank": int(rank(v[j].numpy()[None], present)[0, p]) + 1 for k, v in scores.items()},
                                "raw": float(raw[j, p]), "joint": float(joint[j, p]),
                                "dense_local": float(scores["dense_local"][j, p]),
                                "predicted_count": int(card[j].argmax()), "p0": float(card[j, 0]),
                                "local_target_coverage": float(batch["dense_pitch"][j, local, p].mean()),
                                "local_valid_positive_coverage": float((batch["dense_pitch"][j, local, p] * batch["pitch_mask"][j, local, p]).mean()),
                                "nearest_target_active": bool(batch["dense_pitch"][j, near, p]),
                                "nearest_target_valid": bool(batch["pitch_mask"][j, near, p]),
                            }
                            track = dataset.tracks[example["track_id"]]
                            matches = [e for e in track["events"] if e["pitch"] == target_pitch and abs(e["onset"] - example["onset"]) <= recipe["reference_match_tolerance"] + recipe["candidate_group_tolerance"]]
                            tr["near_reference_events"] = [{"onset_offset": e["onset"] - example["onset"], "duration": e["offset"] - e["onset"],
                                                           "positive_label_valid": e.get("positive_label_valid", True)} for e in matches]
                            target_rows.append(tr)
                            tar_stream.write(json.dumps(tr, separators=(",", ":")) + "\n")
                        if j in selected:
                            loc = selected.index(j)
                            abrow = {"arm": arm, "subset": subset, "index": index, "target_pitches": example["target_pitches"],
                                     "candidate_pitches": example["candidate_pitches"],
                                     **{k: {"raw": v[0][loc].tolist(), "count_probability": v[1][loc].tolist()} for k, v in interventions.items()}}
                            abs_stream.write(json.dumps(abrow, separators=(",", ":")) + "\n")
                            ablation_rows.append(abrow)
                if start % 256 == 0 or start + len(indexes) == len(ids):
                    stream.flush()
                    print(json.dumps({"stage": subset, "completed_groups": start + len(indexes), "total_groups": len(ids),
                                      "elapsed_seconds": round(time.monotonic() - started, 1),
                                      "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3, 3)}), flush=True)
    expected = {(a, s, i, p) for a in ARMS for s, ids in plan["subsets"].items() for i in ids for p in examples[i]["target_pitches"]}
    observed = [(r["arm"], r["subset"], r["index"], r["pitch"]) for r in target_rows]
    assert len(observed) == len(set(observed)) == len(expected) == 2024 and set(observed) == expected
    summaries = {}
    for subset, arms in rows_by_subset.items():
        summaries[subset] = {}
        for arm, rows in arms.items():
            main = summarize(rows)
            main["sources"] = {s: summarize([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})}
            main["by_candidate_count"] = {str(c): summarize([r for r in rows if len(r["candidate_pitches"]) == c])
                                          for c in sorted({len(r["candidate_pitches"]) for r in rows})}
            summaries[subset][arm] = main
    ablation_summary = {}
    for subset, ids in plan["head_ablation_ids"].items():
        ablation_summary[subset] = {}
        for arm in ARMS:
            baselines = {r["index"]: r for r in rows_by_subset[subset][arm] if r["index"] in ids}
            abr = [r for r in ablation_rows if r["subset"] == subset and r["arm"] == arm]
            ablation_summary[subset][arm] = {}
            for name in ("mask_zero", "encoded_zero"):
                changed = [{**baselines[r["index"]], **r[name]} for r in abr]
                # Rank eligibility remains the original candidate mask for the diagnostic.
                ablation_summary[subset][arm][name] = {
                    "baseline": summarize([baselines[r["index"]] for r in abr])["ranking"]["raw"],
                    "intervened": summarize(changed)["ranking"]["raw"],
                    "positive_count_zero": sum(bool(r["target_pitches"]) and max(range(7), key=r["count_probability"].__getitem__) == 0 for r in changed),
                }
    assert hashes() == plan["artifact_sha256"]
    verify_commitment(ROOT / DEFAULT_RUN)
    if dataset.feature_directory.exists() and not any(dataset.feature_directory.iterdir()):
        dataset.feature_directory.rmdir()
    result = {"completed": True, "summaries": summaries, "head_ablations": ablation_summary,
              "maximum_count_decomposition_error": max_error,
              "frames": {"primary": local, "nearest": near, "onset": onset, "relative_seconds": times.tolist()},
              "target_rows": len(target_rows), "group_rows": sum(len(v) for arms in rows_by_subset.values() for v in arms.values()),
              "elapsed_seconds": time.monotonic() - started,
              "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
              "unchanged_artifacts": True, "audio_tracks_verified": len(dataset.verified),
              "P2_audio_opened": False, "protected_assets_opened": False, "production_admitted": False,
              "independent_evaluation": False}
    write_json(run / "summary.json", result)
    print(json.dumps({"completed": True, "elapsed_seconds": result["elapsed_seconds"], "target_rows": len(target_rows),
                      "internal": {a: {"ranking": summaries["internal"][a]["ranking"],
                                       "count_zero": summaries["internal"][a]["sequential_rejections"]["count_zero"]}
                                   for a in ARMS}}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("freeze", "infer"), required=True)
    args = parser.parse_args()
    freeze() if args.phase == "freeze" else infer()
