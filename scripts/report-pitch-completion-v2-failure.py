#!/usr/bin/env python3
"""Publish the existing inference audit without updating a training artifact."""
# ruff: noqa: E402
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services/worker"))

from stringtrace_ml.download_guitar_techs_polyphonic import project_path, write_json
from stringtrace_ml.pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment


def load(path: Path):
    return json.loads(project_path(path).read_text())


def score_row(label: str, result: dict, threshold: str) -> str:
    metric = result["thresholds"][threshold]
    return f"| {label} | {result['groups']:,} | {result['targets']:,} | {metric['tp']} | {metric['fp']} | {metric['fn']} | {metric['f1']:.6f} |"


def main() -> None:
    import numpy as np
    run = project_path(DEFAULT_RUN)
    evidence = project_path(run / "reports/failure-diagnosis")
    summary, plan = load(evidence / "summary.json"), load(evidence / "plan.json")
    _, recipe, tracks, examples, sampling = verify_commitment(run)
    official = load(run / "reports/cpu-quality-gate.json")
    original_g2 = load(run / "reports/cpu-implementation-gate.json")
    rows = [json.loads(line) for line in (evidence / "predictions.jsonl").read_text().splitlines() if line.strip()]
    results = summary["results"]
    internal = results["pilot"]["internal_control"]
    trained = results["pilot"]["pilot_training_audit"]
    original = results["diagnostic"]["original_diagnostic"]
    diagnostic_internal = results["diagnostic"]["internal_control"]
    diagnostic_threshold = str(recipe["cpu"]["diagnostic_threshold"])
    reproduced = original["thresholds"][diagnostic_threshold]
    old_metric = original_g2["metrics"]["thresholds"][0]
    if any(reproduced[k] != old_metric[k] for k in ("tp", "fp", "fn")):
        raise ValueError("Original diagnostic gate was not reproduced")
    for t in plan["thresholds"]:
        seq = internal["thresholds"][str(t)]["sequential_target_rejections"]
        if sum(seq.values()) != 370:
            raise ValueError("Target rejection accounting is incomplete")
    if not summary["original_artifacts_unchanged"]:
        raise ValueError("Original artifacts were not preserved")
    for value in summary["oracle_tensor_decoder"].values():
        if value != {"tp": 370, "fp": 0, "fn": 0}:
            raise ValueError("Known-output target sanity check failed")

    csv_path = evidence / "target-attribution.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "example_index", "source", "onset", "target_pitch",
            "predicted_count", "probability_count_zero", "raw_pitch_probability",
            "joint_probability", "absent_pitch_rank", "rejection_at_0.1",
        ])
        writer.writeheader()
        for row in rows:
            if row["subset"] != "internal_control" or not row["target_pitches"]:
                continue
            raw = np.asarray(row["completion_probability"])
            p0 = row["cardinality_probability"][0]
            joint = raw * (1 - p0)
            joint[np.asarray(row["candidate_pitches"]) - 40] = -1
            order = np.argsort(-joint, kind="stable")
            ranks = np.empty(49, dtype=int)
            ranks[order] = np.arange(49)
            for pitch in row["target_pitches"]:
                p = pitch - 40
                reason = ("count_zero" if row["predicted_count"] == 0 else
                          "rank_outside_count" if ranks[p] >= row["predicted_count"] else
                          "threshold" if joint[p] < .1 else "recovered")
                writer.writerow({
                    "model": row["model"], "example_index": row["example_index"],
                    "source": row["source"], "onset": row["onset"], "target_pitch": pitch,
                    "predicted_count": row["predicted_count"], "probability_count_zero": p0,
                    "raw_pitch_probability": raw[p], "joint_probability": joint[p],
                    "absent_pitch_rank": int(ranks[p]) + 1, "rejection_at_0.1": reason,
                })

    training_logs = [json.loads(line) for line in (run / "reports/training.jsonl").read_text().splitlines() if line.strip()]
    last_losses = {stage: [r for r in training_logs if r["stage"] == stage + "-epoch-complete"][-1]["mean_losses"]
                   for stage in ("cpu-diagnostic", "cpu-pilot")}
    pilot_eligible = sum(49 - len(examples[i]["candidate_pitches"]) for i in sampling["pilot"])
    pilot_targets = sum(len(examples[i]["target_pitches"]) for i in sampling["pilot"])
    internal_eligible = sum(49 - len(examples[i]["candidate_pitches"]) for i in sampling["internal"])
    source_audit = {
        "tracks_by_role_source_label_policy": dict(Counter(
            str((t["role"], t["source"], t["label_policy"])) for t in tracks)),
        "auxiliary_groups_by_source_role": dict(Counter(
            str((e["role"], e["source"])) for e in examples if e["auxiliary_only"])),
        "cpu_auxiliary_counts": {k: sum(examples[i]["auxiliary_only"] for i in sampling[k]) for k in ("diagnostic", "pilot")},
        "pilot_completion_elements": pilot_eligible, "pilot_positive_completion_elements": pilot_targets,
        "pilot_positive_element_fraction": pilot_targets / pilot_eligible,
        "all_zero_internal_brier": 370 / internal_eligible,
        "observed_official_internal_brier": official["brier"],
        "last_original_epoch_losses": last_losses,
    }
    write_json(evidence / "source-and-loss-audit.json", source_audit)
    profiles = {}
    for model_name, subset in (
        ("pilot", "internal_control"), ("pilot", "pilot_training_audit"),
        ("diagnostic", "internal_control"), ("diagnostic", "original_diagnostic"),
    ):
        selected = [r for r in rows if r["model"] == model_name and r["subset"] == subset and r["target_pitches"]]
        top_pitches, ranges, deviations = [], [], []
        for row in selected:
            probability = np.asarray(row["completion_probability"])
            absent = np.ones(49, dtype=bool)
            absent[np.asarray(row["candidate_pitches"]) - 40] = False
            top_pitches.append(int(np.where(absent, probability, -1).argmax()) + 40)
            ranges.append(float(np.ptp(probability[absent])))
            deviations.append(float(probability[absent].std()))
        profiles[f"{model_name}/{subset}"] = {
            "positive_groups": len(selected), "top1_absent_pitch_distribution": dict(Counter(top_pitches)),
            "mean_within_group_probability_range": float(np.mean(ranges)),
            "mean_within_group_probability_standard_deviation": float(np.mean(deviations)),
            "interpretation_limit": "Descriptive output separation; not a causal architecture or gradient attribution.",
        }
    write_json(evidence / "pitch-ranking-profile.json", profiles)
    rejection = internal["thresholds"]["0.1"]["sequential_target_rejections"]
    p0, raw, joint, rank = (internal[k] for k in (
        "positive_group_p0", "target_raw_probability", "target_joint_probability", "target_absent_rank_one_based"))
    cf = internal["thresholds"]["0.1"]["attribution_counterfactuals"]
    aux = summary["silence_ablation"]["pilot"]
    training_ce = last_losses["cpu-pilot"]["cardinality"]
    diag_ce = last_losses["cpu-diagnostic"]["cardinality"]
    pipeline = [
        "# Pitch completion v2：零补回原因分析",
        "",
        "日期：2026-11-25。状态：诊断完成；原试训仍为 G3 未通过。",
        "",
        f"**保存的试训模型没有形成有效补音预测。** 对全部 370 个内部漏音目标逐个推理，"
        f"在原阈值 0.1 下，{rejection['count_zero']} 个首先被“补音数量为零”淘汰，"
        f"{rejection['rank_outside_nonzero_count']} 个在非零数量组中被音高排序淘汰，"
        f"{rejection['threshold_after_count_and_rank']} 个在通过数量和排序后被置信度阈值淘汰；"
        f"正确补回 {rejection['recovered']} 个。目标张量和统计链路没有吞掉这些目标。",
        "",
        "## 1. 直接淘汰环节",
        "",
        "冻结解码规则为：先预测补音数量，再将缺失音高按联合分数排序，"
        "最后取数量上限内且超过阈值的音高。联合分数为"
        " `sigmoid(音高输出) × [1 − P(补音数量为零)]`。",
        "因此数量头既能通过零数量直接关闭输出，也会压低每个音高的联合分数。",
        "",
        "| 原阈值 | 数量为零 | 排名超过非零数量 | 通过数量与排序后低于阈值 | 正确补回 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in plan["thresholds"]:
        seq = internal["thresholds"][str(t)]["sequential_target_rejections"]
        pipeline.append(f"| {t:.1f} | {seq['count_zero']} | {seq['rank_outside_nonzero_count']} | {seq['threshold_after_count_and_rank']} | {seq['recovered']} |")
    pipeline += [
        "",
        "以上为按解码顺序互斥计数；前一环节被淘汰的目标仍可能同时存在后续问题。",
        f"370 个正例的数量预测分布为 `{json.dumps(internal['predicted_count_positive'], ensure_ascii=False, sort_keys=True)}`"
        "（键为预测数量，值为组数）。",
        f"P(数量为零) 中位数为 {p0['median']:.4f}；真实目标的原始音高概率中位数为"
        f" {raw['median']:.4f}，联合分数中位数为 {joint['median']:.4f}，最大值为 {joint['max']:.4f}。",
        f"真实目标在未出现音高中的排名中位数为 {rank['median']:.1f}；"
        f"排第 1 的仅 {internal['target_rank_top1']}/370，前 3 的为 {internal['target_rank_top3']}/370。",
        "",
        "原始全内部集包含 10,580 组。在阈值 0.1 下错加 177 个、0.2 下错加 62 个，"
        "0.3 及以上不添加；所有阈值 TP 都为零。上述错加数引用原正式报告，"
        "不与本次 370 正例加 370 阴性标签对照的审计子集混用。",
        "",
        "## 2. 为什么数量和音高没有学好",
        "",
        "此次 CPU 试训只在 8,192 组样本上从零训练 1 轮、1,024 次更新。"
        "诊断模型在另一批 512 组样本上反复训练 40 轮、2,560 次更新；"
        "试训重新初始化，没有继承诊断快照。两个训练列表仅重合 137 组。",
        "",
        "在相同原阈值 0.5 下复现并对照：",
        "",
        "| 模型与数据 | 组数 | 目标数 | TP | FP | FN | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        score_row("诊断模型 / 原 512 个已训练组", original, "0.5"),
        score_row("试训模型 / 固定 1,024 个实际训练组", trained, "0.5"),
        score_row("试训模型 / 740 个内部审计组", internal, "0.5"),
        score_row("诊断模型 / 同一 740 个内部审计组", diagnostic_internal, "0.5"),
        "",
        f"再看原网格最低阈值 0.1：试训模型在实际训练组的 642 个目标中仅补回"
        f" {trained['thresholds']['0.1']['tp']} 个，错加 {trained['thresholds']['0.1']['fp']} 个，"
        f"召回 {trained['thresholds']['0.1']['recall']:.2%}、"
        f"F1={trained['thresholds']['0.1']['f1']:.6f}。因此训练侧拟合本身已经不足，"
        "不能把内部零补回全部归因于来源差异。",
        f"已经反复拟合 40 轮的诊断模型在同一内部审计集也仅补回"
        f" {diagnostic_internal['thresholds']['0.1']['tp']}/370，错加"
        f" {diagnostic_internal['thresholds']['0.1']['fp']} 个；"
        "小样本过拟合成功没有形成有效内部迁移，增加轮数不是已经证实的单独解法。",
        "",
        "这里的训练侧指标只衡量已训练组的拟合程度，不能称为泛化结果。"
        "内部审计组包含全部 370 个正例及预先固定的 370 个阴性标签对照，"
        "不用于重选阈值，也不是新的独立评测。",
        "",
        f"原训练日志的数量分类平均损失：试训 {training_ce:.6f}，"
        f"诊断最后一轮 {diag_ce:.6f}。这与两者实际预测的差异一致，"
        "但不能仅据损失确定需要多少轮训练。",
        "",
        "来源差异已经由输入清单确认：",
        "",
        "| 来源 | 试训组数 | 内部组数 | 内部漏音目标 |",
        "| --- | ---: | ---: | ---: |",
        "| GuitarSet | 7,585 | 0 | 0 |",
        "| 旧 Guitar-TECHS | 525 | 0 | 0 |",
        "| AG-PT | 0 | 10,295 | 366 |",
        "| 原创合成 | 82 | 285 | 4 |",
        "",
        "所有 AG-PT 条目落在内部侧；CPU 实际补全训练没有这个来源。"
        "内部目标主要检验跨来源迁移，与诊断中主要的 GuitarSet 拟合任务不同。",
        "新增 P1 录音的 64 个视图、11,042 个辅助窗口也没有进入 G2/G3："
        "它们不提供补全数量或完整阴性标签，只能在后续完整训练中参与辅助监督，"
        "而 MPS 完整训练未启动。下载和冻结这些数据不等于本次试训已经使用了它们。",
        "",
        "已确认的是训练侧拟合表现和来源构成；增加轮数能改善多少、"
        "来源差异贡献了多少，仍需另一个事前冻结的受控实验，不能由本次诊断精确分摊。",
        "",
        "## 3. 低损失为什么没有预示有效补音",
        "",
        f"试训虽然按组均衡采样，但 {pilot_eligible:,} 个可监督音高位置中只有"
        f" {pilot_targets:,} 个正标签，占 {pilot_targets / pilot_eligible:.2%}。"
        "按全部未出现音高平均的补全损失，不能直接代表漏音正例的召回。",
        f"原试训补全平均损失为 {last_losses['cpu-pilot']['completion']:.6f}，"
        "需要与数量分类、真实目标排名和实际解码结果一起判断。",
        "",
        f"正式内部 Brier 为 {official['brier']:.6f}；"
        f"在同样音高位置上始终输出零概率的基线为 {370 / internal_eligible:.6f}。"
        "绝对值小主要受稀疏标签影响，并不证明校准或召回合格。",
        "",
        "## 4. 反事实检查与标签链路验证",
        "",
        "下表仅用于解释原阈值 0.1 的阻塞位置。使用真值数量属于 oracle，"
        "不代表模型具有这个能力；移除数量上限的额外输出也不能作为改进后的正式分数。",
        "",
        "| 归因检查 | TP | FP | FN |",
        "| --- | ---: | ---: | ---: |",
    ]
    names = {
        "remove_threshold_only": "只移除概率阈值，保留预测数量",
        "oracle_count": "使用真值数量，保留联合分数和阈值",
        "remove_count_limit": "取消数量上限，保留联合分数阈值",
        "remove_count_head": "使用真值数量与原始音高概率",
        "raw_probability_only": "仅按原始音高概率输出所有音高",
    }
    for key, label in names.items():
        counts = cf[key]
        pipeline.append(f"| {label} | {counts['tp']} | {counts['fp']} | {counts['fn']} |")
    pipeline += [
        "",
        "实际张量目标与清单完全一致，监督权重均为 1，目标与已有候选掩码无交集。"
        "将真实目标编码成已知正确的输出，通过原解码器和原计数链路，"
        "全部原阈值均得到 TP=370、FP=0、FN=0。因此本次零补回并非目标被掩掉、"
        "索引错位或评估不计正例。",
        "",
        "此检查没有把音频标注真实性自动认证为正确。AG-PT 使用 positive-only 标签，"
        "阴性标签对照表示“现有参考没有额外目标”，不证明真实音频没有其他漏标。"
        "真实标注完整性与可听性仍是单独的证据限制。",
        "",
        f"另在固定 32 个内部正例、32 个阴性标签组上将输入特征置零：试训模型"
        f" {aux['count_changed']}/64 组数量预测变化、{aux['top1_pitch_changed']}/64 组首位音高变化；"
        f"全音高概率平均绝对变化的均值为 {aux['completion_probability_mean_absolute_change']['mean']:.6f}。"
        "这只能说明输出对输入特征的敏感性；置零是分布外干预，"
        "不能据此证明音频识别有效，或单独认定模型完全忽略音频。",
        "",
        "## 5. 后续实验应解决什么",
        "",
        "| 假设 | 诊断结论 |",
        "| --- | --- |",
        "| H1：有效目标被张量、掩码或计数吞掉 | REJECTED；实际张量与清单一致，已知正确输出在全部阈值计回 370 个目标。此结论不认证音频标注真实性。 |",
        "| H2：数量头把漏音组预测为零 | CONFIRMED；364/370 个正例预测为零，直接关闭输出。 |",
        "| H3：真实音高排序与联合分数不足 | CONFIRMED；剩余 6 个正例首位均为错音，真实目标中位排名为 14，联合分数中位数为 0.0636。 |",
        "| H4：训练拟合不足及来源迁移失败 | 拟合不足与来源差异均有直接证据；训练轮数、来源、辅助监督各自的因果贡献仍 INCONCLUSIVE。 |",
        "",
        "先把“能拟合实际训练组”和“能迁移到内部来源”分开验证。"
        "新的小规模实验应提前固定训练预算、训练侧审计子集和停止条件，"
        "逐轮记录数量预测、正例音高排名和原解码规则下的 TP/FP/FN；"
        "用结果决定是否值得进入完整训练，而不是直接扩大到 MPS。",
        "",
        "同时明确 CPU 检查与 P1 辅助窗口的用途。可在保持补全数据、"
        "解码器和阈值不变的条件下，对照增加拟合预算及加入已批准 P1 辅助监督的影响。"
        "如研究 AG-PT 迁移，必须另行冻结合法的训练、选择边界，"
        "不得把已观察内部组直接转入训练后继续宣称独立验证。",
        "",
        "放宽阈值或去掉数量限制只能暴露原模型的预测，不能替代音高辨别和数量校准。"
        "本次没有执行新训练、修改配方、重选阈值或启用新模型。",
        "",
        "## 6. 证据与保存",
        "",
        "诊断先冻结抽样方案，再加载已有快照做 CPU 推理，执行了零次优化器更新。"
        "原输入、代码、配方、状态、训练日志、门禁报告和两份快照的 SHA-256"
        "在诊断前后一致。没有读取 P2 或受保护评测音频。",
        "",
        "支撑文件位于 `apps/api/data/training/pitch-completion-v2-run/reports/failure-diagnosis/`：",
        "",
        "- `plan.json`：事前固定的范围、样本列表、原制品哈希和归因规则。",
        "- `summary.json`：两个快照的聚合预测、反事实、张量检查及原制品保留结果。",
        "- `target-attribution.csv`：两个模型对全部内部漏音目标的数量、音高概率、排名和淘汰原因。",
        "- `predictions.jsonl`：逐组原始音高概率、数量概率、解码输出与实际张量审计。",
        "- `source-and-loss-audit.json`：冻结来源、辅助样本用途、标签稀疏度和原训练损失。",
        "- `pitch-ranking-profile.json`：正例首位音高分布与音高概率区分程度。",
        "- `silence-ablation.json`、`execution.log`：固定特征干预结果与完整诊断执行日志。",
        "",
        "本次不写 NPY 磁盘缓存；推理结束已移除产生的空特征目录。"
        "两份快照、原始数据和审计证据均保留。",
        "",
    ]
    report = project_path(ROOT / "pitch-completion-v2-failure-analysis.md")
    report.write_text("\n".join(pipeline), encoding="utf-8")
    print(json.dumps({"report": report.name, "original_g2_reproduced": True,
                      "target_attribution_rows": 740, "original_artifacts_unchanged": True,
                      "direct_rejections_at_0.1": rejection, "pilot_training_audit_at_0.5": trained["thresholds"]["0.5"]}))


if __name__ == "__main__":
    main()
