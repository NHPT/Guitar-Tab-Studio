#!/usr/bin/env python3
"""Render the verified temporal intervention audit as a Chinese report."""
import importlib.util
import json
import os
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-intervention-v1"
CACHE = ROOT / ".tmp/intervention-v1-plot"
REPORT = ROOT / "pitch-completion-v2-intervention-result.md"
FIGURE = ROOT / "pitch-completion-v2-intervention-results.png"
SVG = ROOT / "pitch-completion-v2-intervention-results.svg"
ARMS = {"budget": "固定预算", "budget_p1": "固定预算＋P1"}
VARIANTS = {
    "pre_fixed": "移除攻击前",
    "attack_fixed": "移除攻击段",
    "decay_fixed": "移除衰减段",
    "attack_recomputed": "攻击段＋重算RMS",
}
COLORS = {"budget": "#276b9d", "budget_p1": "#ce6840"}


def read(name):
    return json.loads((RUN / name).read_text())


def rows(name):
    return [json.loads(line) for line in (RUN / name).read_text().splitlines() if line.strip()]


def plotting():
    CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(CACHE)
    spec = importlib.util.find_spec("matplotlib")
    package = Path(spec.origin).parent.resolve()
    assert package.is_relative_to(ROOT)
    source = (package / "font_manager.py").read_text()
    version = re.search(r"^    __version__ = (\d+)$", source, flags=re.MULTILINE)[1]
    entries = []
    for filename, weight in (("DejaVuSans.ttf", 400), ("DejaVuSans-Bold.ttf", 700)):
        entries.append({
            "__class__": "FontEntry",
            "fname": str(package / "mpl-data/fonts/ttf" / filename),
            "name": "DejaVu Sans", "style": "normal", "variant": "normal",
            "weight": weight, "stretch": "normal", "size": "scalable",
        })
    (CACHE / f"fontlist-v{version}.json").write_text(json.dumps({
        "__class__": "FontManager", "_version": int(version),
        "_FontManager__default_weight": "normal", "default_size": None,
        "defaultFamily": {"ttf": "DejaVu Sans", "afm": "Helvetica"},
        "afmlist": [], "ttflist": entries,
    }))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "path",
    })
    return plt


def render(summary, records):
    plt = plotting()
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), constrained_layout=True)
    names = list(VARIANTS)
    labels = ["Pre", "Attack", "Decay", "Attack + RMS"]
    x = np.arange(len(names))
    for ax, arm in zip(axes[0], ARMS):
        muted = summary["target_summary"][arm]["palm-mute"]
        target = [muted[name]["target_delta"]["median"] for name in names]
        competitor = [muted[name]["competitor_delta"]["median"] for name in names]
        target_low = [value - muted[name]["target_delta"]["p25"]
                      for value, name in zip(target, names)]
        target_high = [muted[name]["target_delta"]["p75"] - value
                       for value, name in zip(target, names)]
        competitor_low = [value - muted[name]["competitor_delta"]["p25"]
                          for value, name in zip(competitor, names)]
        competitor_high = [muted[name]["competitor_delta"]["p75"] - value
                           for value, name in zip(competitor, names)]
        ax.axhline(0, color="#777", linewidth=.8)
        ax.bar(x - .18, target, .34, yerr=[target_low, target_high],
               color=COLORS[arm], alpha=.9, capsize=3, label="Target median (IQR)")
        ax.bar(x + .18, competitor, .34, yerr=[competitor_low, competitor_high],
               color="#3b4148", alpha=.82, capsize=3, label="Fixed competitor median (IQR)")
        ax.set(title=f"{'Budget' if arm == 'budget' else 'Budget + P1'}: 109 palm-mute targets",
               ylabel="Variant - baseline pitch score")
        ax.set_xticks(x, labels, rotation=13)
        ax.legend(fontsize=8)
    ax = axes[1, 0]
    for arm in ARMS:
        selected = [row for row in records if row["arm"] == arm
                    and row["technique"] == "palm-mute"
                    and row["variant"] == "attack_fixed"]
        ax.scatter([row["competitor_delta"] for row in selected],
                   [row["target_delta"] for row in selected],
                   s=24, alpha=.62, edgecolors="none", color=COLORS[arm],
                   label="Budget" if arm == "budget" else "Budget + P1")
    limits = (-1, 1)
    ax.axhline(0, color="#aaa", linewidth=.7)
    ax.axvline(0, color="#aaa", linewidth=.7)
    ax.plot(limits, limits, "--", color="#777", linewidth=.8)
    ax.set(xlim=limits, ylim=limits,
           title="Attack removal: paired target vs fixed competitor",
           xlabel="Fixed competitor score change",
           ylabel="Target score change")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    shift = {"budget": -.18, "budget_p1": .18}
    for arm in ARMS:
        control = summary["controls"]["training"][arm]["attack"]
        baseline = control["baseline"]
        fp_delta = [control[name]["fp"] - baseline["fp"] for name in names]
        tp_delta = [control[name]["tp"] - baseline["tp"] for name in names]
        bars = ax.bar(x + shift[arm], fp_delta, .34, color=COLORS[arm],
                      label="Budget" if arm == "budget" else "Budget + P1")
        for bar, value in zip(bars, tp_delta):
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y + (.8 if y >= 0 else -.8),
                    f"TP {value:+d}", ha="center",
                    va="bottom" if y >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#777", linewidth=.8)
    ax.set(title="Complete-label training control (attack score)",
           ylabel="False-positive change from baseline")
    ax.set_xticks(x, labels, rotation=13)
    ax.legend(fontsize=8)
    fig.suptitle("Frozen-weight temporal interventions", fontsize=16, fontweight="bold")
    fig.savefig(FIGURE, dpi=160)
    fig.savefig(SVG)
    SVG.write_text("\n".join(line.rstrip() for line in SVG.read_text().splitlines()) + "\n")
    plt.close(fig)


def fmt(value):
    return f"{value:+.4f}"


def spread(value):
    return f"{value['p10']:+.3f} / {value['median']:+.3f} / {value['p90']:+.3f}"


def main():
    summary, verification = read("summary.json"), read("verification.json")
    assert verification["passed"]
    records = rows("targets.jsonl")
    render(summary, records)
    normalization_pair = {}
    for arm in ARMS:
        selected = [row for row in records
                    if row["arm"] == arm and row["technique"] == "palm-mute"]
        by_key = {(row["index"], row["variant"]): row for row in selected}
        target_extra, specificity_extra = [], []
        for index in sorted({row["index"] for row in selected}):
            fixed = by_key[(index, "attack_fixed")]
            recomputed = by_key[(index, "attack_recomputed")]
            target_extra.append(recomputed["target_delta"] - fixed["target_delta"])
            specificity_extra.append(
                recomputed["specificity_delta"] - fixed["specificity_delta"])
        normalization_pair[arm] = {
            "target_median": float(np.median(target_extra)),
            "target_abs_p90": float(np.quantile(np.abs(target_extra), .9)),
            "specificity_median": float(np.median(specificity_extra)),
            "specificity_abs_p90": float(np.quantile(np.abs(specificity_extra), .9)),
        }
    muted = {arm: summary["target_summary"][arm]["palm-mute"] for arm in ARMS}
    attack = {arm: muted[arm]["attack_fixed"] for arm in ARMS}
    evidence = []
    for arm in ARMS:
        metric = attack[arm]
        evidence.append(
            f"{ARMS[arm]}攻击移除的目标/竞争音中位变化为 "
            f"{fmt(metric['target_delta']['median'])}/{fmt(metric['competitor_delta']['median'])}，"
            f"目标下降更多 {metric['target_decreased_more']}/109")
    both_specific = all(metric["specificity_delta"]["median"] < 0 for metric in attack.values())
    both_competitor_dominant = all(
        metric["specificity_delta"]["median"] > 0
        and metric["target_decreased_more"] < metric["targets"] / 2
        for metric in attack.values())
    if both_specific:
        conclusion = "两个模型均出现目标分数比固定竞争音下降更多的中位趋势，但仍需结合方向计数、排名和完整标签控制判断强度。"
    elif both_competitor_dominant:
        conclusion = "攻击移除主要削弱固定竞争音而非正确目标，攻击段证据没有被稳定归属给正确音高。"
    else:
        conclusion = "两个模型未形成一致的目标特异攻击依赖，不能把攻击段高能量直接解释为正确目标证据。"
    text = [
        "# 固定权重攻击/上下文干预结果",
        "",
        f"**结论：{conclusion}**",
        "",
        "；".join(evidence) + "。",
        "",
        "![固定权重时间干预结果](pitch-completion-v2-intervention-results.png)",
        "",
        "上排显示闷音目标与固定竞争音的配对分数变化中位数及四分位范围；"
        "左下为攻击移除的逐目标配对变化；右下为完整标签训练控制的误报变化，柱上标注 TP 变化。",
        "",
        "## 1. 实验边界",
        "",
        "两个第 40 轮模型、发声音高合同、样本、固定竞争音、门控区间、RMS 规则和阈值均在推理前锁定。"
        "没有训练、改权重、改标签或改变生产解码。主分析是 109 个攻击时刻可信的闷音目标；"
        "描述性分析覆盖 147 个可信内部目标；完整标签控制为 1,257 组。",
        "",
        "主干预使用未干预 2.56 秒原窗的固定 RMS。软门控中央衰减 60dB，两端各用 10ms 半余弦过渡。"
        "`attack_recomputed` 与 `attack_fixed` 的门控波形完全相同，只重新计算门控后整窗 RMS。",
        "",
        "## 2. 目标与固定竞争音",
        "",
        "表中均为变体减基线。`特异变化 = 目标变化 − 竞争音变化`；负值表示目标下降更多。"
        "",
        "|模型|干预|目标变化 P10 / 中位 / P90|竞争音变化 P10 / 中位 / P90|特异变化 P10 / 中位 / P90|目标下降更多|绝对变化≥0.05 目标 / 竞争音|排名改善 / 变差|Top1 基线→变体|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        for variant, variant_label in VARIANTS.items():
            metric = muted[arm][variant]
            text.append(
                f"|{arm_label}|{variant_label}|{spread(metric['target_delta'])}|"
                f"{spread(metric['competitor_delta'])}|"
                f"{spread(metric['specificity_delta'])}|"
                f"{metric['target_decreased_more']}/109|"
                f"{metric['target_abs_change_ge_005']} / "
                f"{metric['competitor_abs_change_ge_005']}|"
                f"{metric['rank_improved']} / {metric['rank_worsened']}|"
                f"{metric['baseline_top1']}→{metric['variant_top1']}|")
    text += [
        "",
        "软门控是宽带干预。目标下降更多说明该输入区间对目标分数的贡献大于固定竞争音，"
        "但不证明贡献只来自目标基频，也不证明模型已正确完成弦品归属。",
        "",
        "## 3. 补全头与实际解码",
        "",
        "|模型|干预|补全目标变化中位数|补全竞争音变化中位数|目标实际补回 基线→变体|数量预测改变|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        for variant, variant_label in VARIANTS.items():
            metric = muted[arm][variant]
            text.append(
                f"|{arm_label}|{variant_label}|"
                f"{fmt(metric['completion_target_delta']['median'])}|"
                f"{fmt(metric['completion_competitor_delta']['median'])}|"
                f"{metric['baseline_target_decoded']}→{metric['variant_target_decoded']}|"
                f"{metric['count_changed']}/109|")
    text += [
        "",
        "## 4. RMS 归一化对照",
        "",
        "攻击固定 RMS 与攻击重算 RMS 使用同一个门控波形。两者结果之差只来自归一化分母，"
        "因此不能把 `attack_recomputed` 的额外变化误认为攻击内容本身的证据。",
        "",
        "|模型|固定RMS目标变化|重算RMS目标变化|固定RMS特异变化|重算RMS特异变化|",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        fixed = muted[arm]["attack_fixed"]
        recomputed = muted[arm]["attack_recomputed"]
        text.append(
            f"|{arm_label}|{fmt(fixed['target_delta']['median'])}|"
            f"{fmt(recomputed['target_delta']['median'])}|"
            f"{fmt(fixed['specificity_delta']['median'])}|"
            f"{fmt(recomputed['specificity_delta']['median'])}|")
    text += [
        "",
        "配对比较进一步隔离归一化本身的额外影响：",
        "",
        "|模型|重算−固定：目标中位数|目标绝对差P90|重算−固定：特异变化中位数|特异变化绝对差P90|",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        pair = normalization_pair[arm]
        text.append(
            f"|{arm_label}|{fmt(pair['target_median'])}|{pair['target_abs_p90']:.4f}|"
            f"{fmt(pair['specificity_median'])}|{pair['specificity_abs_p90']:.4f}|")
    text += [
        "",
        "## 5. 完整标签控制",
        "",
        "活动真值和负标签掩码沿用原 local 四帧，已有候选不参与计数。"
        "下表报告候选起音后 0–80ms 音高均值在固定阈值 0.5 下的 TP/FP。",
        "",
        "|集合|模型|基线 TP / FP|移除攻击前|移除攻击段|移除衰减段|攻击段＋重算RMS|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subset, subset_label in (("training", "训练完整标签"), ("internal", "内部完整标签")):
        for arm, arm_label in ARMS.items():
            control = summary["controls"][subset][arm]["attack"]
            values = [control["baseline"]] + [control[name] for name in VARIANTS]
            text.append(
                f"|{subset_label}|{arm_label}|" +
                "|".join(f"{value['tp']} / {value['fp']}" for value in values) + "|")
    budget_control = summary["controls"]["training"]["budget"]["attack"]
    p1_control = summary["controls"]["training"]["budget_p1"]["attack"]
    text += [
        "",
        f"衰减段门控从 80ms 开始，但 0–80ms 攻击分数的训练 TP 仍从 "
        f"{budget_control['baseline']['tp']}→{budget_control['decay_fixed']['tp']}、"
        f"{p1_control['baseline']['tp']}→{p1_control['decay_fixed']['tp']}，FP 从 "
        f"{budget_control['baseline']['fp']}→{budget_control['decay_fixed']['fp']}、"
        f"{p1_control['baseline']['fp']}→{p1_control['decay_fixed']['fp']}。"
        "这说明早窗输出受后续上下文和非局部归一化影响，不能解释成只读取早窗的因果检测。",
        "",
        "## 6. 独立复核",
        "",
        f"- 生产推理生成 {summary['inference']['variant_features']:,} 份干预特征、"
        f"{summary['inference']['model_records']:,} 条双模型记录。",
        f"- 独立重新读取音频并重放 {verification['variant_features_replayed']:,} 份干预特征；"
        f"最大绝对误差 {max(verification['max_error'].values()):.8g}，"
        f"跨 0.5 阈值次数 {sum(verification['threshold_flips'].values())}。",
        f"- 特征身份检查覆盖 {summary['inference']['identity_groups']} 组；"
        f"基线最大误差 {max(summary['inference']['identity_max_error'].values()):.8g}。",
        f"- 独立汇总复核 {summary['target_records']:,} 条目标/竞争音记录和"
        f" {summary['control_records']:,} 条完整标签控制记录。",
        "",
        "## 7. 解释限制与下一步",
        "",
        "输入门控影响所有频率，且卷积、跨时间 GroupNorm 和整窗特征使输出具有非局部依赖。"
        "本实验能够区分攻击前、攻击段和衰减段的输入依赖，但不能把这种依赖等同于因果音高归属。"
        "固定竞争音是按基线最强非目标预先选择，变化量受这一基线条件约束，因此必须同时看全候选排名；"
        "内部样本已用于多轮诊断，不属于独立泛化验证。",
        "",
        "本轮攻击移除的特异变化在两个模型中均为正，且固定 RMS 与重算 RMS 接近。"
        "下一步不应扩大训练，而应做音高条件的频带干预：分别遮蔽目标音和固定竞争音的基频/谐波带，"
        "保持同一时间门控和固定 RMS，检查攻击能量是否在频率前端或编码器中被路由给了错误音高。"
        "只有明确错误归属发生在哪一层后，才判断应改造前端还是稠密证据到补全头的传递。",
        "",
        "证据：",
        "",
        "- [预注册](pitch-completion-v2-intervention-preregistration.md)",
        "- [冻结计划](apps/api/data/training/pitch-completion-v2-intervention-v1/plan.json)",
        "- [推理汇总](apps/api/data/training/pitch-completion-v2-intervention-v1/summary.json)",
        "- [独立重放](apps/api/data/training/pitch-completion-v2-intervention-v1/verification.json)",
        "- [目标与竞争音记录](apps/api/data/training/pitch-completion-v2-intervention-v1/targets.jsonl)",
        "- [完整标签控制](apps/api/data/training/pitch-completion-v2-intervention-v1/controls.jsonl)",
        "- [矢量图](pitch-completion-v2-intervention-results.svg)",
        "",
    ]
    REPORT.write_text("\n".join(text))
    print(json.dumps({
        "report": REPORT.name,
        "figures": [FIGURE.name, SVG.name],
    }))


if __name__ == "__main__":
    main()
