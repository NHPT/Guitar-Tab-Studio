#!/usr/bin/env python3
"""Render verified target/competitor band intervention evidence."""
import importlib.util
import json
import os
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-band-intervention-v1"
CACHE = ROOT / ".tmp/band-intervention-v1-plot"
REPORT = ROOT / "pitch-completion-v2-band-intervention-result.md"
FIGURE = ROOT / "pitch-completion-v2-band-intervention-results.png"
SVG = ROOT / "pitch-completion-v2-band-intervention-results.svg"
ARMS = {"budget": "固定预算", "budget_p1": "固定预算＋P1"}
COLORS = {"budget": "#276b9d", "budget_p1": "#ce6840"}
VARIANTS = {
    "target_fundamental": "目标基频",
    "target_harmonics": "目标谐波",
    "target_all": "目标全部",
    "competitor_fundamental": "竞争音基频",
    "competitor_harmonics": "竞争音谐波",
    "competitor_all": "竞争音全部",
    "target_unique": "目标独有",
    "competitor_unique": "竞争音独有",
    "shared": "共享频带",
    "target_all_pre": "目标全部·攻击前",
    "competitor_all_pre": "竞争音全部·攻击前",
}
MAIN = (
    "target_fundamental", "target_harmonics", "target_all",
    "competitor_fundamental", "competitor_harmonics", "competitor_all",
)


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
    labels = ["T fund.", "T harm.", "T all", "C fund.", "C harm.", "C all"]
    x = np.arange(len(MAIN))
    for ax, arm in zip(axes[0], ARMS):
        muted = summary["target_summary"][arm]["palm-mute"]
        target = [muted[name]["target_delta"]["median"] for name in MAIN]
        competitor = [muted[name]["competitor_delta"]["median"] for name in MAIN]
        target_error = [
            [value - muted[name]["target_delta"]["p25"] for value, name in zip(target, MAIN)],
            [muted[name]["target_delta"]["p75"] - value for value, name in zip(target, MAIN)],
        ]
        competitor_error = [
            [value - muted[name]["competitor_delta"]["p25"]
             for value, name in zip(competitor, MAIN)],
            [muted[name]["competitor_delta"]["p75"] - value
             for value, name in zip(competitor, MAIN)],
        ]
        ax.axhline(0, color="#777", linewidth=.8)
        ax.bar(x - .18, target, .34, yerr=target_error, capsize=3,
               color=COLORS[arm], label="Target median (IQR)")
        ax.bar(x + .18, competitor, .34, yerr=competitor_error, capsize=3,
               color="#3b4148", alpha=.82, label="Fixed competitor median (IQR)")
        ax.set(title=f"{'Budget' if arm == 'budget' else 'Budget + P1'}: 109 palm-mute targets",
               ylabel="Variant - baseline pitch score")
        ax.set_xticks(x, labels, rotation=14)
        ax.legend(fontsize=8)
    ax = axes[1, 0]
    for arm in ARMS:
        selected = [row for row in records
                    if row["arm"] == arm and row["technique"] == "palm-mute"]
        by_key = {(row["index"], row["variant"]): row for row in selected}
        ids = sorted({row["index"] for row in selected})
        target_selectivity = [by_key[(index, "target_all")]["specificity_delta"]
                              for index in ids]
        competitor_selectivity = [by_key[(index, "competitor_all")]["specificity_delta"]
                                  for index in ids]
        ax.scatter(competitor_selectivity, target_selectivity, s=24, alpha=.62,
                   edgecolors="none", color=COLORS[arm],
                   label="Budget" if arm == "budget" else "Budget + P1")
    ax.axhline(0, color="#777", linewidth=.8)
    ax.axvline(0, color="#777", linewidth=.8)
    ax.set(title="Cross-selectivity (desired: lower-right)",
           xlabel="Competitor-band specificity delta (>0 desired)",
           ylabel="Target-band specificity delta (<0 desired)",
           xlim=(-1, 1), ylim=(-1, 1))
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    shifts = {"budget": -.18, "budget_p1": .18}
    diagnostic_names = ("target_fundamental", "target_harmonics",
                        "competitor_fundamental", "competitor_harmonics")
    diagnostic_labels = ["T fund.", "T harm.", "C fund.", "C harm."]
    dx = np.arange(len(diagnostic_names))
    for arm in ARMS:
        diagnostic = summary["diagnostics"][arm]["palm-mute"]
        power = [100 * diagnostic[name]["removed_power_fraction_mean"]["median"]
                 for name in diagnostic_names]
        ax.bar(dx + shifts[arm], power, .34, color=COLORS[arm],
               label="Budget" if arm == "budget" else "Budget + P1")
    ax.set(title="Actually removed attack-band evidence",
           ylabel="Median removed spectral power (%)")
    ax.set_xticks(dx, diagnostic_labels, rotation=13)
    ax.legend(fontsize=8)
    fig.suptitle("Target vs competitor pitch-band interventions",
                 fontsize=16, fontweight="bold")
    fig.savefig(FIGURE, dpi=160)
    fig.savefig(SVG)
    SVG.write_text("\n".join(line.rstrip() for line in SVG.read_text().splitlines()) + "\n")
    plt.close(fig)


def spread(value):
    return f"{value['p10']:+.3f} / {value['median']:+.3f} / {value['p90']:+.3f}"


def main():
    summary, verification = read("summary.json"), read("verification.json")
    assert verification["passed"]
    records = rows("targets.jsonl")
    render(summary, records)
    muted = {arm: summary["target_summary"][arm]["palm-mute"] for arm in ARMS}
    contrasts = {arm: summary["contrasts"][arm]["palm-mute"] for arm in ARMS}
    target_correct = {
        arm: muted[arm]["target_all"]["specificity_delta"]["median"] < 0
        for arm in ARMS}
    competitor_correct = {
        arm: muted[arm]["competitor_all"]["specificity_delta"]["median"] > 0
        for arm in ARMS}
    cross_correct = {
        arm: contrasts[arm]["target_minus_competitor_selectivity"]["median"] < 0
        for arm in ARMS}
    if all(target_correct.values()) and all(competitor_correct.values()):
        conclusion = "目标与竞争音全部频带在两个模型中均呈现预期的相反归属方向。"
    elif (not target_correct["budget"] and target_correct["budget_p1"]
          and all(competitor_correct.values()) and all(cross_correct.values())):
        conclusion = "竞争音频带在两个模型中均能正确归属，但目标频带只有 P1 模型呈现正确方向；固定预算模型仍把目标谐波证据更多传给竞争音。"
    else:
        conclusion = "目标与竞争音频带没有在两个模型中形成一致、方向正确的交叉归属。"
    evidence = []
    for arm in ARMS:
        target = muted[arm]["target_all"]["specificity_delta"]["median"]
        competitor = muted[arm]["competitor_all"]["specificity_delta"]["median"]
        contrast = contrasts[arm]["target_minus_competitor_selectivity"]["median"]
        evidence.append(
            f"{ARMS[arm]}目标/竞争音全部频带的特异变化中位数为 "
            f"{target:+.4f}/{competitor:+.4f}，交叉差为 {contrast:+.4f}")
    text = [
        "# 目标音与竞争音频带定向遮蔽结果",
        "",
        f"**结论：{conclusion}**",
        "",
        "；".join(evidence) + "。",
        "",
        "![目标音与竞争音频带干预结果](pitch-completion-v2-band-intervention-results.png)",
        "",
        "上排为六个主频带变体的目标/竞争音配对变化；左下为逐目标交叉选择性，"
        "方向正确的样本应落在右下象限；右下报告实际移除的谱功率，特征变化量详见正文表格。",
        "",
        "## 1. 实验边界",
        "",
        "模型、样本、固定竞争音、±35 cents 频带、1–6 次频率、时间窗、阈值和判据均在推理前锁定。"
        "没有训练、改权重、改标签或改变生产解码。主分析为 109 个可信闷音目标，"
        "描述性分析覆盖 147 个可信内部目标。",
        "",
        "遮蔽发生在原始复数 STFT、插值到 513 个模型频率格之前；被选复数单元归零，"
        "波形和 RMS 保持不变。物理 ±35 cents 内没有原始 bin 时使用最近非 DC bin，"
        "因此低频短 FFT 的有效带宽可能更宽。",
        "",
        "## 2. 基频与谐波响应",
        "",
        "`特异变化 = 目标分数变化 − 固定竞争音分数变化`。"
        "目标频带预期为负，竞争音频带预期为正。",
        "",
        "|模型|频带|目标变化 P10 / 中位 / P90|竞争音变化 P10 / 中位 / P90|特异变化 P10 / 中位 / P90|目标下降更多|绝对变化≥0.05 目标 / 竞争音|排名改善 / 变差|Top1 基线→变体|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        for variant in MAIN:
            value = muted[arm][variant]
            text.append(
                f"|{arm_label}|{VARIANTS[variant]}|{spread(value['target_delta'])}|"
                f"{spread(value['competitor_delta'])}|{spread(value['specificity_delta'])}|"
                f"{value['target_decreased_more']}/109|"
                f"{value['target_abs_change_ge_005']} / "
                f"{value['competitor_abs_change_ge_005']}|"
                f"{value['rank_improved']} / {value['rank_worsened']}|"
                f"{value['baseline_top1']}→{value['variant_top1']}|")
    text += [
        "",
        "## 3. 交叉选择性与攻击时间特异性",
        "",
        "`目标−竞争音交叉差` 为目标全部频带特异变化减竞争音全部频带特异变化；负值方向正确。"
        "`攻击−攻击前` 比较同一频带在攻击窗和同宽度攻击前窗的特异变化。",
        "",
        "|模型|目标全部特异变化|竞争音全部特异变化|目标−竞争音交叉差|方向正确|目标 攻击−攻击前|竞争音 攻击−攻击前|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        value = contrasts[arm]
        text.append(
            f"|{arm_label}|{muted[arm]['target_all']['specificity_delta']['median']:+.4f}|"
            f"{muted[arm]['competitor_all']['specificity_delta']['median']:+.4f}|"
            f"{value['target_minus_competitor_selectivity']['median']:+.4f}|"
            f"{value['correct_direction']}/109|"
            f"{value['target_attack_minus_pre']['median']:+.4f}|"
            f"{value['competitor_attack_minus_pre']['median']:+.4f}|")
    text += [
        "",
        "## 4. 独有频带与共享频带",
        "",
        "|模型|变体|特异变化中位数|移除功率中位数|频率 bin 中位数|空遮蔽|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        for variant in ("target_unique", "competitor_unique", "shared"):
            value = muted[arm][variant]
            diagnostic = summary["diagnostics"][arm]["palm-mute"][variant]
            text.append(
                f"|{arm_label}|{VARIANTS[variant]}|"
                f"{value['specificity_delta']['median']:+.4f}|"
                f"{100 * diagnostic['removed_power_fraction_mean']['median']:.3f}%|"
                f"{diagnostic['frequency_bins']['median']:.1f}|"
                f"{diagnostic['empty_masks']}/109|")
    text += [
        "",
        "## 5. 实际频带证据",
        "",
        "下表用于防止把不同频带宽度或能量误解释为归属差异。功率比例为三组 FFT 各自比例的样本内均值。",
        "",
        "|模型|频带|移除功率中位数|频率 bin 中位数|最近-bin 回退中位数|特征平均绝对变化中位数|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        for variant in MAIN:
            diagnostic = summary["diagnostics"][arm]["palm-mute"][variant]
            text.append(
                f"|{arm_label}|{VARIANTS[variant]}|"
                f"{100 * diagnostic['removed_power_fraction_mean']['median']:.3f}%|"
                f"{diagnostic['frequency_bins']['median']:.1f}|"
                f"{diagnostic['fallback_harmonics']['median']:.1f}|"
                f"{diagnostic['feature_mean_abs_change']['median']:.6f}|")
    budget_target_power = summary["diagnostics"]["budget"]["palm-mute"]["target_all"][
        "removed_power_fraction_mean"]["median"]
    p1_target_power = summary["diagnostics"]["budget_p1"]["palm-mute"]["target_all"][
        "removed_power_fraction_mean"]["median"]
    budget_unique = muted["budget"]["target_unique"]["specificity_delta"]["median"]
    p1_unique = muted["budget_p1"]["target_unique"]["specificity_delta"]["median"]
    text += [
        "",
        f"目标全部频带在两个模型臂实际移除的谱功率中位数分别为 "
        f"{100 * budget_target_power:.3f}% 和 {100 * p1_target_power:.3f}%；"
        f"目标独有频带的特异变化却分别为 {budget_unique:+.4f} 和 {p1_unique:+.4f}。"
        "同一前端证据在 P1 模型中方向正确、在固定预算模型中方向错误，"
        "因此主要差异位于编码器或候选条件注入，而不是目标频带在前端完全不可见。",
        "",
        "## 6. 补全头与冻结解码",
        "",
        "|模型|频带|补全目标变化中位数|补全竞争音变化中位数|目标补回 基线→变体|数量预测改变|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm, arm_label in ARMS.items():
        for variant in ("target_all", "competitor_all", "target_unique",
                        "competitor_unique", "shared"):
            value = muted[arm][variant]
            text.append(
                f"|{arm_label}|{VARIANTS[variant]}|"
                f"{value['completion_target_delta']['median']:+.4f}|"
                f"{value['completion_competitor_delta']['median']:+.4f}|"
                f"{value['baseline_target_decoded']}→{value['variant_target_decoded']}|"
                f"{value['count_changed']}/109|")
    text += [
        "",
        "## 7. 独立复核",
        "",
        f"- 生产推理保存 {summary['inference']['model_variant_features']:,} 条模型变体记录；"
        f"32 组特征身份检查最大误差 "
        f"{max(summary['inference']['identity_max_error'].values()):.8g}。",
        f"- 独立重新读取音频并重放 {verification['model_variant_features_replayed']:,} 条记录；"
        f"最大绝对误差 {max(verification['max_error'].values()):.8g}，"
        f"跨 0.5 阈值次数 {sum(verification['threshold_flips'].values())}。",
        f"- 独立汇总复核 {summary['target_records']:,} 条目标/竞争音记录和"
        f" {summary['diagnostic_records']:,} 条频带诊断记录。",
        "",
        "## 8. 解释限制与下一步",
        "",
        "这是特征层遮蔽，不是物理带阻滤波。短 FFT 的最近-bin 回退、共享谐波、不同实际功率及"
        "相位差后一帧传播都会影响响应。固定竞争音按基线最强非目标预先选择，内部样本也不是独立泛化集。",
        "",
        "当前结果指向两条分开的下一步：固定预算模型应对频率压缩后的编码表示和候选条件注入做消融，"
        "定位目标独有谐波为何流向竞争音；P1 模型已经具备较正确的目标/竞争音频带方向，"
        "但冻结解码仍几乎不补回目标，应检查稠密证据到补全头和数量头的传递。"
        "当前不扩大训练、不切换生产模型。",
        "",
        "证据：",
        "",
        "- [预注册](pitch-completion-v2-band-intervention-preregistration.md)",
        "- [冻结计划](apps/api/data/training/pitch-completion-v2-band-intervention-v1/plan.json)",
        "- [推理汇总](apps/api/data/training/pitch-completion-v2-band-intervention-v1/summary.json)",
        "- [独立重放](apps/api/data/training/pitch-completion-v2-band-intervention-v1/verification.json)",
        "- [目标与竞争音记录](apps/api/data/training/pitch-completion-v2-band-intervention-v1/targets.jsonl)",
        "- [频带诊断](apps/api/data/training/pitch-completion-v2-band-intervention-v1/diagnostics.jsonl)",
        "- [矢量图](pitch-completion-v2-band-intervention-results.svg)",
        "",
    ]
    REPORT.write_text("\n".join(text))
    print(json.dumps({"report": REPORT.name, "figures": [FIGURE.name, SVG.name]}))


if __name__ == "__main__":
    main()
