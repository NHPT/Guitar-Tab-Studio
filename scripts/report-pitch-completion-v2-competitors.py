#!/usr/bin/env python3
"""Render verified attribution findings; supplementary summaries use saved evidence."""
from collections import defaultdict
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-competitor-v1"
SOURCE = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"


def read(name):
    return json.loads((RUN / name).read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def supplementary():
    """Descriptive post-primary summaries; no new audio reads or thresholds."""
    rows = lines(RUN / "targets.jsonl")
    acoustic = {a["index"]: a["windows"] for a in lines(RUN / "acoustic.jsonl")}
    tracks = {t["track_id"]: t for t in lines(SOURCE / "tracks.jsonl")}
    result = {}
    for arm in ("budget", "budget_p1"):
        selected = [r for r in rows if r["arm"] == arm and r["subset"] == "internal"]
        out = {"targets": len(selected), "target_visible": 0, "blocked_reference_harmonic": 0,
               "blocked_candidate_only_harmonic": 0, "blocked_without_harmonic": 0,
               "blocked_visible_harmonic": 0, "techniques": {}, "cases": []}
        techniques = defaultdict(lambda: dict(targets=0, blocked=0, visible_competitor=0,
                                              target_visible=0, blocked_target_visible=0))
        for r in selected:
            win = acoustic[r["index"]]
            target_band = win["post"]["bands"][r["pitch"] - 40]
            visible = win["post"]["rms"] >= 1e-5 and target_band["relative_db"] >= -30
            out["target_visible"] += visible
            rel = r["competitors"][0]["harmonic_relations"]
            harmonic = bool(rel)
            if r["blocked"]:
                if any(v["source"] == "reference_activity" for v in rel):
                    out["blocked_reference_harmonic"] += 1
                elif harmonic:
                    out["blocked_candidate_only_harmonic"] += 1
                else:
                    out["blocked_without_harmonic"] += 1
                out["blocked_visible_harmonic"] += harmonic and r["strongest_acoustic"]["visible_band_energy"]
            event_ids = r["target_state"]["assigned_event_ids"]
            technique = "+".join(sorted({tracks[r["track_id"]]["events"][i].get("technique", "unknown")
                                         for i in event_ids}))
            techniques[technique]["targets"] += 1
            techniques[technique]["blocked"] += r["blocked"]
            techniques[technique]["visible_competitor"] += r["strongest_acoustic"]["visible_band_energy"]
            techniques[technique]["target_visible"] += visible
            techniques[technique]["blocked_target_visible"] += visible and r["blocked"]
        out["techniques"] = dict(techniques)
        # Exemplars fixed by smallest index, not by choosing visually persuasive scores.
        groups = defaultdict(list)
        for r in selected:
            groups[(r["blocked"], r["strongest_acoustic"]["visible_band_energy"])].append(r)
        for key in sorted(groups):
            r = min(groups[key], key=lambda r: (r["index"], r["pitch"]))
            q = r["competitors"][0]["pitch"]
            bands = acoustic[r["index"]]["post"]["bands"]
            ratio = 20 * math.log10(max(bands[q - 40]["amplitude"], 1e-12) /
                                   max(bands[r["pitch"] - 40]["amplitude"], 1e-12))
            out["cases"].append(dict(index=r["index"], target=r["pitch"], competitor=q,
                                    target_score=r["score"], competitor_score=r["competitors"][0]["dense_score"],
                                    blocked=key[0], visible_competitor=key[1], competitor_to_target_db=ratio))
        result[arm] = out
    return result


def main():
    summary, verification = read("summary.json"), read("verification.json")
    assert verification["passed"]
    supplements = supplementary()
    (RUN / "descriptive-supplement.json").write_text(json.dumps({
        "post_primary_descriptive_only": True, "new_audio_or_inference": False, "arms": supplements
    }, indent=2, ensure_ascii=False) + "\n")
    spec = importlib.util.spec_from_file_location("sound_plot", ROOT / "scripts/render-pitch-completion-v2-sounding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CACHE = ROOT / ".tmp/competitor-v1-plot"
    plt = module.plotting()
    blue, teal, grey, orange, red = "#426eae", "#168b80", "#9099a1", "#cc7948", "#a55454"
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), layout="constrained")
    fig.patch.set_facecolor("#fcfcfa")
    fig.suptitle("Strong competitors: activity is not a new attack", fontsize=19, weight="bold")
    names = ("budget", "budget_p1")
    ax = axes[0, 0]
    categories = [("assigned_current_attack", "Current group attack", teal),
                  ("known_local_sustain", "Sustained reference", blue),
                  ("known_local_other_attack", "Other nearby attack", grey),
                  ("known_context_only", "Context only (activity FP)", orange),
                  ("complete_inactive", "Inactive (activity FP)", red)]
    for y, arm in ((1, "budget"), (0, "budget_p1")):
        left = 0
        for cat, label, color in categories:
            amount = summary["activity_stats"]["training"][arm]["all"]["predicted_categories"].get(cat, 0)
            ax.barh(y, amount, left=left, color=color, label=label if y == 1 else None)
            if amount >= 25:
                ax.text(left + amount / 2, y, str(amount), ha="center", va="center", color="white", fontsize=9)
            left += amount
    ax.set(title="1  Training complete labels: dense >= 0.5", yticks=[0, 1],
           yticklabels=["Budget + P1", "Budget"], xlim=(0, 760), ylim=(-.7, 2.35),
           xlabel="Candidate-outside pitch cells, counted once")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    ax = axes[0, 1]
    for x, arm, color in ((-.18, names[0], blue), (.18, names[1], teal)):
        data = summary["target_stats"]["training"][arm]["GuitarSet"]
        values = [data["top1"], data["oracle_top1"]]
        bars = ax.bar([x, 1 + x], values, .33, color=color, label="Budget" if arm == "budget" else "Budget + P1")
        ax.bar_label(bars, padding=4)
    ax.set(title="2  GuitarSet: remove known other events (oracle)", xticks=[0, 1],
           xticklabels=["Other-target-excluded Top1", "Label-informed upper bound"],
           ylim=(0, 505), ylabel="Target events / 607")
    ax.legend(frameon=False, loc="upper left")
    ax.text(.98, .97, "Uses labels; cannot deploy", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax = axes[1, 0]
    for y, arm in ((1, "budget"), (0, "budget_p1")):
        v = summary["target_stats"]["internal"][arm]["all"]
        spec_v = summary["spectral_stats"][arm]["all"]
        visible, unsupported = spec_v["blocked_visible"], v["blocked"] - spec_v["blocked_visible"]
        left = 0
        for count, color, label in ((v["top1"], teal, "Target Top1"),
                                    (visible, orange, "Blocked; visible competitor band"),
                                    (unsupported, grey, "Blocked; below fixed band criterion")):
            ax.barh(y, count, left=left, color=color, label=label if y == 1 else None)
            ax.text(left + count / 2, y, str(count), ha="center", va="center", color="white")
            left += count
    ax.set(title="3  Internal: no known sustain/context explanation", yticks=[0, 1],
           yticklabels=["Budget + P1", "Budget"], xlim=(0, 157), ylim=(-.7, 2.35),
           xlabel="Target events / 150")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[1, 1]
    for x, arm, color in ((-.18, names[0], blue), (.18, names[1], teal)):
        train = summary["activity_stats"]["training"][arm]["all"]["fp"]
        internal = summary["activity_stats"]["internal"][arm]["all"]["fp"]
        bars = ax.bar([x, 1 + x], [train, internal], .33, color=color,
                      label="Budget" if arm == "budget" else "Budget + P1")
        ax.bar_label(bars, padding=4)
    ax.set(title="4  Complete labels: genuine activity FP increases", xticks=[0, 1],
           xticklabels=["Training (972 groups)", "Internal synthetic (285)"],
           ylim=(0, 155), ylabel="False-positive pitch cells")
    ax.text(.98, .97, "Onset frame coverage gap: internal 2/150", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    ax.legend(frameon=False, loc="upper left")
    for ax in axes.flat:
        ax.grid(alpha=.12, axis="x" if ax in (axes[0, 0], axes[1, 0]) else "y")
        ax.set_axisbelow(True)
    fig.savefig(ROOT / "pitch-completion-v2-competitor-results.svg", metadata={"Date": None})
    fig.savefig(ROOT / "pitch-completion-v2-competitor-results.png", dpi=150)
    plt.close(fig)

    def table(keys, data):
        return "\n".join("| " + " | ".join(str(v[k]) for k in keys) + " |" for v in data)

    ga, gb = (summary["target_stats"]["training"][arm]["GuitarSet"] for arm in names)
    sa, sb = (supplements[arm] for arm in names)
    tech_rows = []
    for tech, value in sa["techniques"].items():
        tech_rows.append(dict(technique=tech, targets=value["targets"], budget=value["blocked"],
                              p1=sb["techniques"][tech]["blocked"], target_visible=value["target_visible"]))
    body = f"""# 强竞争音高与起音归属诊断

已完成固定双臂缓存的竞争者归属与声学复核。结论是：训练资料中的持续音和邻近起音确实影响补全排序，但它们不能解释内部开发集的主要阻塞；P1 增加了完整标签上的真实活动误报。单纯压制谐波、扩大起音取帧或增加训练预算，都没有足够证据直接解决问题。

本轮新增逐目标竞争表、逐音高活动/起音归属表及声学记录。它们供研究检查，不改写冻结监督或生产模型。固定第 40 轮两臂、0.5 阈值、既有样本及窗口；没有模型推理或训练。这是已观察开发数据上的诊断，不是新泛化成绩。

![强竞争音高归属、真值诊断上界、声学证据与完整标签误报](pitch-completion-v2-competitor-results.png)

## 1. 训练资料中，活动正例多数不属于当前组新增起音

完整标签对照仍为 972 组、1,431 个候选外活动正例。按音高单元去重后的 ≥0.5 输出如下：

| 归属 | Budget | Budget + P1 |
|---|---:|---:|
| 当前组参考新增起音 | 236 | 251 |
| 已知持续音 | 246 | 235 |
| 局部其他起音 | 100 | 109 |
| 仅在上下文活动，局部不活动 | 28 | 42 |
| 局部及上下文均无已知活动 | 46 | 84 |
| 合计 | 656 | 721 |

活动 TP 为 582→595，真实活动 FP 为 74→126；活动 F1 保持上一轮的 0.558→0.553。当前组新增起音只占输出的 {236/656:.1%}→{251/721:.1%}。346→344 个合法局部活动来自持续音或其他起音，不能直接补在当前组上。

因此，稠密活动分数不能直接等同新增起音概率。仍需区分音符是否发声、何时起音、属于哪个候选组；数量头也应计当前组未覆盖起音，而非活动总数。

## 2. 持续音和邻近起音确实阻塞训练排序

GuitarSet 的 607 个目标中，首名非目标竞争者强于正确目标的情况为 297→318 次：

| 首名竞争者的参考归属 | Budget | Budget + P1 |
|---|---:|---:|
| 局部持续音 | 84 | 75 |
| 局部其他起音 | 31 | 36 |
| 仅上下文活动 | 64 | 57 |
| 完整标签下无局部及上下文活动 | 118 | 150 |

以真值移除全部已知持续/其他上下文竞争者，非目标竞争排名的 Top1 为 {ga['top1']}/607→{ga['oracle_top1']}/607（Budget），{gb['top1']}/607→{gb['oracle_top1']}/607（P1）。这只是使用参考标签的诊断上界，不能作为可部署提升或泛化成绩。P1 在该上界下仍更差，表示归属问题并不是唯一原因。

**排名口径校正：**上一轮报告中的标准 Top1（GuitarSet 265→251）仍在全部候选外音高中排名，包含同组其他正确目标。本轮为了研究错误竞争，剔除本组全部正确目标，得到 310→289。数字差异来自口径变化，没有模型提升。上一轮“多个正确目标互不作为竞争者”仅适用于最强其他分数和成对胜率，不能用于解释其标准排名；旧结果和证据文件保留。本轮内部目标均每组一个，两种排名都为 27→13。

## 3. 内部阻塞主要仍是未获参考证实的音高

150 个目标中，Budget 首名阻塞 123 次，P1 阻塞 137 次；其中 123→136 次来自 positive-only 的 AG-PT，另有 P1 的 1 次完整标签合成错误。146 个 AG-PT 目标的首名其他音高，均没有局部或既有上下文参考活动。它们保留“未知”，不能宣布为真实假音或遗漏标注。

移除已知持续/上下文竞争者后，内部 Top1 仍为 27/150→13/150，没有变化。因此，训练资料上的持续音归属改进不能自动解释或修复这里的泛化失败。

| 内部首名阻塞的谐波关系 | Budget | Budget + P1 |
|---|---:|---:|
| 相对局部参考音或候选音的上行第 2–6 次谐波 | 24 | 27 |
| 相对局部参考音或候选音的反向谐波关系 | 26 | 20 |
| 未发现上述关系 | 73 | 90 |

这里核验的是频率关系，不是音符真假。直接相对已知参考活动的谐波关系仅 {sa['blocked_reference_harmonic']}→{sb['blocked_reference_harmonic']} 次；仅依赖候选活动音的关系另有 {sa['blocked_candidate_only_harmonic']}→{sb['blocked_candidate_only_harmonic']} 次。候选也可能错误，不能把这些关系全部当成谐波导致的假音。P1 的无上述关系阻塞为 90/137，单一谐波抑制无法覆盖多数问题。

## 4. 固定声学复核没有把未知音变成真值

读取全部 150 个内部正目标组的前/后各 140 ms 片段，核验 43 条录音 SHA-256。使用固定 ±35 cents 频段及相对最强峰 −30 dB 条件：

| 声学检查 | Budget | Budget + P1 |
|---|---:|---:|
| 首名竞争者满足可见频段能量条件 | 53/150 | 55/150 |
| 阻塞且竞争者满足条件 | 45/123 | 51/137 |
| 阻塞且竞争者未满足条件 | 78/123 | 86/137 |
| 正确目标满足同一条件 | {sa['target_visible']}/150 | {sb['target_visible']}/150 |
| 截断窗口 | 0 | 0 |

可见频段能量可能来自独立音、持续声、泛音或谱泄漏；未达到固定条件也不证明音符不存在。短窗对低音和动态音高的分辨率有限，前后能量增加也不能代替起音标注。本轮没有恢复未确认监督、改成最强谱峰或虚构人工审核。

内部参考目标的技法分布如下；非泛音仍采用原标称音高，并未在本轮完成动态发声音高重标注：

| 参考技法 | 目标数 | Budget 阻塞 | P1 阻塞 | 目标频段满足条件 |
|---|---:|---:|---:|---:|
{table(('technique', 'targets', 'budget', 'p1', 'target_visible'), tech_rows)}

109/150 个内部目标是 palm-mute（闷音），首名正确只有 8/109→2/109；101→107 次阻塞占全部内部阻塞的 82.1%→78.1%。这是值得优先验证的来源/技法集中现象，不能仅凭相关性宣布闷音是已证明的声学根因。109 个闷音目标中 {sa['techniques']['palm-mute']['target_visible']} 个在固定后窗满足目标频段条件；目标的短促衰减、起音噪声、参考时间偏移与模型表示都需要分开核验。上一轮最近单帧对照的内部 Top1 仍为 21→13，也没有证明简单缩短聚合能解决问题。

具体原始记录见 acoustic.jsonl；descriptive-supplement.json 中的技法和参考关系统计是在主分析后对已保存记录的描述性汇总，没有新增音频窗口或参数选择。这些分层用于确定下一项假设，不能作为重新选择有利测试样本的依据。

## 5. 起音取帧有缺口，但不是内部主要原因

原起音缓存取第 13、14 帧，中心 −36.281、+10.159 ms；按原半帧容差覆盖约 −59.501 至 +33.379 ms。参考分组允许 45 ms 组内跨度，再按组首起音匹配最近候选组（50 ms 容差），所以并不保证每个已分配事件都落在这两个起音帧上。

训练 635 个已分配目标事件中，72 个未被这两帧覆盖；内部 150 个中仅 2 个未覆盖。训练另有两个目标的同音高其他事件进入缓存起音帧，使“该音高有起音标签”比“当前组目标被覆盖”多 2 个。逐事件编号与归属可定位这种混淆。

以后取起音证据应依据当前组参考事件的容差范围，显式区分当前组和其他事件；扩大窗口后也必须检查邻近起音的污染。目前尚未重算更宽起音窗口的模型输出，不能声称此改动已经改善排序。

## 6. 下一项实验

先做固定权重下的**局部音高与起音证据归属实验**，优先核验错误集中的闷音时间结构。用完整标签构造“当前组漏起音 / 持续音 / 其他组起音 / 已知不活动 / 未知”分离目标，保持同音连续拨弦独立；读取原输出帧，检查闷音起音附近的目标频段、衰减与竞争频段，并保留普通拨弦对照，不能立即把稠密分数接入补全头。

实验应固定模型、样本和评分规则，仅改变证据归属这一项；同时报告当前组起音排序、完整标签活动误报、重复拨弦漏检和来源分层。内部真实录音的 positive-only 标签继续保留未知掩码，合成仅作控制。只有首位排序确有提高且完整标签误报不增加，才有理由开展小规模研究训练。当前证据不支持扩大完整训练或生产晋级。

## 7. 实际核验

独立脚本重建 23,160 行双臂组、1,570 行目标及其前三名竞争者，复核 1,520 个完整标签预测音高单元、785 个目标事件的起音归属、1,257 个完整标签组的原始监督张量，并独立重读全部 150 个声学组。排名、分类、诊断上界、误报、声学频段及账目均一致；578 个候选缓存及原合同、缓存输出、两臂权重哈希未变化。脚本 lint 通过。

生产分析用时 {summary['elapsed_seconds']:.1f} 秒，完整独立核验用时 {verification['elapsed_seconds']:.1f} 秒。首版核验器的最后一个缓存数量断言把惰性加载的正目标/完整标签轨道数与生产分析核验的全部轨道数比较，造成失败；r2 只补齐全轨道哈希检查，未改任何分类、指标或分析输出。原脚本、失败日志和修订登记保留。

证据：

- [冻结登记](pitch-completion-v2-competitor-preregistration.md)
- [固定计划](apps/api/data/training/pitch-completion-v2-competitor-v1/plan.json)
- [全部汇总](apps/api/data/training/pitch-completion-v2-competitor-v1/summary.json)
- [逐目标与竞争者](apps/api/data/training/pitch-completion-v2-competitor-v1/targets.jsonl)
- [完整标签活动和起音归属](apps/api/data/training/pitch-completion-v2-competitor-v1/complete-predictions.jsonl)
- [逐目标起音覆盖](apps/api/data/training/pitch-completion-v2-competitor-v1/target-onsets.jsonl)
- [全部声学频段](apps/api/data/training/pitch-completion-v2-competitor-v1/acoustic.jsonl)
- [描述性补充](apps/api/data/training/pitch-completion-v2-competitor-v1/descriptive-supplement.json)
- [独立核验](apps/api/data/training/pitch-completion-v2-competitor-v1/verification.json)
- [核验器修订登记](apps/api/data/training/pitch-completion-v2-competitor-v1/verification-r2-amendment.json)
- [可缩放图表](pitch-completion-v2-competitor-results.svg)
"""
    (ROOT / "pitch-completion-v2-competitor-result.md").write_text(body)
    print(json.dumps({"report": "pitch-completion-v2-competitor-result.md", "supplement": supplements},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
