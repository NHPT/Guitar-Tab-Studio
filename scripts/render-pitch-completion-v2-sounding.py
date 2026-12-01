#!/usr/bin/env python3
"""Render verified sounding correction results and project-local scientific plots."""
import importlib.util
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-sounding-v1-r2"
CACHE = ROOT / ".tmp/sounding-v1-plot"


def read(name):
    return json.loads((RUN / name).read_text())


def plotting():
    """Use only bundled project fonts; do not enumerate user font directories."""
    CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(CACHE)
    spec = importlib.util.find_spec("matplotlib")
    package = Path(spec.origin).parent.resolve()
    assert package.is_relative_to(ROOT)
    source = (package / "font_manager.py").read_text()
    match = re.search(r"^    __version__ = (\d+)$", source, flags=re.MULTILINE)
    assert match is not None
    entries = []
    for filename, style, weight in (("DejaVuSans.ttf", "normal", 400),
                                     ("DejaVuSans-Bold.ttf", "normal", 700),
                                     ("DejaVuSans-Oblique.ttf", "oblique", 400)):
        path = package / "mpl-data/fonts/ttf" / filename
        assert path.is_file()
        entries.append({"__class__": "FontEntry", "fname": str(path), "name": "DejaVu Sans",
                        "style": style, "variant": "normal", "weight": weight,
                        "stretch": "normal", "size": "scalable"})
    manager = {"__class__": "FontManager", "_version": int(match[1]),
               "_FontManager__default_weight": "normal", "default_size": None,
               "defaultFamily": {"ttf": "DejaVu Sans", "afm": "Helvetica"},
               "afmlist": [], "ttflist": entries}
    (CACHE / f"fontlist-v{match[1]}.json").write_text(json.dumps(manager))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "path"})
    return plt


def main():
    correction, result, verification = (read(x) for x in
        ("correction-summary.json", "residual-summary.json", "verification.json"))
    controls = read("local-activity-controls.json")
    assert verification["passed"]
    budget = result["subsets"]["internal"]["budget"]
    p1 = result["subsets"]["internal"]["budget_p1"]
    total = budget["targets"]
    assert total == p1["targets"] == 150
    plt = plotting()
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 9.1), layout="constrained")
    fig.patch.set_facecolor("#fcfcfa")
    fig.suptitle("Sounding pitch corrected: local residual evidence", fontsize=19, weight="bold")
    teal, blue, orange, grey = "#168b80", "#426eae", "#cc7948", "#9099a1"
    ax = axs[0, 0]
    transitions = correction["transitions"]["internal"]
    ax.barh([1, 0], [transitions["retained_targets"]] * 2, color=grey, label="Retained target")
    ax.barh(1, transitions["removed_targets"], left=transitions["retained_targets"],
            color=orange, label="Removed mismatch")
    ax.barh(0, transitions["added_targets"], left=transitions["retained_targets"],
            color=teal, label="New sounding target")
    ax.set(yticks=[0, 1], yticklabels=["Corrected", "Original"], xlim=(0, 405),
           ylim=(-.7, 2.05), xlabel="Known residual target events",
           title="1  Target accounting: 370 becomes 150")
    for y, amount in ((1, 370), (0, 150)):
        ax.text(amount + 6, y, str(amount), va="center", weight="bold")
    ax.text(74.5, 0, "149", ha="center", va="center", color="white")
    ax.text(74.5, 1, "149", ha="center", va="center", color="white")
    ax.text(259.5, 1, "221", ha="center", va="center", color="white")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax = axs[0, 1]
    for shift, data, color, label in ((-.18, budget, blue, "Budget"), (.18, p1, teal, "Budget + P1")):
        counts = [data["ranking"]["dense_local"][k] for k in ("top1", "top3")]
        bars = ax.bar([shift, 1 + shift], [100 * n / total for n in counts], .33,
                      color=color, label=label)
        ax.bar_label(bars, labels=[f"{n}/{total}" for n in counts], padding=4, fontsize=10)
    ax.set(xticks=[0, 1], xticklabels=["Top1", "Top3"], ylim=(0, 38), ylabel="Target events (%)",
           title="2  Corrected local dense ranking")
    ax.text(.98, .97, "MRR  0.285 -> 0.216", transform=ax.transAxes, ha="right", va="top")
    ax.legend(loc="upper left", frameon=False)
    ax = axs[1, 0]
    for shift, data, color, label in ((-.18, budget, blue, "Budget"), (.18, p1, teal, "Budget + P1")):
        dense = data["ranking"]["dense_local"]
        values = [dense["mean_target_score"], dense["mean_max_competitor"]]
        bars = ax.bar([shift, 1 + shift], values, .33, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4, fontsize=10)
    ax.axhline(.5, color=grey, linestyle="--", linewidth=1)
    ax.set(xticks=[0, 1], xticklabels=["Target", "Strongest other absent pitch"],
           ylim=(0, .76), ylabel="Mean local dense probability",
           title="3  Target rises; competition rises more")
    ax.legend(loc="upper left", frameon=False)
    ax.text(.98, .97, "Other pitches may be unlabelled", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax = axs[1, 1]
    for y, data in ((1, budget), (0, p1)):
        left = 0
        for name, color, label in (("count_zero", grey, "Count = 0"), ("rank", orange, "Wrong rank"),
                                   ("threshold", blue, "Below 0.5")):
            value = data["stages"][name]
            ax.barh(y, value, left=left, color=color, label=label if y == 1 else None)
            if value:
                ax.text(left + value / 2, y, str(value), ha="center", va="center", color="white", fontsize=9)
            left += value
    ax.set(yticks=[0, 1], yticklabels=["Budget + P1", "Budget"], xlim=(0, 158), ylim=(-.7, 2.05),
           xlabel="Target events", title="4  Original decoder: 0/150 recovered")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    for ax in axs.flat:
        ax.grid(axis="x" if ax in (axs[0, 0], axs[1, 1]) else "y", alpha=.12)
        ax.set_axisbelow(True)
    svg = ROOT / "pitch-completion-v2-sounding-results.svg"
    png = ROOT / "pitch-completion-v2-sounding-results.png"
    fig.savefig(svg, metadata={"Date": None})
    fig.savefig(png, dpi=150)
    plt.close(fig)
    train_controls = controls["subsets"]["training"]
    internal_controls = controls["subsets"]["internal"]
    ranking_rows = []
    for name, label in (("dense_local", "稠密局部四帧"), ("raw", "补全原分数"),
                        ("dense_nearest", "稠密最近单帧"), ("dense_context", "稠密固定上下文"),
                        ("onset_local", "局部起音")):
        a, b = budget["ranking"][name], p1["ranking"][name]
        ranking_rows.append(f"| {label} | {a['top1']}/{total} | {b['top1']}/{total} | "
                            f"{a['top3']}/{total} | {b['top3']}/{total} | {a['mrr']:.3f} | {b['mrr']:.3f} |")
    complete_rows = []
    for subset, label, values in (("training", "训练完整标签", train_controls),
                                   ("internal", "内部合成完整标签", internal_controls)):
        for arm, name in (("budget", "Budget"), ("budget_p1", "Budget + P1")):
            v = values[arm]["all"]
            complete_rows.append(f"| {label} | {name} | {v['groups']} | {v['tp']} | {v['fp']} | "
                                 f"{v['precision']:.1%} | {v['recall']:.1%} | {v['f1']:.3f} |")
    a, b = budget["ranking"]["dense_local"], p1["ranking"]["dense_local"]
    paragraphs = [
        "# 泛音真值修正与局部残差区分度验证",
        "",
        "已完成研究输入合同修正和独立核验。五品、七品自然泛音的 270 个事件已采用节点对应的发声音高，物理品位保持不变。"
        "内部残差从 370 个旧目标变为 150 个已知目标；局部稠密排序仍不足以支持直接接入补全头，P1 的 Top1 与 MRR 都下降，两臂原解码仍补回 0/150。",
        "",
        "本轮使用固定第 40 轮、各 5,120 次更新的两组权重输出，阈值保持 0.5。内部数据此前已经观察过；以下是开发诊断，不能作为新的独立泛化成绩。"
        "新合同可供后续研究读取，旧冻结训练入口及生产模型继续保持原样。",
        "",
        "![泛音目标修正、局部排序、竞争分数与数量门](pitch-completion-v2-sounding-results.png)",
        "",
        "图中排名与拒绝原因均使用重新生成的 150 个目标。370→150 是标签账目变化，不是模型训练带来的改进。",
        "",
        "## 1. 泛音发声音高与物理位置",
        "",
        "| 原物理节点 | 事件数 | 发声音高 | 本轮处理 |",
        "|---|---:|---|---|",
        "| 五品 | 135 | 开放弦 + 24 | 全部修正，保留 fret=5 |",
        "| 七品 | 135 | 开放弦 + 19 | 全部修正，保留 fret=7 |",
        "| 十二品 | 162 | 开放弦 + 12 | 145 个保留音高，17 个未确认 |",
        "",
        f"54 条录音的 432 个自然泛音事件全部读取登记的参考起音后 80–280 ms 片段并复核音频 SHA-256。"
        f"415 个满足固定声学确认条件；270 个需要改音高的事件，其理论频段均强于旧标签频段，中位幅度优势为 {correction['changed_median_db']:.1f} dB。"
        "408/432 个事件的 70–2,000 Hz 最强谱峰等于理论音高。节点映射由物理规律确定，没有按模型分数选音高。",
        "",
        "17 个未确认事件全部是十二品节点，固定窗口的最强峰与节点理论音高不符。部分可能是高阶泛音更强，"
        "这不能据此宣布节点标签错误，也没有自动改成最强峰音高。本轮保留物理位置与理论音高，屏蔽相关监督，等待专门核验。",
        "",
        "另外 4 条 Guitar-TECHS 轨道的 190 个 harmonic / pinch-harmonic 事件缺少可确定泛音阶数的信息。"
        "其发声音高标为未确认，相关补全、音高及起音监督屏蔽。对这 190 个事件只核验了表示与屏蔽逻辑，没有开展声学重标注。"
        "其他来源非泛音保留旧标称音高，P1 原有音高及辅助监督政策不变。",
        "",
        "新事件同时保存 position_pitch、sounding_pitch、pitch_semantics；模型 pitch 读取已确认 sounding_pitch，fret 仍表示物理位置。"
        "未确认事件不提供音高正例或补全负例。新合同必须使用专用读取器，不能通过会丢失这些字段的旧 TrackAnnotation 往返序列化。",
        "",
        "## 2. 重新生成残差与采样账目",
        "",
        "729 个原候选缓存均核验 SHA-256；完整重建 92,512 个组的最近参考匹配和残差集合。"
        "轨道、角色、example_id、候选索引、候选音高、起音和时长保持一致。",
        "",
        "| 分区 | 旧有监督目标 | 保留 | 移除 | 新增 | 新有监督目标 |",
        "|---|---:|---:|---:|---:|---:|",
        "| 全部训练输入 | 10,273 | 10,170 | 103 | 0 | 10,170 |",
        "| 内部开发 | 370 | 149 | 221 | 1 | 150 |",
        "",
        "训练移除的 103 个目标因发声音高未确认而退出监督，不是已证明不存在的漏音。"
        "内部移除的 221 个旧目标由已确认发声音高替换，其中 220 个无需再补；另 1 组的正确目标 MIDI 78 未被候选覆盖，"
        "由旧目标 MIDI 66 改成 MIDI 78。全量重算没有发现原空目标组新增正例，因此最终为 149 个保留目标加 1 个新目标。",
        "",
        "训练 362 组、内部 256 组的标签或监督状态变化；训练 179 组、内部 17 组退出补全监督。"
        "原采样文件逐字节保留，并单列按新资格过滤的编号：full_train 剔除 179、pilot 剔除 49、diagnostic 与 train_dense_audit 各剔除 4、internal 剔除 17。"
        "没有重新抽样，也没有给 P1 增加补全或数量标签。",
        "",
        "固定训练审计从 1,024 组、642 个目标变为 1,017 组、635 个目标；固定内部从 10,580 组变为 10,563 个有效组。"
        "历史试训成绩继续保留，不能用本轮标签修正后的指标改写旧门禁记录。",
        "",
        "## 3. 正确目标上的局部排序",
        "",
        "主窗口保持候选起音后 0–160 ms，对应原模型的 14–17 帧，中心分别约为 10、57、103、149 ms。"
        "候选已覆盖音高不参加残差排名；多个正确目标互不作为竞争者。",
        "",
        "| 分数 | Budget Top1 | P1 Top1 | Budget Top3 | P1 Top3 | Budget MRR | P1 MRR |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *ranking_rows,
        "",
        f"主局部 Top1 为 {a['top1']/total:.1%}→{b['top1']/total:.1%}，Top3 为 {a['top3']/total:.1%}→{b['top3']/total:.1%}。"
        "最近帧、固定上下文和局部起音对照也没有改善 Top1。补全头两臂都仅为 6/150；解除数量门不能使这些目标自动排到前面。",
        "",
        "| 局部竞争指标 | Budget | Budget + P1 |",
        "|---|---:|---:|",
        f"| 目标分数均值 | {a['mean_target_score']:.3f} | {b['mean_target_score']:.3f} |",
        f"| 最强其他候选外音高分数均值 | {a['mean_max_competitor']:.3f} | {b['mean_max_competitor']:.3f} |",
        f"| 每目标其他分数 ≥0.5 的假设数 | {a['mean_competitors_above_half']:.3f} | {b['mean_competitors_above_half']:.3f} |",
        f"| 相对所有竞争音高的平均成对胜率 | {a['mean_pairwise_win_rate']:.1%} | {b['mean_pairwise_win_rate']:.1%} |",
        "",
        "成对胜率有所提高，说明 P1 对区分大量低分音高仍有帮助；但最高分竞争者抬升更大，"
        "因此前几名排序和 MRR 变差。不能只凭平均成对胜率判断残差已经可用，也不能把全部变化概括为每一种区分指标都恶化。",
        "",
        "内部 146 个目标来自 positive-only 的 AG-PT，4 个来自完整标签合成数据。"
        "AG-PT 的局部 Top1 为 23/146→10/146，合成为 4/4→3/4；合成正例过少。"
        "训练 GuitarSet 的局部 Top1 为 265/607→251/607，同样没有显示 P1 对候选外首位排序的提升。",
        "",
        "positive-only 来源的其他音高可能未标注，也可能是持续音或附近起音；上述竞争假设不能全部称为真实假音。"
        "缓存只保存局部聚合输出，本轮没有重算全帧稠密 F1，也不能用旧的全帧 F1 证明修正后的局部迁移。",
        "",
        "## 4. 完整标签的活动音高对照",
        "",
        "补充对照使用相同四帧和 0.5 阈值，将候选外音高在窗口内任何一帧活动视为正例；只有四帧都具有完整标签的音高才作为可计分负类。"
        "这样，窗口内合法持续音不会被当成多补起音。1,257 个完整标签组的手工构造活动集合均与旧 dense_targets 张量一致。"
        "这是主计分后的补充对照，没有改变窗口或阈值。",
        "",
        "| 完整标签来源 | 模型 | 组数 | 活动 TP | 活动 FP | 精度 | 召回 | 活动 F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *complete_rows,
        "",
        "训练完整标签包含 963 个 GuitarSet 组和 9 个合成组，共 1,431 个候选外活动正例。P1 活动 TP 从 582 到 595，"
        "FP 从 74 到 126，精度从 88.7% 到 82.5%。说明部分看似多补的稠密活动实际是合法持续音，但确有额外误报增加。",
        "",
        "内部完整标签仅有 285 个合成组、10 个候选外活动正例；P1 活动 TP 仍为 2，FP 从 39 到 100。"
        "这一小规模对照不支持直接接入，也不能代表完整真实录音域的泛化能力。活动 F1 与新起音补全 F1 是两个不同任务，不能混用。",
        "",
        "## 5. 数量门与原解码",
        "",
        "| 模型 | 数量判零 | 排名超出数量上限 | 低于原阈值 | 补回 |",
        "|---|---:|---:|---:|---:|",
        "| Budget | 133 | 17 | 0 | 0 |",
        "| Budget + P1 | 73 | 74 | 3 | 0 |",
        "",
        "P1 降低了零数量阻塞，却把更多目标放行到错误排序阶段；150 个目标中仍没有补回。"
        "原解码的相对已知标签多补为 266 和 1,038，FN 均为 150。",
        "",
        "只按稠密局部分数 ≥0.5 选择候选外音高，会得到 15/150 与 50/150 个已知目标，"
        "以及相对已知残差标签的 2,211 与 26,797 个额外假设。额外假设含未知活动及合法持续音，不能冒充真实音高 FP；"
        "完整标签活动对照已经单独统计。这个诊断不能作为部署解码方案。",
        "",
        "## 6. 核验与执行证据",
        "",
        f"独立脚本重读 54 条录音的 432 个自然泛音片段，检查全部 622 个泛音事件的映射或屏蔽，"
        f"重新匹配全部 {verification['all_groups_independently_regenerated']:,} 个组，"
        f"复核双臂 {verification['residual_group_rows_independently_verified']:,} 行有效组与 "
        f"{verification['residual_target_rows_independently_verified']:,} 行目标。"
        "所有排名、成对胜率、解码、数量混淆、来源分层和目标账目均重算一致。432 个事件的稠密音高与物理品位张量独立一致，"
        "3 个 V2Dataset 项验证了补全目标、候选掩码和数量编码；这里使用内存特征占位，只验证标签编码，没有进行新模型推理。",
        "",
        f"六项有意义的回归检查及代码 lint 通过。修正用时 {correction['elapsed_seconds']:.1f} 秒，"
        f"残差计分用时 {result['elapsed_seconds']:.1f} 秒，计分峰值 RSS {result['peak_rss_gib']:.2f} GiB，"
        f"完整独立核验用时 {verification['elapsed_seconds']:.1f} 秒。",
        "",
        "首轮合同漏保留 example_id，被独立核验检出；r2 只修复字段保留，未改变标签判定、窗口、阈值或模型。"
        "失败计划、哈希、摘要、错误日志和当时脚本作为审计记录保留，失效中间数据在新合同核验成功后清理。"
        "没有新训练、模型选择、阈值选择、生产晋级、提交或发布；没有读取 P2 或受保护资产。",
        "",
        "## 7. 后续判断",
        "",
        "目前应继续解决候选外的少数强竞争音高与起音归属，而不是直接增加训练预算。"
        "优先以已获许可的完整标签资料区分同窗持续音、其他起音、谐波竞争和实际漏音，明确稠密活动如何转成新增起音证据。"
        "在这一步提升首位排序并通过完整标签误报对照前，直接拼接稠密分数、放开数量门或延长试训都缺少证据支持。",
        "",
        "后续若开展试训，应显式读取本轮新合同及其资格采样，不能直接重跑绑定旧合同的原入口。"
        "17 个未确认自然泛音和 190 个其他泛音保持屏蔽，不能因希望扩大监督量而恢复旧按弦公式。",
        "",
        "证据文件：",
        "",
        "- [新合同与读取边界](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/contract.json)",
        "- [逐事件核验](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/event-ledger.jsonl)",
        "- [候选组变化](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/group-changes.jsonl)",
        "- [修正及目标账目](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/correction-summary.json)",
        "- [完整残差计分](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/residual-summary.json)",
        "- [完整标签活动对照](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/local-activity-controls.json)",
        "- [独立核验结果](apps/api/data/training/pitch-completion-v2-sounding-v1-r2/verification.json)",
        "- [原验证登记](pitch-completion-v2-sounding-preregistration.md)及 [r2 修订登记](pitch-completion-v2-sounding-r2-amendment.md)",
        "- [可缩放结果图](pitch-completion-v2-sounding-results.svg)",
        "",
    ]
    report = ROOT / "pitch-completion-v2-sounding-result.md"
    report.write_text("\n".join(paragraphs), encoding="utf-8")
    print(json.dumps({"report": report.name, "chart": svg.name, "preview": png.name}, ensure_ascii=False))


if __name__ == "__main__":
    main()
