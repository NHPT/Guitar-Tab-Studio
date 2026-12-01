#!/usr/bin/env python3
"""Create a Chinese evidence report from independently verified fixed records."""
import importlib.util
import json
import math
import os
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-muted-v1"
CACHE = ROOT / ".tmp/muted-v1-plot"
REPORT = ROOT / "pitch-completion-v2-muted-result.md"


def read(name):
    return json.loads((RUN / name).read_text())


def rows(name):
    return [json.loads(line) for line in (RUN / name).read_text().splitlines() if line.strip()]


def stats(a):
    return {"n": len(a), "median": float(np.median(a)), "q25": float(np.quantile(a, .25)),
            "q75": float(np.quantile(a, .75))}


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
        path = package / "mpl-data/fonts/ttf" / filename
        entries.append({"__class__": "FontEntry", "fname": str(path), "name": "DejaVu Sans",
                        "style": "normal", "variant": "normal", "weight": weight,
                        "stretch": "normal", "size": "scalable"})
    manager = {"__class__": "FontManager", "_version": int(version),
               "_FontManager__default_weight": "normal", "default_size": None,
               "defaultFamily": {"ttf": "DejaVu Sans", "afm": "Helvetica"},
               "afmlist": [], "ttflist": entries}
    (CACHE / f"fontlist-v{version}.json").write_text(json.dumps(manager))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "path"})
    return plt


def supplement(acoustic, pairs):
    out = {"post_primary_descriptive_only": True, "new_audio_or_inference": False, "techniques": {}}
    for tech in ("palm-mute", "pick", "harmonic", "unknown"):
        rr = [r for r in acoustic if r["technique"] == tech]
        duration = [r["reference_duration_seconds"] for r in rr]
        drops = {}
        for window in ("pre", "local", "middle", "late"):
            drops[window] = stats([20 * math.log10(max(r["spectra"]["reference"][window]["bands"][r["pitch"] - 40][
                "amplitude"], 1e-12) / max(r["spectra"]["reference"]["early"]["bands"][r["pitch"] - 40][
                    "amplitude"], 1e-12)) for r in rr])
        early_local = {}
        for r in rr:
            visible = [not r["spectra"]["reference"][w]["truncated"] and r["spectra"]["reference"][w]["rms"] >= 1e-5 and
                       r["spectra"]["reference"][w]["bands"][r["pitch"] - 40]["relative_db"] >= -30 for w in ("early", "local")]
            key = f"{int(visible[0])}->{int(visible[1])}"
            early_local[key] = early_local.get(key, 0) + 1
        decay_ids = {r["index"] for r in rr if not r["temporal"]["decay"]["20"]["censored"]}
        arms = {}
        for arm in ("budget", "budget_p1"):
            pp = [p for p in pairs if p["technique"] == tech and p["arm"] == arm]
            arms[arm] = {
                "blocked_early_visible_target_stronger_6db": sum(p["blocked"] and p["windows"]["reference"]["early"][
                    "target_visible"] and p["windows"]["reference"]["early"]["competitor_over_target_db"] <= -6 for p in pp),
                "decay20_observed_top1": sum(p["index"] in decay_ids and p["cached_local_rank"] == 1 for p in pp),
                "decay20_censored_top1": sum(p["index"] not in decay_ids and p["cached_local_rank"] == 1 for p in pp)}
        out["techniques"][tech] = {
            "targets": len(rr), "reference_duration_seconds": stats(duration),
            "target_band_over_early_db": drops, "early_local_visibility_transitions": early_local,
            "decay20_within_100ms": sum(r["temporal"]["decay"]["20"]["time_seconds"] is not None and
                                      r["temporal"]["decay"]["20"]["time_seconds"] <= .1 for r in rr),
            "decay20_observed": len(decay_ids), "arms": arms}
    return out


def chart(summary, acoustic, extra):
    plt = plotting()
    fig, axs = plt.subplots(3, 2, figsize=(14, 12.8), layout="constrained")
    fig.patch.set_facecolor("#fcfcfa")
    fig.suptitle("Palm-mute audit: timing, decay and pitch evidence", fontsize=20, weight="bold")
    colors = {"palm-mute": "#168b80", "pick": "#426eae"}
    names = {"palm-mute": "Palm mute (n=109)", "pick": "Pick (n=35)"}
    ax = axs[0, 0]
    for tech in colors:
        rr = [r for r in acoustic if r["technique"] == tech]
        env = np.array([20 * np.log10(np.maximum(r["temporal"]["rms"], 1e-12) /
                                      max(r["temporal"]["peak_rms"], 1e-12)) for r in rr])
        times = np.array(rr[0]["temporal"]["centers_seconds"]) * 1000
        med, low, high = np.quantile(env, [.5, .25, .75], axis=0)
        ax.plot(times, med, color=colors[tech], label=names[tech], lw=2)
        ax.fill_between(times, low, high, color=colors[tech], alpha=.15)
    ax.axvline(0, color="#777777", lw=1, ls="--")
    ax.axhline(-20, color="#aaaaaa", lw=1, ls=":")
    ax.set(xlim=(-60, 400), ylim=(-65, 5), xlabel="Time from reference onset (ms)",
           ylabel="RMS relative to early peak (dB)", title="1  Broadband onset aligns; many muted peaks decay")
    ax.legend(frameon=False, fontsize=9)
    ax = axs[0, 1]
    for i, tech in enumerate(colors):
        r = summary["techniques"][tech]
        observed = r["decay"]["20"]["observed"]
        n = r["targets"]
        ax.bar(i, 100 * observed / n, color=colors[tech])
        ax.bar(i, 100 * (n - observed) / n, bottom=100 * observed / n, color="#dce1e2")
        ax.text(i, max(8, 50 * observed / n + 3), f"{observed}/{n}\nobserved", ha="center", va="center")
        ax.text(i, 100 - 50 * (n - observed) / n, f"{n-observed}/{n}\nnot observed", ha="center", va="center", fontsize=9)
    ax.set(xticks=[0, 1], xticklabels=["Palm mute", "Pick"], ylim=(0, 105), ylabel="Events (%)",
           title="2  Sustained 20 dB drop: censored values stay unknown")
    ax.text(.02, .97, "65 muted observations: median 50 ms\n45 muted events reach the drop by 100 ms",
            transform=ax.transAxes, va="top", fontsize=9)
    ax = axs[1, 0]
    windows = ["early", "local", "middle", "late"]
    for tech in colors:
        r = extra["techniques"][tech]["target_band_over_early_db"]
        mid = [0] + [r[w]["median"] for w in windows[1:]]
        low = [0] + [r[w]["q25"] for w in windows[1:]]
        high = [0] + [r[w]["q75"] for w in windows[1:]]
        ax.plot(range(4), mid, marker="o", color=colors[tech], lw=2, label=names[tech])
        ax.fill_between(range(4), low, high, color=colors[tech], alpha=.15)
    ax.set(xticks=range(4), xticklabels=["0-140", "20-160", "140-280", "280-420"],
           xlabel="Fixed reference-centered window (ms)", ylabel="Target-band amplitude vs early (dB)",
           title="3  Nominal target band weakens faster in muted samples")
    ax.legend(frameon=False, fontsize=9)
    ax = axs[1, 1]
    for shift, tech in ((-.18, "palm-mute"), (.18, "pick")):
        r = summary["techniques"][tech]
        counts = [r["spectra"]["reference"][w]["target_visible"] for w in windows]
        bars = ax.bar(np.arange(4) + shift, [100 * x / r["targets"] for x in counts], .34,
                      color=colors[tech], label=names[tech])
        ax.bar_label(bars, labels=[str(x) for x in counts], fontsize=9, padding=3)
    ax.set(xticks=range(4), xticklabels=["Early", "Local", "Middle", "Late"], ylim=(0, 118),
           ylabel="Visible nominal target band (%)", title="4  Earlier window adds only five visible muted targets")
    ax.legend(frameon=False, fontsize=9)
    ax = axs[2, 0]
    positions = np.arange(4)
    labels = ["Mute\nBudget", "Mute\nP1", "Pick\nBudget", "Pick\nP1"]
    for shift, key, color, label in ((-.18, "cached_local_top1", "#9099a1", "Original local mean"),
                                     (.18, "cached_nearest_top1", "#cc7948", "Original nearest frame")):
        counts = [summary["techniques"][t]["arms"][a][key] for t, a in
                  (("palm-mute", "budget"), ("palm-mute", "budget_p1"), ("pick", "budget"), ("pick", "budget_p1"))]
        sizes = [109, 109, 35, 35]
        bars = ax.bar(positions + shift, [100 * v / n for v, n in zip(counts, sizes)], .34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v}/{n}" for v, n in zip(counts, sizes)], padding=3, fontsize=9)
    ax.set(xticks=positions, xticklabels=labels, ylim=(0, 58), ylabel="Frozen dense Top1 (%)",
           title="5  Nearest-frame timing alone does not fix ranking")
    ax.legend(frameon=False, fontsize=9)
    ax = axs[2, 1]
    for shift, tech in ((-.18, "palm-mute"), (.18, "pick")):
        counts = [summary["register_counts"][tech].get(str(i), 0) for i in range(4)]
        bars = ax.bar(np.arange(4) + shift, counts, .34, color=colors[tech], label=names[tech])
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set(xticks=range(4), xticklabels=["40-51", "52-63", "64-75", "76-88"], xlabel="Nominal MIDI register",
           ylabel="Fixed target events", ylim=(0, 76), title="6  Register confound limits causal interpretation")
    ax.text(.98, .98, "Only 4 muted + 6 pick events in matched strata", transform=ax.transAxes,
            ha="right", va="top", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(ROOT / "pitch-completion-v2-muted-results.png", dpi=160)
    fig.savefig(ROOT / "pitch-completion-v2-muted-results.svg")
    plt.close(fig)


def main():
    assert not REPORT.exists() and not (RUN / "descriptive-supplement.json").exists()
    summary, verification = read("summary.json"), read("verification.json")
    assert verification["passed"] and summary["groups"] == 150
    acoustic, pairs = rows("acoustic.jsonl"), rows("pairs.jsonl")
    extra = supplement(acoustic, pairs)
    (RUN / "descriptive-supplement.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False) + "\n")
    chart(summary, acoustic, extra)
    mute, pick = summary["techniques"]["palm-mute"], summary["techniques"]["pick"]
    doc = f"""# 闷音的起音、衰减与局部音高证据

全部固定样本及独立复算已完成。**宽带起音偏移不是闷音主要阻塞；短促衰减和较弱的标称音高证据确实存在，但提前取帧不足以修复排序。** 目标频段经常比模型首名竞争频段更强，模型仍排错，说明还需检查目标发声音高、瞬态与有音高部分的区别，以及模型对局部证据的利用。

沿用 150 个目标、双臂第 40 轮缓存；本轮只读取音频并分析既有输出，没有训练、推理、调参、重标真值或生产切换。这是已观察内部数据上的研究诊断，不是新泛化成绩。

![固定闷音与普通拨弦的包络、衰减、频段和排序对照](pitch-completion-v2-muted-results.png)

图中的折线表示逐事件中位数，阴影表示第 25–75 百分位；不是置信区间。

## 1. 参考起音基本对齐宽带攻击

| 固定指标 | 闷音 | 普通拨弦 |
|---|---:|---:|
| 目标数 / 录音轨道数 | 109 / 18 | 35 / 20 |
| 可信宽带起音代理 | {mute["reliable_attack"]}/109 | {pick["reliable_attack"]}/35 |
| 可信代理相对参考起音的中位偏移 | +5 ms | +5 ms |
| 可信代理的绝对偏移大于 20 ms | 1 | 0 |
| 参考起音相对候选组起音的中位偏移 | +3.9 ms | +7.0 ms |
| 窗口截断 / 穿越已知屏蔽区 | 0 / 0 | 0 / 0 |

包络采用原采样率的 10 ms RMS 窗、5 ms 步长；代理取参考前后 60 ms 内最大正能量增量。可信条件同时约束瞬时上升、前窗基线、相对峰值和绝对能量。它只能证实宽带攻击，不是某个音高的起音真值，也没有据此移动参考标签。

先前模型缓存的起音取帧覆盖仅漏掉内部 2/150 个目标。本轮宽带代理进一步不支持“大面积时间错位”解释。它仍不能排除少数事件的频段起音晚于噪声攻击，或神经网络帧受上下文感受野影响。

## 2. 一部分闷音快速衰减，400 ms 标签不能代表持续声

AG-PT 的 109 个闷音及 35 个普通拨弦，参考时长全部为固定 400 ms。它是导入时的统一事件窗口，不能用来证明音符真实持续到 400 ms。

| 声学指标 | 闷音 | 普通拨弦 |
|---|---:|---:|
| 峰后出现持续 30 ms 的 12 dB 衰减 | 78/109 | 9/35 |
| 峰后出现持续 30 ms 的 20 dB 衰减 | 65/109 | 0/35 |
| 20 dB 衰减在参考后 100 ms 内出现 | 45/109 | 0/35 |
| 已观察 20 dB 衰减事件的时刻中位数 | 50 ms，n=65 | 未观察到 |
| 晚窗 [200,340] / 早窗 [20,160] RMS 中位比 | −5.67 dB | −3.24 dB |
| [20,200] ms 包络衰减斜率中位数 | −43.74 dB/s | −21.54 dB/s |

**44 个闷音与 35 个普通拨弦未达到 20 dB 条件，属于右删失；不能把 50 ms 当成全部闷音的中位时长，也不能把观察窗结束当作音符结束。** 宽带衰减可能反映攻击瞬态消失，仍不等于目标音高结束。

109 个闷音中 3 个在参考后 500 ms 内还有其他已知攻击；普通拨弦为 0 个。它们保留并标记，不把混合声音当单一音符的精确 offset。全部 150 个目标中该情况为 7 个，包括合成控制；positive-only 录音还可能有未知活动。

## 3. 标称目标频段随时间减弱，提前窗口只补少量可见性

相同长度的 140 ms Hann FFT，固定 ±35 cents 音高带。可见条件沿用相对 70–2200 Hz 最强峰 ≥−30 dB、RMS ≥1e−5；所有窗口以参考起音对齐，候选组对齐结果另行保留。

FFT 零填充只细化频率采样，不提高 140 ms 窗的实际分辨率；低频窄带尤其容易受谱泄漏影响。频段可见不能代替音符真值，未达到条件也不证明标签错误。

| 参考后窗口 | 闷音目标频段可见 | 普通拨弦目标频段可见 |
|---|---:|---:|
| [0,140] ms，early | 61/109 | 35/35 |
| [20,160] ms，local | 56/109 | 35/35 |
| [140,280] ms，middle | 60/109 | 35/35 |
| [280,420] ms，late | 59/109 | 35/35 |

从 early 到 late，目标窄带幅度的逐事件比值中位数为 **−15.96 dB（闷音）与 −2.26 dB（普通拨弦）**；early 到 local 为 −4.95 与 −0.19 dB。频段衰减和宽带衰减口径不同，不能互换。可见条件是相对其他频率的幅度，所以晚窗可见数量并不需要随绝对幅度单调下降。

early 比 local 增加的可见闷音只有 5 个；另 48 个在两窗均未达到窄带条件。提前取窗能保留部分攻击附近信号，但无法覆盖大多数证据缺口。候选组对齐的 early / local 可见数也为 61 / 56。

目标 ±100 cents 宽带的 early 峰值绝对偏移中位数为 92.5 cents（闷音）、7.5 cents（普通拨弦）。闷音的局部最大值经常靠近检索带边缘，**不能把它解释成已测得的真实跑调或直接用该峰重标音高**：短窗谱泄漏、邻近共振和很弱的标称基频均可能形成边缘最大值。非泛音标签仍是原标称音高，未获得新的人工发声音高审核。

early 高频 [3,8] kHz / [70,2200] Hz 功率比中位数为 −32.5 dB（闷音）与 −14.2 dB（普通拨弦）。本项固定窗口不支持“闷音主要因为更强高频噪声”这一简单解释；音区、力度和轨道差异仍会影响这个描述。early 第 2–6 谐波与基频幅度平方和比为 −13.7 与 +6.1 dB，也不能独立判断真假音符。

## 4. 音频目标更强，模型仍会输给固定竞争者

竞争音高始终取旧 dense_local 第一名非目标，不按声学窗口重选：

| 参考 early 窗中的阻塞检查 | Budget | Budget + P1 |
|---|---:|---:|
| 闷音模型首名阻塞 | 101/109 | 107/109 |
| 阻塞且目标频段比固定竞争频段强至少 6 dB | 80/101 | 79/107 |
| 上述情况且目标通过可见条件 | 48/101 | 43/107 |
| 普通拨弦模型首名阻塞 | 20/35 | 27/35 |
| 普通拨弦阻塞、目标可见且强至少 6 dB | 15/20 | 23/27 |

第一种声学比值可能同时比较很弱的两个频段，因此另列目标可见的交集。可见并更强的目标仍被模型排在竞争者之后，说明阻塞不能仅归于目标音频能量已经消失。频谱更强并不等于独立音符真值，也不意味着把 FFT 排名接入补全头就能提高实际精度。

所有 AG-PT 首名竞争者继续按原参考归属保留“未知”；没有因频谱微弱而宣布它是假音。4 个合成目标另列，不混入闷音统计。

已有最近单帧缓存与原局部均值对照如下；没有新增推理或重新选择帧：

| 冻结 dense Top1 | Budget 局部均值 → 最近帧 | P1 局部均值 → 最近帧 |
|---|---:|---:|
| 闷音 | 8/109 → 7/109 | 2/109 → 4/109 |
| 普通拨弦 | 15/35 → 13/35 | 8/35 → 7/35 |
| 全部内部目标 | 27/150 → 21/150 | 13/150 → 13/150 |

最近帧的 P1 闷音增加 2 个首名，但总体仍未改善。在已观察到 20 dB 衰减的 65 个闷音中，原局部 Top1 为 6→2；未观察到该衰减的 44 个中为 2→0。因此，快速衰减不是解释全部失败的充分条件。

## 5. 音区混杂很强，不能把差异直接归因于技法

| 标称 MIDI 音区 | 闷音 | 普通拨弦 |
|---|---:|---:|
| 40–51 | 1 | 28 |
| 52–63 | 6 | 7 |
| 64–75 | 62 | 0 |
| 76–88 | 40 | 0 |

闷音标称 MIDI 中位数 73，普通拨弦为 45。相同演奏者、吉他、力度及 12 半音音区的匹配只有两个层，共 4 个闷音与 6 个普通拨弦：

| 匹配层 | 闷音 / 拨弦数 | 晚/早 RMS 中位比，闷音 / 拨弦 |
|---|---:|---:|
| 演奏者 0、吉他 4、forte、52–63 | 3 / 3 | −16.70 / −4.22 dB |
| 演奏者 3、吉他 2、forte、40–51 | 1 / 3 | −3.39 / −3.09 dB |

一层差异明显，另一层接近，数量很小，且音区匹配不等于相同音高配对。结果支持“当前闷音目标存在快速衰减和弱窄带证据”，不能证明“闷音技法本身导致所有泛化失败”。数据是既有候选缺口正目标集合，不代表全部吉他音符；轨道内事件也不是相互独立样本。

下一项应保持现有权重，读取完整逐帧音高/起音输出，核对宽带瞬态与目标窄带证据的对应，并补足同音区普通拨弦对照和疑似弱基频的人工发声音高审核。先验证固定时间证据能否改善当前组起音排序，同时不增加完整标签误报，再决定小规模训练；当前仍不支持扩大完整训练或生产晋级。

## 6. 实际验证与证据

生产测量 {summary["elapsed_seconds"]:.1f} 秒；独立脚本 {verification["elapsed_seconds"]:.1f} 秒重读全部 43 条录音及候选缓存，逐项复算 **1,500 个频谱窗口、20,550 个包络点、300 条双臂竞争记录**。全部包络、频段、配对、分层和主汇总一致；合同、两臂权重和原始缓存哈希未变。另有 22.05 / 48 kHz 下的指数衰减、持续正弦、静音共 6 项声学控制通过；前两类包含已知延迟攻击。它们只检验测量行为，不计入真实指标。脚本 lint 通过。

首版独立核验器用 k/200 重建时间，生产登记用 k×0.005 的序列化值；在半采样边界会发生浮点舍入的 1 个采样差异。r2 只改为读取冻结计划中的精确时间中心，测量函数仍独立实现，没有放宽误差、重跑生产或改动指标。原脚本、失败日志和修订登记保留。

目标频段下降、可见性转换和失败交集是主测量后的描述性重汇总，另存 supplement；未新增音频窗口、阈值选择或模型推理。完整验证清单另见 delivery-verification.json。

- [测量前登记](pitch-completion-v2-muted-preregistration.md)
- [固定计划](apps/api/data/training/pitch-completion-v2-muted-v1/plan.json)
- [主汇总](apps/api/data/training/pitch-completion-v2-muted-v1/summary.json)
- [全部逐事件包络与频谱](apps/api/data/training/pitch-completion-v2-muted-v1/acoustic.jsonl)
- [双臂固定竞争音高](apps/api/data/training/pitch-completion-v2-muted-v1/pairs.jsonl)
- [描述性补充](apps/api/data/training/pitch-completion-v2-muted-v1/descriptive-supplement.json)
- [声学测量控制](apps/api/data/training/pitch-completion-v2-muted-v1/controls.json)
- [独立复算](apps/api/data/training/pitch-completion-v2-muted-v1/verification.json)
- [核验器修订登记](apps/api/data/training/pitch-completion-v2-muted-v1/verification-r2-amendment.json)
- [交付核验](apps/api/data/training/pitch-completion-v2-muted-v1/delivery-verification.json)
- [可缩放图表](pitch-completion-v2-muted-results.svg)
"""
    REPORT.write_text(doc)
    print(json.dumps({"report": REPORT.name, "figures": 2, "descriptive_supplement": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
