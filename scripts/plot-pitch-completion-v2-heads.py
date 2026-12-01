#!/usr/bin/env python3
"""Render only the independently audited frozen diagnosis data."""
# ruff: noqa: E402
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
os.environ["MPLCONFIGDIR"] = str(RUN / "plot-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

verification = json.loads((RUN / "verification.json").read_text())
assert verification["passed"]
summary = json.loads((RUN / "summary.json").read_text())
data = summary["summaries"]
facts = json.loads((RUN / "review-facts.json").read_text())
assert json.loads((RUN / "strata-verification.json").read_text())["passed"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.facecolor": "#f8fafc",
                     "axes.facecolor": "#f8fafc"})
colors = ["#64748b", "#087f8c"]
labels = ["Budget", "Budget + P1"]
fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
for ax, subset in zip(axs[0], ("training", "internal")):
    for j, arm in enumerate(("budget", "budget_p1")):
        x = np.arange(3) + (j - .5) * .32
        if subset == "training":
            r = data[subset][arm]
            vals = [100 * r["ranking"][name]["top1"] / r["targets"]
                    for name in ("raw", "dense_local", "dense_context")]
        else:
            r = facts["posthoc_strata"][arm]["remaining_original_targets_149"]
            vals = [100 * r["ranking"][name]["top1"] / r["targets"]
                    for name in ("completion_rank", "dense_local_rank", "dense_context_rank")]
        bars = ax.bar(x, vals, width=.3, color=colors[j], label=labels[j])
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=3, fontsize=9)
    ax.set_xticks(np.arange(3), ["Completion", "Dense 0–160 ms", "Dense context"])
    ax.set_ylabel("Original target pitches ranked first (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Training audit (642 targets)" if subset == "training" else "Remaining internal targets (149, exploratory)")
    ax.legend(frameon=False, loc="upper right")
ax = axs[1, 0]
for j, arm in enumerate(("budget", "budget_p1")):
    r = facts["posthoc_strata"][arm]["remaining_original_targets_149"]
    vals = [100 * r["sequential_rejections"]["count_zero"] / 149]
    vals += [100 * r[name] / 149 for name in ("count_without_mask_zero", "count_without_audio_zero")]
    bars = ax.bar(np.arange(3) + (j - .5) * .32, vals, width=.3, color=colors[j])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=3, fontsize=9)
ax.set_xticks(np.arange(3), ["Original", "Remove mask term", "Remove audio term"])
ax.set_ylim(0, 100)
ax.set_ylabel("Original positive groups predicted count=0 (%)")
ax.set_title("Remaining 149 targets: count interventions")
ax.text(.02, -.22, "221 harmonic pitch mismatches excluded in the two exploratory panels only.",
        transform=ax.transAxes, fontsize=8, color="#475569")
ax = axs[1, 1]
left = np.zeros(2)
for name, color, text in (("count_zero", "#94a3b8", "Count zero"),
                          ("rank", "#f59e0b", "Outside count cap"),
                          ("threshold", "#ef4444", "Below 0.5"),
                          ("recovered", "#10b981", "Recovered")):
    vals = np.array([data["internal"][arm]["sequential_rejections"][name] for arm in ("budget", "budget_p1")])
    bars = ax.barh(np.arange(2), vals, left=left, color=color, label=text, height=.45)
    for i, v in enumerate(vals):
        if v >= 15:
            ax.text(left[i] + v / 2, i, str(v), va="center", ha="center", fontsize=10)
    left += vals
ax.set_yticks(np.arange(2), labels)
ax.set_xlim(0, 370)
ax.set_xlabel("Original frozen targets")
ax.set_title("All 370 targets: rejection at the fixed 0.5 threshold")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=8)
fig.suptitle("Dense pitch signal, completion ranking and cardinality bottlenecks",
             fontsize=16, fontweight="bold")
fig.savefig(ROOT / "pitch-completion-v2-head-diagnosis.png", dpi=170)
plt.close(fig)
print("Created pitch-completion-v2-head-diagnosis.png from verified measurements")
