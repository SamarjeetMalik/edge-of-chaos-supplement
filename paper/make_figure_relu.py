#!/usr/bin/env python3
"""Figure 2 (ReLU, a simple root), redrawn 2026-11-08 in the house matplotlib style so that it matches Figures 1 and 3.

The data are copied verbatim from the pgfplots coordinates the submitted version drew inline in body.tex (commit 9678b3a), which in
turn come from experiments/relu_edge.py and the registered ReLU runs (RESULT_relu_confirm.md, RESULT_relu_power.md). Nothing is
recomputed here; this script changes presentation only.

Usage:  python paper/make_figure_relu.py   ->  paper/figures/figRelu.pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42})

EXACT = [(8, 3.1902), (16, 2.8224), (24, 2.6961), (64, 2.5670), (256, 2.5161), (1024, 2.5040), (2048, 2.502)]   # exact chi^2 value P(F)
EXPLORE = [(8, 3.159, 0.007), (16, 2.819, 0.007), (32, 2.639, 0.011), (64, 2.564, 0.013), (128, 2.531, 0.020),
           (256, 2.509, 0.044), (512, 2.483, 0.070)]                                                         # exploratory runs, 95%
HELDOUT_OPEN = [(24, 2.7043, 0.0099), (900, 2.475, 0.073)]       # registered held-out widths (F = 1024 underpowered, drawn offset)
HELDOUT_POWERED = [(1150, 2.5016, 0.0391)]                       # registered powered follow-up at F = 1024 (drawn offset)

def draw(ax, legend=True):
    ax.axhline(2.5, color="gray", ls="--", lw=0.9, label=r"proved limit $5/2$")
    ax.plot(*zip(*EXACT), "-", color="#b2182b", lw=1.0, label=r"exact $\chi^2$ value $P(F)$")
    ax.errorbar([p[0] for p in EXPLORE], [p[1] for p in EXPLORE], yerr=[p[2] for p in EXPLORE], fmt="o", ms=3.2, color="0.45",
                capsize=1.5, lw=0.8, label="exploratory runs")
    ax.errorbar([p[0] for p in HELDOUT_OPEN], [p[1] for p in HELDOUT_OPEN], yerr=[p[2] for p in HELDOUT_OPEN], fmt="s", ms=3.6,
                mfc="white", color="#2166ac", capsize=1.5, lw=0.8, label="registered, held-out $F$")
    ax.errorbar([p[0] for p in HELDOUT_POWERED], [p[1] for p in HELDOUT_POWERED], yerr=[p[2] for p in HELDOUT_POWERED], fmt="s",
                ms=3.6, color="#2166ac", capsize=1.5, lw=0.8, label="registered, powered rerun")
    ax.set_xscale("log", base=2); ax.set_xlim(6, 3000); ax.set_ylim(2.35, 3.25)
    ax.set_xticks([8, 32, 128, 512, 2048]); ax.set_xticklabels(["8", "32", "128", "512", "2048"])
    ax.set_xlabel("width $F$"); ax.set_ylabel(r"$F(\log g_\times - \log 2)$")
    if legend:
        ax.legend(frameon=False, loc="upper right", handlelength=1.3, labelspacing=0.25)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(3.6, 2.1))
    draw(ax)
    p = os.path.join(HERE, "figures", "figRelu.pdf"); fig.savefig(p); print("wrote", p)
