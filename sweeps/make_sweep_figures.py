#!/usr/bin/env python3
"""
Figures 7-9 from the cluster sweep (data/sweep.json).

  fig7_graphs   17 graphs: tanh never crosses, and the linear crossing is
                graph-independent at the C1 value
  fig8_width    the crossing is absent at F=6, returns at F>=16, and migrates
                toward the linear boundary as width grows -- a finite-width
                obstruction, not a permanent one
  fig9_averaging  box dimension out to S=1024 against the analytic target and
                the noise null

Usage:  python make_sweep_figures.py
"""
import json, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "figures")
D = json.load(open(os.path.join(_HERE, "data", "sweep.json")))

C_MEAS, C_TRUTH, C_NULL = "#0072B2", "#D55E00", "#666666"
FAM = {"repo": "#0072B2", "ER": "#009E73", "BA": "#CC79A7",
       "WS": "#E69F00", "MUTAG": "#56B4E9", "PROTEINS": "#D55E00",
       "ENZYMES": "#8B4513", "IMDB": "#666666"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
    # Type 42 = TrueType. Matplotlib defaults to Type 3, which embeds glyphs
    # under /uniXXXX names: the text is then neither extractable nor searchable
    # and renders as broken glyph codes in some viewers. Six figures shipped that
    # way (fig1-fig6). Many venues also disallow Type 3 at camera-ready.
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def family(lab):
    for k in FAM:
        if lab.startswith(k):
            return k
    return "repo"


def fig7_graphs():
    rows = D["E1"]["rows"]
    pred = D["E1"]["c1_prediction"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.4))
    seen = set()
    for r in rows:
        f = family(r["graph"])
        lbl = f if f not in seen else None
        seen.add(f)
        a1.plot(r["mu_max"], r["tanh_chi_max"], "o", ms=4.5, c=FAM[f], label=lbl)
        if r["linear_crossings"]:
            a2.plot(r["mu_max"], r["linear_crossings"][0], "o", ms=4.5, c=FAM[f])
    a1.axhline(0, c="k", lw=0.9)
    a1.set_xlabel(r"$\mu_{\max}(A)$")
    a1.set_ylabel(r"$\max_{\sigma_{\mathrm{s}}}\ \chi^\star$  ($\tanh$)")
    a1.set_title(r"$\tanh$: never reaches zero", fontsize=8)
    a1.legend(frameon=False, ncol=2, loc="lower left")

    a2.axhline(pred, ls="--", c=C_TRUTH, lw=1.3,
               label=f"C1 law $1+0.5632/F$ = {pred:.4f}")
    a2.set_xlabel(r"$\mu_{\max}(A)$")
    a2.set_ylabel(r"linear crossing $\sigma_{\mathrm{s}}^\star$")
    a2.set_ylim(1.05, 1.14)
    a2.set_title("linear: graph-independent", fontsize=8)
    a2.legend(frameon=False, loc="upper right")
    p = os.path.join(OUT, "fig7_graphs.pdf"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


def fig8_width():
    rows = D["E2"]["rows"]
    F = np.array([r["F"] for r in rows], float)
    fig, ax = plt.subplots(figsize=(3.7, 2.6))
    Fg = np.logspace(np.log10(5), np.log10(300), 200)
    ax.plot(Fg, 1 + 0.5632 / Fg, c=C_TRUTH, lw=1.4, ls="--",
            label=r"C1 law $1+0.5632/F$")
    lin = [r["linear_crossings"][0] if r["linear_crossings"] else np.nan
           for r in rows]
    ax.plot(F, lin, "s-", c=C_TRUTH, ms=4.5, lw=1.2, label="linear (measured)")
    first = True
    for r in rows:
        if r["tanh_crossings"]:
            ax.plot([r["F"]] * len(r["tanh_crossings"]), r["tanh_crossings"],
                    "o", c=C_MEAS, ms=4.5,
                    label=r"$\tanh$ (measured)" if first else None)
            first = False
        else:
            ax.plot(r["F"], 1.02, "x", c=C_NULL, ms=7, mew=1.6,
                    label=r"$\tanh$: NO crossing")
    ax.set_xscale("log"); ax.set_xticks([6, 16, 48, 128, 256])
    ax.set_xticklabels([6, 16, 48, 128, 256])
    ax.set_xlabel("layer width $F$")
    ax.set_ylabel(r"crossing $\sigma_{\mathrm{s}}^\star$  (at $\sigma_{\mathrm{n}}=0$)")
    ax.legend(frameon=False, loc="upper right")
    p = os.path.join(OUT, "fig8_width.pdf"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


def fig9_averaging():
    e = D["E3"]; rows = e["rows"]; Dan = e["analytic_D"]
    S = [r["S"] for r in rows]; Dv = [r["D"] for r in rows]
    lo = [r["D"] - r["lo"] for r in rows]; hi = [r["hi"] - r["D"] for r in rows]
    fig, ax = plt.subplots(figsize=(3.7, 2.6))
    ax.errorbar(S, Dv, yerr=[lo, hi], marker="o", ms=4.5, lw=1.5, capsize=3,
                c=C_MEAS, label="measured")
    ax.axhline(Dan, ls="--", c=C_TRUTH, lw=1.3,
               label=f"analytic conic ({Dan:.3f})")
    ax.axhline(1.744, ls=":", c=C_NULL, lw=1.3, label="noise null (1.744)")
    ax.set_xscale("log", base=2); ax.set_xticks(S); ax.set_xticklabels(S)
    ax.set_xlabel("realizations averaged, $S$")
    ax.set_ylabel(r"box dimension $D$")
    ax.set_ylim(1.0, 1.82)
    ax.legend(frameon=False, loc="upper right")
    p = os.path.join(OUT, "fig9_averaging.pdf"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig7_graphs(); fig8_width(); fig9_averaging()
    print("done")
