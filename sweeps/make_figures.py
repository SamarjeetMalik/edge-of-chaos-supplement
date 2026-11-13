#!/usr/bin/env python3
"""
Figures for an earlier short version.

  fig1_conic    the symmetry-derived ground truth overlaid on the measured
                chi*=0 locus, at S=1 and S=8 -- the speckle is visible directly
  fig2_speckle  boundary pixels and connected components vs S, against the
                analytic values
  fig3_gating   what survives the resolvability requirement |chi*| > z*SE,
                across widths

fig2 and fig3 read data/figure_data_full.json (figure_data.py --full).
fig1 recomputes two fields (~2 min) because the level-set masks are not cached.

Palette is colourblind-safe; every axis is labelled; no unlabelled colormaps.

Usage:  python make_figures.py
"""
import json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "log_paper"))

from fractal_frontier import sign_boundary
import linear_boundary as lb
from figure_data import field_moments   # streaming: O(1) memory in S

# colourblind-safe (Okabe-Ito subset)
C_MEAS, C_TRUTH, C_NULL = "#0072B2", "#D55E00", "#666666"
C_Z0, C_Z1 = "#56B4E9", "#E69F00"

RC = {
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
    # Type 42 = TrueType. Matplotlib defaults to Type 3, which embeds glyphs
    # under /uniXXXX names: the text is then neither extractable nor searchable
    # and renders as broken glyph codes in some viewers. Six figures shipped that
    # way (fig1-fig6). Many venues also disallow Type 3 at camera-ready.
    "pdf.fonttype": 42, "ps.fonttype": 42,
}
plt.rcParams.update(RC)

OUT = os.path.join(_HERE, "figures")
DATA = os.path.join(_HERE, "data", "figure_data_full.json")


def load():
    with open(DATA, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
def fig1_conic(d):
    """Analytic conic over the measured level set, at two averaging levels."""
    pairs = lb.load_repo_pairs()
    _label, (A, _Ab, _er) = next(iter(pairs.items()))
    mu = lb.mu_max(A)
    res, L = d["speckle"]["res"], d["speckle"]["L"]
    ss = np.linspace(0.02, 1.8, res)
    sn = np.linspace(0.0, 1.6 / mu, res)

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.5), sharey=True)
    for ax, S in zip(axes, (1, 32)):
        g, _se = field_moments(A, ss, sn, L, 6, range(S))
        b = sign_boundary(g)
        yy, xx = np.where(b)                       # rows = ss index, cols = sn
        ax.scatter(sn[xx], ss[yy], s=0.7, c=C_MEAS, linewidths=0,
                   label=f"measured ($S={S}$)")
        # analytic conic ss^2 + mu^2 sn^2 = 1
        sn_c = np.linspace(0, min(1 / mu, sn[-1]), 400)
        ax.plot(sn_c, np.sqrt(np.clip(1 - mu ** 2 * sn_c ** 2, 0, None)),
                c=C_TRUTH, lw=1.6, label=r"analytic conic")
        ax.set_xlabel(r"$\sigma_{\mathrm{neighbour}}$")
        ax.set_title(f"$S={S}$ realization" + ("s" if S > 1 else ""))
        ax.set_xlim(sn[0], sn[-1]); ax.set_ylim(ss[0], ss[-1])
    axes[0].set_ylabel(r"$\sigma_{\mathrm{self}}$")
    axes[1].legend(loc="upper right", frameon=False)
    p = os.path.join(OUT, "fig1_conic.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


# --------------------------------------------------------------------------
def fig2_speckle(d):
    """Pixels and components vs S, against the analytic values.

    Review fix 2026-09-13: the left panel carried a single y tick (10^3), the S=1
    markers were half-clipped at the top edge, and a grid style differed from every
    other figure. Now: labelled ticks spanning the data and the analytic line, 15%
    log-padding top and bottom, no grid.
    """
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    # an imported module (linear_boundary) switches the global style at import
    plt.style.use("default"); plt.rcParams.update(RC)
    sp = d["speckle"]
    S = [r["S"] for r in sp["rows"]]
    px = [r["px"] for r in sp["rows"]]
    comps = [r["comps"] for r in sp["rows"]]
    an = sp["analytic"]

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.2))
    for ax, y, ref, name, ticks in (
            (axes[0], px, an["px"], "boundary pixels", [100, 200, 500, 1000, 2000]),
            (axes[1], comps, an["comps"], "connected components", [1, 2, 5, 10, 20, 50, 100])):
        ax.grid(False)
        ax.plot(S, y, "o-", c=C_MEAS, ms=4, lw=1.4, label="measured", clip_on=False)
        ax.axhline(ref, ls="--", c=C_TRUTH, lw=1.2, label=f"analytic ({ref})")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(S); ax.set_xticklabels(S)
        lo, hi = min(min(y), ref), max(max(y), ref)
        ax.set_ylim(lo / 1.35, hi * 1.35)
        ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lo / 1.35 <= t <= hi * 1.35]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("realizations averaged, $S$")
        ax.set_ylabel(name)
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_speckle.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


# --------------------------------------------------------------------------
def fig3_gating(d):
    """What survives |chi*| > z*SE, across widths."""
    rows = d["gating"]["rows"]
    Fs = sorted({r["F"] for r in rows})
    z0 = [next(r["px"] for r in rows if r["F"] == F and r["z"] == 0) for F in Fs]
    z1 = [next(r["px"] for r in rows if r["F"] == F and r["z"] == 1) for F in Fs]

    x = np.arange(len(Fs)); w = 0.36
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.bar(x - w / 2, z0, w, color=C_Z0, label=r"ungated ($z=0$)")
    ax.bar(x + w / 2, z1, w, color=C_Z1, label=r"resolved ($z=1$)")
    for xi, (a, b) in enumerate(zip(z0, z1)):
        ax.text(xi + w / 2, max(b, 1) * 1.15, f"{100*b/max(a,1):.0f}%",
                ha="center", fontsize=6.5, color="#333333")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels([f"$F={F}$" for F in Fs])
    ax.set_ylabel("boundary pixels surviving")
    ax.set_xlabel("layer width")
    ax.legend(frameon=False, loc="upper left")
    p = os.path.join(OUT, "fig3_gating.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(DATA):
        sys.exit(f"missing {DATA} -- run: python figure_data.py --full")
    d = load()
    fig2_speckle(d)
    fig3_gating(d)
    fig1_conic(d)          # last: recomputes fields, slowest
    print("done")
