#!/usr/bin/env python3
"""
Figures for the ICLR 2027 single-headline paper -- the three results measured on
2026-08-15 that had no figure.

  figA_meanfield_null   s5, THE headline. The tangent gain g E[phi'^2] leaves g = 1 at
                        exactly 1 and rises monotonically, so it has NO root above g = 1
                        and C_ind collapses onto C_lin. Mean field predicts zero
                        displacement -- against which the measured crossings are plotted.
  figB_certificate      s5. The 200-cell certificate for Conjecture 1: slack with 95%
                        bootstrap CIs, sorted. Certifies iff the CI lies entirely below 0.
  figC_sigma_b          s7. Measured crossings at sigma_b > 0, where C_lin is UNDEFINED,
                        against the C_ind prediction.

Type 42 (TrueType) throughout: matplotlib's Type 3 default emits /uniXXXX glyph names,
which renders axis labels as glyph codes and makes text unextractable. Six figures in an
earlier build shipped that way.

Usage:  python paper/make_figures_2027.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

OUT = os.path.join(_HERE, "figures")
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_POS, C_NEG, C_REF = "#1b7837", "#b2182b", "#555555"


def figA_meanfield_null():
    """The refutation, in one panel."""
    from induced_boundary import ACTIVATIONS, tangent_gain
    gs = np.linspace(1.0, 6.0, 220)
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for name in ["erf", "tanh", "arctan", "sublinear", "softsign"]:
        phi, dphi = ACTIVATIONS[name]
        gain = [tangent_gain(g, phi, dphi, 0.0)[0] for g in gs]
        ax.plot(gs, gain, lw=1.1, label=name)
    ax.axhline(1.0, color=C_REF, ls="--", lw=0.9)
    ax.plot([1.0], [1.0], "o", ms=4, color="black", zorder=5)
    # Review fix 2026-09-13: the annotation was drawn over the tanh/arctan curves and
    # the legend over sublinear/softsign. Annotation to the empty upper left, legend
    # outside on the right.
    ax.annotate("equals 1 at $g=1$,\nabove 1 after:\nno root above $g=1$",
                xy=(1.0, 1.0), xytext=(1.1, 1.42), fontsize=6.5, va="center",
                arrowprops=dict(arrowstyle="->", lw=0.7, color="black"))
    ax.set_xlabel(r"gain $g=\sigma_{\rm s}^2+\mu_{\max}^2\sigma_{\rm n}^2$")
    ax.set_ylabel(r"$g\,\mathbb{E}[\phi'(Z)^2]$")
    ax.set_title(r"mean field predicts no displacement ($\sigma_{\rm b}=0$)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    p = os.path.join(OUT, "figA_meanfield_null.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


def figB_certificate():
    """200 cells, slack with CIs, sorted. Certifies iff CI entirely below 0."""
    src = os.path.join(_ROOT, "theory_out", "quenched_bound_certificate.json")
    rows = json.load(open(src))["rows"]
    rows.sort(key=lambda r: r["slack"])
    x = np.arange(len(rows))
    m = np.array([r["slack"] for r in rows])
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    cert = np.array([r["certified"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.vlines(x[cert], lo[cert], hi[cert], color=C_POS, lw=0.7, alpha=0.75)
    if (~cert).any():
        ax.vlines(x[~cert], lo[~cert], hi[~cert], color=C_NEG, lw=1.4)
        # Review fix 2026-09-13: the label sat on the green bars near x~180. Lower
        # right is empty (the sorted slack rises left to right).
        ax.annotate("1 unresolved\n(CI straddles 0)",
                    xy=(x[~cert][0], lo[~cert][0]), xytext=(len(rows) * 0.62, -0.125),
                    fontsize=6.5, color=C_NEG, ha="center",
                    arrowprops=dict(arrowstyle="->", lw=0.7, color=C_NEG))
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xlabel("graph $\\times$ activation cell (sorted by slack)")
    ax.set_ylabel("slack (numerical check)")
    ax.set_title(f"{int(cert.sum())}/{len(rows)} supported (CI < 0), 0 violated")
    p = os.path.join(OUT, "figB_certificate.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


def figC_sigma_b():
    """Crossings at sigma_b > 0, where C_lin does not exist."""
    src = os.path.join(_ROOT, "e2_out", "e2_sigma_b.json")
    d = json.load(open(src))
    rows, preds = d["rows"], d["predictions"]
    sbs = sorted({r["sigma_b"] for r in rows})
    graphs = sorted({r["graph"] for r in rows})
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for g in graphs:
        ys = [next((r["crossing"] for r in rows
                    if r["graph"] == g and r["sigma_b"] == s), np.nan) for s in sbs]
        ax.plot(sbs, ys, "-o", ms=2.5, lw=0.8, alpha=0.65, color="#4575b4")
    # Predictions on the SETTLED finite-width convention (conic radius), from
    # experiments/sigma_b_reanalyze.py; e2_sigma_b.json still stores the retired
    # sigma_s*(1+0.5632/F) values (review fix 2026-09-13). sigma_b = 0 is included:
    # there C_ind = C_lin by Proposition 3, i.e. the finite-width boundary 0.9729.
    rs = json.load(open(os.path.join(_ROOT, "iclr_out", "sigma_b_conic_radius.json")))
    pr = [rs["predictions"][str(float(s))]["sigma_s_fw"] for s in sbs]
    ax.plot([], [], "-o", ms=2.5, lw=0.8, alpha=0.65, color="#4575b4",
            label=f"measured ({len(graphs)} graphs)")
    ax.plot(sbs, pr, "-s", ms=4, lw=1.4, color=C_NEG,
            label=r"$\mathcal{C}_{\rm ind}$ prediction")
    # C_lin exists only at sigma_b = 0: a marker there, not a line across the panel.
    ax.plot([0.0], [0.8660], marker="D", ms=4, color=C_REF, ls="none",
            label=r"$\mathcal{C}_{\rm lin}$ (only at $\sigma_{\rm b}=0$)")
    ax.set_xlabel(r"bias scale $\sigma_{\rm b}$")
    ax.set_ylabel(r"crossing $\sigma_{\rm s}$")
    ax.set_title("nonzero bias: a threshold where the conic has none")
    ax.legend(frameon=False, loc="upper left", fontsize=6.3)
    p = os.path.join(OUT, "figC_sigma_b.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figA_meanfield_null()
    figB_certificate()
    figC_sigma_b()
    print("done")
