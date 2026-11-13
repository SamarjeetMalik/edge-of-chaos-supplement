#!/usr/bin/env python3
"""
Final figures, from the graph-active-ray sweeps.

  fig10_displacement  measured crossing vs the linearized conic across 17 graphs
  fig11_activations   max chi* by activation with bootstrap CIs -- the
                      differences are real, and no derivative statistic orders them
  fig12_phasemap      crossing / no-crossing over (L, F): width-only, depth-independent

Usage:  python make_final_figures.py
"""
import json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "figures")
S3 = json.load(open(os.path.join(_HERE, "data", "sweep3.json")))
V2 = json.load(open(os.path.join(_HERE, "data", "verify2.json")))

C_MEAS, C_TRUTH, C_NULL = "#0072B2", "#D55E00", "#666666"
C_POS, C_NEG = "#009E73", "#CC79A7"

# Display names (review fix 2026-09-13): "repo-*" was internal jargon. The three are
# graph a of the frozen effective-resistance-stratified benchmark pairs
# (linear_boundary.REPO_PAIRS). Data files keep the original keys.
DISPLAY = {"repo-close": "pair-close", "repo-middle": "pair-mid", "repo-far": "pair-far"}


def show(name):
    return DISPLAY.get(name, name)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
    # Type 42 = TrueType. Matplotlib defaults to Type 3, which embeds glyphs
    # under /uniXXXX names: the text is then neither extractable nor searchable
    # and renders as broken glyph codes in some viewers. Six figures shipped that
    # way (fig1-fig6). Many venues also disallow Type 3 at camera-ready.
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def fig10_displacement():
    rows = [r for r in S3["G1"]["rows"] if r["tanh_crossings"]]
    conic = S3["conic_sigma_s"]
    rows.sort(key=lambda r: r["mu_max"])
    x = np.arange(len(rows))
    meas = [r["tanh_crossings"][0] for r in rows]
    lin = [r["linear_crossings"][0] if r["linear_crossings"] else np.nan for r in rows]
    # 2026-09-19: the S=32 first sign change fired early on noise in 11/17 graphs (E2). Converged crossings,
    # S doubled until the averaged field changes sign exactly once, from theory_out/e2_step4_converged.json.
    CONV = json.load(open(os.path.join(os.path.dirname(_HERE), "theory_out", "e2_step4_converged.json")))
    conv = [CONV[r["graph"]]["crossing"] for r in rows]

    # 4.4in wide: at 0.72\linewidth in the paper this prints near native size (the
    # 6.4in version shrank 8pt text to ~5pt once the legend moved above the axes).
    fig, ax = plt.subplots(figsize=(4.4, 2.2))
    # The finite-width law corrects the conic RADIUS (boundary_extensions.py:139,
    # "RHS gain sigma_crit(F)^2"), so on the graph-active ray (mu^2 sn^2 = 1/4) the
    # boundary is sqrt(sigma_crit^2 - 1/4) = 0.9729 at F = 6 -- not conic*(1+0.5632/F).
    sys.path.insert(0, os.path.dirname(_HERE)); import finite_width as FWL
    fw = FWL.ray_boundary(6)   # exact (Theorem 1)
    ax.axhline(conic, c=C_TRUTH, lw=1.6, ls="--",
               label=f"linearized conic ({conic:.4f})")
    ax.axhline(fw, c=C_TRUTH, lw=1.0, ls=":",
               label=f"finite-width threshold ({fw:.4f})")
    ax.plot(x, lin, "s", c=C_TRUTH, ms=3.5, label="linear control (measured)")
    ax.plot(x, meas, "o", mfc="none", mec=C_MEAS, ms=4.0, mew=0.8, label=r"$\tanh$, $S=32$ first sign change")
    ax.plot(x, conv, "o", c=C_MEAS, ms=4.2, label=r"$\tanh$, converged (one sign change)")
    for xi, m in zip(x, conv):
        ax.plot([xi, xi], [conic, m], c=C_MEAS, lw=0.8, alpha=0.45, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([show(r["graph"]) for r in rows], rotation=55, ha="right")
    ax.set_ylabel(r"crossing $\sigma_{\mathrm{s}}^\star$")
    ax.set_ylim(0.75, 1.95)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    # Legend ABOVE the axes: inside, it sat on the PROTEINS-0 marker at 1.67.
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              handlelength=1.6, columnspacing=1.2, borderaxespad=0.1, fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6)
    p = os.path.join(OUT, "fig10_displacement.pdf"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


def _sci(v):
    if v == 0:
        return "$0$"
    e = int(np.floor(np.log10(abs(v)))); m = v / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$" if e != 0 else f"${v:.2f}$"


def fig11_activations():
    r = V2["V1"]["rows"]
    names = ["erf", "tanh", "arctan", "softsign", "sublinear"]
    m = [r[n]["chi_max"] for n in names]
    lo = [r[n]["chi_max"] - r[n]["lo"] for n in names]
    hi = [r[n]["hi"] - r[n]["chi_max"] for n in names]
    cols = [C_POS if r[n]["significant"] else C_NEG for n in names]
    # Derivative tail phi'(20). The stored tanh value is 0.0 because it was computed as
    # 1 - tanh(20)^2, which underflows in float64; the true value is
    # sech^2(20) = 4e^{-40}/(1+e^{-40})^2 = 1.7e-17 (review fix 2026-09-13). The other
    # four stored values are correct to the digits printed.
    g3 = {row["activation"]: row["phi_prime_tail"] for row in S3["G3"]["rows"]}
    x20 = 20.0
    tails = {n: g3[n] for n in names}
    tails["tanh"] = 4 * np.exp(-2 * x20) / (1 + np.exp(-2 * x20)) ** 2
    # G3 stores sup phi' over the grid points with |x| > 20 (first point 20.004), so the
    # closed forms at exactly 20 agree to ~1e-3 relative, not to machine precision.
    assert abs(tails["arctan"] * (1 + x20 ** 2) - 1) < 1e-3
    assert abs(tails["softsign"] * (1 + x20) ** 2 - 1) < 1e-3

    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    x = np.arange(len(names))
    ax.bar(x, m, 0.62, yerr=[lo, hi], capsize=3.5, color=cols)
    ax.axhline(0, c="k", lw=0.9)
    for xi, n in zip(x, names):
        ax.text(xi, -0.034, _sci(tails[n]), ha="center", fontsize=5.6, color="#444444")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel(r"$\max\ \chi^\star$ over $\sigma_{\mathrm{s}}$  ($F=6$)")
    ax.set_ylim(-0.040, 0.082)
    # Key text in the upper RIGHT: the upper left sat under the erf bar and error bar.
    ax.text(0.98, 0.96, "green: CI lies above 0", transform=ax.transAxes,
            fontsize=6.5, va="top", ha="right", color=C_POS)
    ax.text(0.98, 0.87, r"below each bar: tail $\phi'(20)$", transform=ax.transAxes,
            fontsize=6, va="top", ha="right", color="#444444")
    p = os.path.join(OUT, "fig11_activations.pdf"); fig.savefig(p); plt.close(fig)
    print("wrote", p, {n: f"{tails[n]:.3e}" for n in names})


def fig12_phasemap():
    rows = S3["G4"]["rows"]
    Ls = sorted({r["L"] for r in rows}); Fs = sorted({r["F"] for r in rows})
    M = np.zeros((len(Ls), len(Fs)))
    for r in rows:
        M[Ls.index(r["L"]), Fs.index(r["F"])] = 1.0 if r["crossing"] else 0.0
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    ax.imshow(M, cmap=matplotlib.colors.ListedColormap([C_NEG, C_POS]),
              aspect="auto", origin="lower", vmin=0, vmax=1)
    ax.set_xticks(range(len(Fs))); ax.set_xticklabels(Fs)
    ax.set_yticks(range(len(Ls))); ax.set_yticklabels(Ls)
    ax.set_xlabel("width $F$"); ax.set_ylabel("depth $L$")
    for i in range(len(Ls)):
        for j in range(len(Fs)):
            ax.text(j, i, "yes" if M[i, j] else "no", ha="center", va="center",
                    fontsize=6, color="white")
    ax.set_title(r"crossing present?  (green = yes)", fontsize=8)
    p = os.path.join(OUT, "fig12_phasemap.pdf"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig10_displacement(); fig11_activations(); fig12_phasemap()
    print("done")
