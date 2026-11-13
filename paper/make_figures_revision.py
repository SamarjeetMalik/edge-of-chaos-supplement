#!/usr/bin/env python3
"""Revision figures. All four are built from data already on disk -- no compute.

This module is the sole producer of four of the paper's eleven placed figures, two
of them in the main text.

  figD_width    R3. Displacement over the finite-width-corrected linear boundary,
                against width, per activation, with CIs bootstrapped over graphs.
                Answers the reviewer's finite-width objection directly.  [main text]
  figE_forest   R4. The initialization null as a forest plot: paired improvement
                over Kaiming per arm, on BOTH denominators, plus the fraction of
                informative cells. Makes the negative result readable at a glance.
  figF_multi    R10. The 2-D geometry on four graphs spanning mu_max.  [main text]
  figG_alignment  R6. State-tangent alignment against certificate slack.

figF_heatmap is the superseded single-graph version of figF_multi (R2, before R10
widened it to four graphs). It is no longer called and no longer shipped, and its
cache path is stale -- e2_out holds field2d_BA-n16.npz, not field2d_BA16.npz. Left
in place as the record of what R10 replaced; do not add it to __main__ without
fixing that path first, and note that shipping it would put a twelfth PDF in
paper/figures/ and break the standing staged==placed gate.

Type 42 (TrueType) throughout: matplotlib's Type 3 default emits /uniXXXX glyph
names, which renders axis labels as glyph codes and makes text unextractable.

Usage:  python paper/make_figures_revision.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
OUT = os.path.join(_HERE, "figures")

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
FW_A = 0.5632
ACT_C = {"tanh": "#1b7837", "erf": "#4575b4", "arctan": "#b2182b",
         "softsign": "#984ea3", "sublinear": "#e08214"}


sys.path.insert(0, _ROOT)
import finite_width as FWL  # noqa: E402


def fw_linear(F):
    # exact finite-width linear boundary on the graph-active ray (Theorem 1)
    return FWL.ray_boundary(F)


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else np.nan, np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------------------
def figD_width():
    """R3: displacement vs width. CIs bootstrap over GRAPHS, not seed groups."""
    src = os.path.join(_ROOT, "e1_out", "e1_width.json")
    d = json.load(open(src))
    rows, widths, acts = d["rows"], d["widths"], d["acts"]

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for act in acts:
        xs, ms, los, his, cens = [], [], [], [], []
        for F in widths:
            sub = [r for r in rows if r["act"] == act and r["F"] == F]
            disp = [r["crossing"] / fw_linear(F) - 1.0 for r in sub
                    if np.isfinite(r["crossing"])]
            if not disp:
                continue
            m, lo, hi = boot(disp)
            xs.append(F); ms.append(100 * m)
            los.append(100 * lo); his.append(100 * hi)
            # censored iff not every graph produced a crossing
            cens.append(len(disp) < len(sub))
        xs, ms = np.array(xs), np.array(ms)
        los, his, cens = np.array(los), np.array(his), np.array(cens, bool)
        c = ACT_C[act]
        ax.fill_between(xs, los, his, color=c, alpha=0.13, lw=0)
        ax.plot(xs, ms, "-", color=c, lw=1.2, label=act)
        # filled = complete coverage; open = censored mean (upward biased)
        ax.plot(xs[~cens], ms[~cens], "o", color=c, ms=3.4, zorder=5)
        ax.plot(xs[cens], ms[cens], "o", mfc="white", mec=c, mew=1.0, ms=3.4, zorder=5)

    ax.axhline(0.0, color="#555555", ls="--", lw=0.9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths); ax.set_xticklabels(widths)
    ax.set_xlim(widths[0] / 1.25, widths[-1] * 1.25)
    ax.set_xlabel("width $F$")
    ax.set_ylabel("displacement over exact finite-width\nlinear threshold [%]")

    # Coverage per width, printed as a row ABOVE the axes (review fix 2026-09-13:
    # inside the axes the F=4 and F=6 counts collided and the legend sat on the
    # bands). MIN across activations -- the caption says "as few as 10 of 24".
    n_tot = len({r["graph"] for r in rows})
    trans = ax.get_xaxis_transform()
    for F in widths:
        cov = min(len([r for r in rows if r["act"] == a and r["F"] == F
                       and np.isfinite(r["crossing"])]) for a in acts)
        ax.text(F, 1.03, f"{cov}", transform=trans, ha="center", va="bottom",
                fontsize=6, color="#1b7837" if cov == n_tot else "#b2182b")
    ax.text(0.0, 1.13, f"graphs crossing, of {n_tot} (min over activations)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color="#444444")
    ax.text(0.98, 0.94, "open markers:\ncensored mean", transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color="#444444")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.2),
              handlelength=1.2, columnspacing=0.8, fontsize=6.3)
    p = os.path.join(OUT, "figD_width.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


# ---------------------------------------------------------------------------
def _load_init():
    merge = os.path.join(_ROOT, "e11_merge")
    rows, seen = [], set()
    for f in sorted(os.listdir(merge)):
        if not f.endswith(".jsonl"):
            continue
        for line in open(os.path.join(merge, f)):
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["dataset"], r["arch"], r["L"], r["arm"], r["seed"])
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    return rows


def figE_forest():
    """R4: the initialization null, both denominators, plus informative cells."""
    rows = _load_init()
    by, floors = defaultdict(list), {}
    for r in rows:
        if np.isfinite(r.get("acc", np.nan)):
            by[(r["dataset"], r["arch"], r["L"], r["arm"])].append(r["acc"])
            floors[r["dataset"]] = r["floor"]
    cm = {k: float(np.mean(v)) for k, v in by.items()}

    arms = ["c_lin", "measured", "dezoort_hanin", "residual", "epping"]
    label = {"c_lin": "linearized $\\mathcal{C}_{\\rm lin}$",
             "measured": "measured threshold",
             "dezoort_hanin": "DeZoort–Hanin (ReLU)",
             "residual": "residual aggregation",
             "epping": "Epping GP criterion"}
    common = {(a, b, c) for (a, b, c, arm) in cm if arm == "epping"}

    def contrast(arm, cells=None):
        d = [cm[(ds, ar, L, arm)] - cm[(ds, ar, L, "kaiming")]
             for (ds, ar, L, a2) in cm if a2 == arm
             and (ds, ar, L, "kaiming") in cm
             and (cells is None or (ds, ar, L) in cells)]
        return boot(d), len(d)

    # Cells that can separate the arms at all: not every arm escapes the
    # majority-class floor and not none does. This is a property of the CELL, not
    # of an arm -- the old right panel plotted it once per arm, and the loop never
    # used `arm`, so five identical bars implied a per-arm comparison that does not
    # exist (review fix 2026-09-13). The panel is removed; the count is printed and
    # quoted in the caption.
    esc = {}
    for k, v in by.items():
        e = np.array(v) - floors[k[0]]
        _, lo, _ = boot(e)
        esc[k] = bool(lo > 0)
    cells = sorted({(d_, a_, l_) for (d_, a_, l_, _) in by})
    n_inf = 0
    for c in cells:
        arms_here = [a for a in ["kaiming"] + arms if (c[0], c[1], c[2], a) in esc]
        if len(arms_here) < 2:
            continue
        vals = [esc[(c[0], c[1], c[2], a)] for a in arms_here]
        if any(vals) and not all(vals):
            n_inf += 1
    print(f"  informative cells: {n_inf}/{len(cells)} "
          f"({len(cells) - n_inf} cannot separate the arms)")

    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    y = np.arange(len(arms))[::-1]
    for i, arm in enumerate(arms):
        (m, lo, hi), n = contrast(arm)
        (m2, lo2, hi2), n2 = contrast(arm, common)
        yy = y[i]
        res = lo > 0 or hi < 0
        ax.plot([lo, hi], [yy + 0.13] * 2, "-", color="#1b7837" if res else "#777777",
                lw=1.4)
        ax.plot(m, yy + 0.13, "o", ms=4.2,
                color="#1b7837" if res else "#777777", zorder=5)
        res2 = lo2 > 0 or hi2 < 0
        ax.plot([lo2, hi2], [yy - 0.13] * 2, "-",
                color="#1b7837" if res2 else "#777777", lw=1.0, alpha=0.75)
        ax.plot(m2, yy - 0.13, "s", ms=3.6, mfc="white", mew=1.0,
                mec="#1b7837" if res2 else "#777777", zorder=5)
        print(f"  {arm:14s} own n={n} {m:+.4f} [{lo:+.4f},{hi:+.4f}]  "
              f"common n={n2} {m2:+.4f} [{lo2:+.4f},{hi2:+.4f}]")
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([label[a] for a in arms])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlabel("paired improvement over Kaiming (accuracy)")
    p = os.path.join(OUT, "figE_forest.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


def figF_heatmap(res=200, L=160, F=6, S=16):
    """R2: the 2-D chi* field over (sigma_s, sigma_n), with all three boundaries.

    Nothing 2-D on this axis pair is stored anywhere in the repo -- every field
    routine returns the 2-D array and every caller reduces it to a ray before
    writing -- so this recomputes it. ~3 min at res=200, F=6, N=8, S=16.

    The right panel is not decoration. Appendix D reports that requiring
    |chi*| > SE removes 95-97% of the level set; showing only the raw field would
    invite exactly the speckle objection the paper otherwise pre-empts.
    """
    sys.path.insert(0, os.path.join(_ROOT, "sweeps"))
    sys.path.insert(0, _ROOT)
    from figure_data import analytic_conic, gated_boundary        # noqa: E402

    # Field computed by experiments/make_field2d.py at the paper's own ray
    # settings (ss = linspace(0.02, 3.0, res), L = 160, F = 6, S = 32).
    src = os.path.join(_ROOT, "e2_out", "field2d_BA16.npz")
    z = np.load(src)
    g, se, lin = z["g"], z["se"], z["lin"]
    ss, sn, mu = z["ss"], z["sn"], float(z["mu"])
    con = analytic_conic(ss, sn, mu)                     # analytic C_lin
    print(f"  figF: {str(z['graph'])} mu_max={mu:.4f} res={len(ss)} S={int(z['S'])}")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.5))
    v = float(np.nanpercentile(np.abs(g), 98))
    im = ax.pcolormesh(sn, ss, g, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("$\\chi^{\\star}$", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    ax.contour(sn, ss, con, levels=[0.0], colors="black", linewidths=1.1,
               linestyles="--")
    ax.contour(sn, ss, lin, levels=[0.0], colors="#444444", linewidths=1.0,
               linestyles=":")
    ax.contour(sn, ss, g, levels=[0.0], colors="#1b7837", linewidths=1.6)
    ax.plot([], [], "k--", lw=1.1, label="$\\mathcal{C}_{\\rm lin}$ (analytic)")
    ax.plot([], [], ":", color="#444444", lw=1.0, label="linear control, width $F$")
    ax.plot([], [], "-", color="#1b7837", lw=1.6, label="measured $\\tanh$")
    ax.set_xlabel("$\\sigma_{\\rm n}$"); ax.set_ylabel("$\\sigma_{\\rm s}$")
    ax.set_title("the measured boundary sits far outside", fontsize=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6)

    # Mark the ray the paper actually measures on.
    ray = 1.0 / (2.0 * mu)
    j = int(np.argmin(np.abs(sn - ray)))
    ax.axvline(sn[j], color="#333333", lw=0.8, alpha=0.7)
    ax.annotate("graph-active ray", xy=(sn[j], ss[-1]), xytext=(3, -8),
                textcoords="offset points", fontsize=6, rotation=90,
                va="top", color="#333333")

    # RIGHT PANEL. The honest object is a BAND, not a point. Along this ray the
    # field is significantly negative up to 1.278 and significantly positive from
    # 1.413, and oscillates within its own error bar in between -- five sign
    # changes on a 200-point grid, one on the 240-point grid used elsewhere. So
    # "the first crossing" is grid-dependent by ~15% while the TRANSITION is not.
    # Plotting a single crossing here would claim a precision the data lacks;
    # plotting the band shows the displacement is large and robust regardless.
    col, sec = g[:, j], se[:, j]
    clin = float(np.sqrt(1.0 - 0.25))
    neg = np.where(col < -sec)[0]
    pos = np.where(col > sec)[0]
    lo_b, hi_b = float(ss[neg[-1]]), float(ss[pos[0]])

    ax2.axvspan(lo_b, hi_b, color="#1b7837", alpha=0.16, lw=0)
    ax2.fill_between(ss, col - sec, col + sec, color="#4575b4", alpha=0.25, lw=0)
    ax2.plot(ss, col, "-", color="#22548f", lw=1.2)
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.axvline(clin, color="black", ls="--", lw=1.1)
    ax2.annotate("$\\mathcal{C}_{\\rm lin}$", xy=(clin, 0), xytext=(-16, 12),
                 textcoords="offset points", fontsize=6.5)
    ax2.annotate(f"transition band\n{lo_b:.2f}--{hi_b:.2f}\n"
                 f"(+{100*(lo_b/clin-1):.0f}\\% to +{100*(hi_b/clin-1):.0f}\\%)",
                 xy=(0.5 * (lo_b + hi_b), 0), xytext=(10, -30),
                 textcoords="offset points", fontsize=6, color="#14532b")
    ax2.set_xlim(ss[0], min(ss[-1], 2.2))
    ax2.set_xlabel("$\\sigma_{\\rm s}$ along the ray")
    ax2.set_ylabel("$\\chi^{\\star}$")
    ax2.set_title("the transition is a band, and it is far out", fontsize=8)

    p = os.path.join(OUT, "figF_heatmap.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)
    raw = gated_boundary(g, se, 0.0)
    gat = gated_boundary(g, se, 1.0)
    print(f"  2-D level set: ungated {int(raw.sum())} px -> resolved "
          f"{int(gat.sum())} px ({100*(1-gat.sum()/max(raw.sum(),1)):.1f}% removed)")
    print(f"  ray transition band {lo_b:.4f}-{hi_b:.4f} vs C_lin {clin:.4f} "
          f"(+{100*(lo_b/clin-1):.1f}% to +{100*(hi_b/clin-1):.1f}%)")


def figF_multi(graphs=("MUTAG-1", "repo-middle", "BA-n16", "IMDB-BINARY-1")):
    """R10: is the 2-D geometry general, or was it BA-n16?

    Four graphs spanning mu_max, identical axes and identical overlays. Fields from
    experiments/make_field2d.py at the paper's own ray settings.

    Each panel reports the TRANSITION BAND, not a first crossing. Measured on all
    four, the first sign change is grid-dependent -- IMDB-BINARY-1 reads +108.9%
    on this 200-point grid against G1's +91.6% on 240 points -- because the field
    oscillates inside its own error bar near the boundary. The band (last
    significantly-negative to first significantly-positive sigma_s) is stable and
    is what the data supports.
    """
    # analytic_conic inlined (it is one line) so this does not depend on
    # sweeps being on sys.path.
    def analytic_conic(ss, sn, mu):
        SS, SN = np.meshgrid(ss, sn, indexing="ij")
        return SS ** 2 + mu ** 2 * SN ** 2 - 1.0

    show = {"repo-close": "pair-close", "repo-middle": "pair-mid", "repo-far": "pair-far"}
    fw6 = fw_linear(6)
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.3))
    bands = []
    mesh = None
    for ax, name in zip(axes.ravel(), graphs):
        z = np.load(os.path.join(_ROOT, "e2_out", f"field2d_{name}.npz"))
        g, se, ss, sn, mu = z["g"], z["se"], z["ss"], z["sn"], float(z["mu"])
        con = analytic_conic(ss, sn, mu)
        v = float(np.nanpercentile(np.abs(g), 98))
        mesh = ax.pcolormesh(sn, ss, g, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
        ax.contour(sn, ss, con, levels=[0.0], colors="black", linewidths=1.0,
                   linestyles="--")
        ax.contour(sn, ss, g, levels=[0.0], colors="#1b7837", linewidths=1.3)
        j = int(np.argmin(np.abs(sn - 0.5 / mu)))
        col, sec = g[:, j], se[:, j]
        neg, pos = np.where(col < -sec)[0], np.where(col > sec)[0]
        lo_b, hi_b = float(ss[neg[-1]]), float(ss[pos[0]])
        bands.append((name, mu, lo_b, hi_b))
        ax.axhspan(lo_b, hi_b, color="#1b7837", alpha=0.14, lw=0)
        # the graph-active ray, so the band has an anchor
        ax.axvline(0.5 / mu, color="#444444", lw=0.7, ls=":")
        # Percentages over the finite-width boundary 0.9729, the paper's baseline
        # (review fix 2026-09-13: these were over the raw 0.8660).
        ax.set_title(f"{show.get(name, name)}  $\\mu_{{\\max}}={mu:.2f}$   "
                     f"$+{100*(lo_b/fw6-1):.0f}$ to $+{100*(hi_b/fw6-1):.0f}\\%$",
                     fontsize=7)
        ax.set_ylim(ss[0], min(ss[-1], 2.6))
        ax.tick_params(labelsize=6)
    for ax in axes[1]:
        ax.set_xlabel("$\\sigma_{\\rm n}$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$\\sigma_{\\rm s}$")
    axes[0, 0].plot([], [], "k--", lw=1.0, label="$\\mathcal{C}_{\\rm lin}$")
    axes[0, 0].plot([], [], "-", color="#1b7837", lw=1.3, label="measured")
    axes[0, 0].plot([], [], ":", color="#444444", lw=0.7, label="graph-active ray")
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=6)
    fig.tight_layout()
    cb = fig.colorbar(mesh, ax=axes, shrink=0.6, pad=0.02,
                      ticks=[])
    cb.set_label("$\\chi^\\star$  (blue $<0$ ordered, red $>0$ chaotic)", fontsize=6.5)
    p = os.path.join(OUT, "figF_multi.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)
    for n, mu, lo, hi in bands:
        print(f"  {n:<16} mu={mu:6.3f}  band {lo:.3f}-{hi:.3f}  "
              f"fw +{100*(lo/fw6-1):.0f}% to +{100*(hi/fw6-1):.0f}%   "
              f"raw +{100*(lo/0.8660-1):.0f}% to +{100*(hi/0.8660-1):.0f}%")


def figG_alignment():
    """R6: does the state-tangent alignment predict the certificate slack?

    It does -- which is not what I expected. The alignment spans only ~11% across
    the 17-graph zoo, so I predicted a null; on the certificate's own 40-graph
    corpus it spans 35% and the relationship resolves strongly.
    """
    al = json.load(open(os.path.join(_ROOT, "theory_out",
                                     "state_tangent_alignment_e8.json")))
    ce = json.load(open(os.path.join(_ROOT, "theory_out",
                                     "quenched_bound_certificate.json")))
    st = json.load(open(os.path.join(_ROOT, "theory_out",
                                     "alignment_vs_slack.json")))
    A = {r["graph"]: r for r in al["rows"]}
    per = defaultdict(list)
    mus = {}
    for c in ce["rows"]:
        if c["graph"] in A:
            per[c["graph"]].append(c["slack"])
            mus[c["graph"]] = c["mu_max"]
    g = sorted(per)
    x = np.array([A[k]["mean"] for k in g])
    y = np.array([np.mean(per[k]) for k in g])
    mu = np.array([mus[k] for k in g])

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    sc = ax.scatter(x, y, c=np.log10(mu), cmap="viridis", s=18, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("$\\log_{10}\\mu_{\\max}$", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, np.polyval(b, xs), "-", color="#b2182b", lw=1.3)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xlabel("state–tangent alignment")
    ax.set_ylabel("slack (numerical check)")
    ax.set_title("the obstruction is also a predictor", fontsize=8)
    ax.annotate(f"$r = {st['r_graph']:+.2f}$  "
                f"$[{st['ci_graph'][0]:+.2f}, {st['ci_graph'][1]:+.2f}]$\n"
                f"partial $r = {st['r_partial']:+.2f}$ given $\\mu_{{\\max}}$",
                xy=(0.03, 0.06), xycoords="axes fraction", fontsize=6.5)
    p = os.path.join(OUT, "figG_alignment.pdf")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)
    print(f"  n={len(g)} graphs, alignment [{x.min():.4f},{x.max():.4f}], "
          f"r={st['r_graph']:+.3f}, partial={st['r_partial']:+.3f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figD_width()
    figE_forest()
    figF_multi()          # not figF_heatmap: that one is superseded, see module docstring
    figG_alignment()
    print("done")
