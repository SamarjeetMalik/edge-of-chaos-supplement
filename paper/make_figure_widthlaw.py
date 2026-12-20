#!/usr/bin/env python3
"""Main-text width-law figure (2026-09-14): displacement vs F on log-log axes.

Left:  sigma_b = 0. 24-graph corpus (e1, tanh, F>=16), graph subset at F = 256/1024 (scaling
       study), MLP at L = 160 and L = 2560 (scaling study), zero-parameter closure prediction from
       G(g) = g_lin(F) (exact identity plus conditional chain derivation), and the F^-1/2 guide.
Right: the falsification test. MLP at sigma_b = 0 vs sigma_b = 0.3: the double root gives
       F^-1/2, the simple root at nonzero bias gives F^-1.
Exact finite-width linear baseline throughout.
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, "theory"))
import finite_width as FWL  # noqa: E402
import degenerate_crossing as dc  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = os.path.join(_HERE, "figures")

from decimal import Decimal, ROUND_HALF_UP

def r2(x):
    return str(Decimal(str(x)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def boot(v, seed=0):
    v = np.asarray(v, float); m = v[np.random.default_rng(seed).integers(0, v.size, (10000, v.size))].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def jl(name):
    p = os.path.join(_ROOT, "iclr_out", name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def chain(tag):
    p = os.path.join(_ROOT, "theory_out", f"reduced_chain_true{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else {}

def eg_rows():
    """Pooled estimates from the pre-registered E-g audit (theory_out/eg_audit_analysis.json), if present."""
    p = os.path.join(_ROOT, "theory_out", "eg_audit_analysis.json")
    return json.load(open(p))["rows"] if os.path.exists(p) else []

def main():
    EG = eg_rows()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(4.7, 3.2))
    fig2, ct = plt.subplots(figsize=(2.55, 2.27))
    fig3, cs = plt.subplots(figsize=(3.4, 2.1))
    # ---------------- (a) tanh, sigma_b = 0: exact C_q of the MLP against measurements
    cq = {}
    for tag in ("_table", "_t1024", "_e2pred"):
        for k, r in chain(tag).items():
            if r["act"] == "tanh" and not r.get("bipartite") and "Cq_disp_pct" in r:
                cq[r["F"]] = r["Cq_disp_pct"]
    Fq = sorted(cq)
    ax.plot(Fq, [cq[F] for F in Fq], "-", color="#b2182b", lw=1.2, label="exact chain (MLP)")
    Fs = np.geomspace(12, 2600, 60)
    ax.plot(Fs, 2 / np.sqrt(3 * Fs) * 100, ":", color="#b2182b", lw=0.9, label=r"$2/\sqrt{3F}$, leading order")
    d = json.load(open(os.path.join(_ROOT, "e1_out", "e1_width.json")))
    xs, ms, los, his = [], [], [], []
    for F in (16, 48, 128, 256):
        v = ([r["pooled"][0] for r in EG if r["arm"] == "corpus" and r["F"] == F] if EG else
             [100 * (r["crossing"] / FWL.ray_boundary(F) - 1) for r in d["rows"]
              if r["act"] == "tanh" and r["F"] == F and r["crossing"] == r["crossing"]])
        m, lo, hi = boot(v); xs.append(F * 1.07); ms.append(m); los.append(m - lo); his.append(hi - m)
    ax.errorbar(xs, ms, yerr=[los, his], fmt="o", color="#222222", ms=3.5, capsize=2, label="24 graphs, depth 160")
    rr = sorted([r for r in jl("scaling_mlp.jsonl") if r["act"] == "tanh" and r["L"] == 2560], key=lambda r: r["F"])
    if EG:
        rr = sorted([dict(F=r["F"], disp_pct=r["pooled"][0], lo=r["pooled"][1], hi=r["pooled"][2]) for r in EG
                     if r["arm"] == "mlp" and r["act"] == "tanh" and r["L"] == 2560], key=lambda r: r["F"])
    ax.errorbar([r["F"] * 0.9 for r in rr], [r["disp_pct"] for r in rr],
                yerr=[[r["disp_pct"] - r["lo"] for r in rr], [r["hi"] - r["disp_pct"] for r in rr]],
                fmt="^", color="#2166ac", ms=3.5, capsize=2, label="MLP, depth 2560")
    ax.set_title(r"(a) no bias: double root")
    ax.set_ylabel(r"shift in $\sigma_{\rm s}$ past linear threshold [%]")
    ax.text(170, 14, "exact chain", color="#b2182b", fontsize=7.5); ax.text(14, 8.5, r"$2/\sqrt{3F}$", color="#b2182b", fontsize=7.5)
    # ---------------- (b) critical-window convergence: y = sqrt(F)*(log g_x - log g_lin(F))
    # Chain curves descend onto their predicted asymptotes sqrt(3)*{1, 1.84}; the gap is the
    # predicted prefactor ratio sqrt(kappa_2/kappa_1) = 1.84. Network estimates (L=2560) lag
    # below by the finite-depth bias of Table 1 and approach the chain as F grows.
    from scipy.special import digamma
    PREF = math.sqrt((1 / 3) / (math.pi / 32))  # 1.8426: softsign/tanh asymptote ratio

    def g_lin(F):
        return math.exp(math.log(F / 2) - digamma(F / 2))

    def y_from_disp(F, disp_pct):
        sl = math.sqrt(g_lin(F) - 0.25)
        sx = sl * (1 + disp_pct / 100)
        return math.sqrt(F) * math.log((sx * sx + 0.25) / g_lin(F))

    SQ3 = math.sqrt(3)
    conv = {}
    for tag in ("", "_table", "_softsign", "_e2pred"):
        for k, r in chain(tag).items():
            if "R_mean" in r and not r.get("bipartite"):
                key = (r["act"], r["F"])
                if key not in conv or tag in ("", "_table"):
                    conv[key] = r
    EXACT, NET = "#b2182b", "#2166ac"
    for cx, act, pref in ((ct, "tanh", 1.0), (cs, "softsign", PREF)):
        pts = sorted((F, r) for (a, F), r in conv.items() if a == act)
        cx.errorbar([F for F, _ in pts], [pref * SQ3 * r["R_mean"] for _, r in pts],
                    yerr=[2 * pref * SQ3 * r["R_se"] for _, r in pts], fmt="o", color=EXACT, ms=3.2, capsize=1.5, lw=0.8)
        cx.axhline(pref * SQ3, ls=":", color="#222222", lw=0.9)
        ehp = os.path.join(_ROOT, "theory_out", "eh_audit_analysis.json")
        if act == "tanh":
            rr = [dict(F=r["F"], disp_pct=r["pooled"][0], lo=r["pooled"][1], hi=r["pooled"][2]) for r in EG
                  if r["arm"] == "mlp" and r["act"] == "tanh" and r["L"] == 2560]
        else:
            rr = [dict(F=int(k[len("B:F"):]), disp_pct=v["pooled"], lo=v["ci"][0], hi=v["ci"][1])
                  for k, v in json.load(open(ehp))["rows"].items() if k.startswith("B:F")]
        rr = sorted(rr, key=lambda r: r["F"])
        assert rr, act
        y = [y_from_disp(r["F"], r["disp_pct"]) for r in rr]
        cx.errorbar([r["F"] for r in rr], y,
                    yerr=[[v - y_from_disp(r["F"], r["lo"]) for v, r in zip(y, rr)],
                          [y_from_disp(r["F"], r["hi"]) - v for v, r in zip(y, rr)]],
                    fmt="^", mfc="white", color=NET, ms=3.6, mew=0.8, lw=0, elinewidth=0.7, capsize=1.5)
        cx.tick_params(labelsize=9)
        cx.set_xscale("log"); cx.set_xlim(12, 6000)
        cx.set_xticks([16, 64, 256, 1024, 4096]); cx.set_xticklabels([16, 64, 256, 1024, 4096], fontsize=8.5)
        cx.minorticks_off()
    ct.set_title(r"$\tanh$ (proved)", fontsize=9.5, pad=3)
    cs.set_title(r"softsign (not proved)", fontsize=9.5, pad=3)
    from matplotlib.lines import Line2D
    ct.text(17, SQ3 - 0.22, r"$\sqrt{3}$", fontsize=10); cs.text(17, PREF * SQ3 - 0.3, r"$1.84\sqrt{3}$", fontsize=10)
    for cx in (ct, cs):
        cx.set_xlabel(r"width $F$", fontsize=10)
        cx.set_ylabel(r"$\sqrt{F}\times$ shift in $\log g$" + "\n" + r"past $\mathcal{C}_{\mathrm{lin}}(F)$", fontsize=9.5)
        cx.legend(handles=[Line2D([], [], marker="o", ls="", color=EXACT, ms=4, label="exact chain"),
                           Line2D([], [], marker="^", ls="", mfc="white", color=NET, ms=4.5, label="full network")],
                  frameon=False, loc="upper right" if cx is ct else "lower left", fontsize=8.5, handletextpad=0.3)
    for a_ in (ax,):
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.set_xticks([16, 64, 256, 1024]); a_.set_xticklabels([16, 64, 256, 1024])
        a_.set_yticks([2, 5, 10, 20, 50]); a_.set_yticklabels([2, 5, 10, 20, 50])
        a_.set_xlabel("width $F$"); a_.set_ylim(1.5, 70); a_.set_xlim(12, 2600)
        h_, l_ = a_.get_legend_handles_labels()
        marks = [(h, l) for h, l in zip(h_, l_) if not ("chain" in l or "sqrt" in l)]
        a_.legend(*zip(*marks), frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=1, fontsize=8.5,
                  handlelength=1.4, labelspacing=0.2)
    # ---------------- (c) bias
    b = json.load(open(os.path.join(_ROOT, "iclr_out", "bias_scaling.json")))
    ci = json.load(open(os.path.join(_ROOT, "iclr_out", "bias_exponent_ci.json")))
    eh = os.path.join(_ROOT, "theory_out", "eh_audit_analysis.json")
    if os.path.exists(eh):                      # pooled values from the pre-registered E-h audit (arm A)
        E = json.load(open(eh)); rows = []
        for key, r in E["rows"].items():
            if key.startswith("A:sb"):
                sb, F = key[4:].split("_F"); rows.append(dict(sigma_b=float(sb), F=int(F), disp_pct=r["pooled"], lo=r["ci"][0], hi=r["ci"][1]))
        b = dict(rows=rows, **{f"exponent_sb{sb}": E["verdicts"][f"A_exponent_sb{sb}"][0] for sb in (0.3, 0.0)})
        ci = {f"sb{sb}_F>=48": dict(lo=E["verdicts"][f"A_exponent_sb{sb}"][1], hi=E["verdicts"][f"A_exponent_sb{sb}"][2]) for sb in (0.3, 0.0)}
    for sb, mk, col in ((0.0, "s", "#7b3294"), (0.3, "o", "#1b7837")):
        rr = [r for r in b["rows"] if r["sigma_b"] == sb and r["disp_pct"] > 0]
        bx.errorbar([r["F"] for r in rr], [r["disp_pct"] for r in rr],
                    yerr=[[max(r["disp_pct"] - r["lo"], 0) for r in rr], [r["hi"] - r["disp_pct"] for r in rr]],
                    fmt=mk, color=col, ms=3.2, capsize=2,
                    label=("no bias" if sb == 0 else "bias 0.3") + rf": fitted $F^{{{r2(b[f'exponent_sb{sb}'])}}}$")
        for r in rr:
            if r["F"] < 48:
                bx.plot([r["F"]], [r["disp_pct"]], mk, ms=3.2, color=col, mfc="white", zorder=5)
    for sb, col, expo in ((0.0, "#7b3294", -0.5), (0.3, "#1b7837", -1.0)):
        rr = [r for r in b["rows"] if r["sigma_b"] == sb and r["F"] == 48]
        c = rr[0]["disp_pct"] * 48 ** (-expo)
        F2 = np.array([16, 1400.0]); bx.plot(F2, c * F2 ** expo, ":", color=col, lw=0.8)
        bx.text(1500, c * 1500 ** expo, r"$F^{-1/2}$" if expo == -0.5 else r"$F^{-1}$", fontsize=9, color=col, va="center")
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xticks([16, 64, 256, 1024]); bx.set_xticklabels([16, 64, 256, 1024])
    bx.set_xlabel("width $F$ (MLP)"); bx.set_ylabel(r"shift in $\sigma_{\rm s}$ past mean field [%]")
    bx.set_title(r"(b) with bias: simple root")
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=1, fontsize=8, labelspacing=0.2)
    bx.set_xlim(12, 3000)
    fig.tight_layout(w_pad=1.6)
    p = os.path.join(OUT, "figW_widthlaw.pdf"); fig.savefig(p); plt.close(fig); print("wrote", p)
    fig2.tight_layout()
    fig3.tight_layout(); fig3.savefig(os.path.join(OUT, "figW_softsign.pdf")); plt.close(fig3)
    p = os.path.join(OUT, "figW_constant.pdf"); fig2.savefig(p); plt.close(fig2); print("wrote", p)

if __name__ == "__main__":
    main()
