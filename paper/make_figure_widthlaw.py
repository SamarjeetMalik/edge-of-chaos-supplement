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

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.spines.top": False,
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
    fig, (ax, bx, rx) = plt.subplots(1, 3, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    fig2, cx = plt.subplots(figsize=(3.6, 3.3))
    # ---------------- (a) tanh, sigma_b = 0: exact C_q of the MLP against measurements
    cq = {}
    for tag in ("_table", "_t1024", "_e2pred"):
        for k, r in chain(tag).items():
            if r["act"] == "tanh" and not r.get("bipartite") and "Cq_disp_pct" in r:
                cq[r["F"]] = r["Cq_disp_pct"]
    Fq = sorted(cq)
    ax.plot(Fq, [cq[F] for F in Fq], "-", color="#b2182b", lw=1.2, label=r"$\mathcal{C}_{\rm q}$, exact chain (MLP)")
    Fs = np.geomspace(12, 2600, 60)
    ax.plot(Fs, 2 / np.sqrt(3 * Fs) * 100, ":", color="#b2182b", lw=0.9, label=r"$2/\sqrt{3F}$ (conditional)")
    d = json.load(open(os.path.join(_ROOT, "e1_out", "e1_width.json")))
    xs, ms, los, his = [], [], [], []
    for F in (16, 48, 128, 256):
        v = ([r["pooled"][0] for r in EG if r["arm"] == "corpus" and r["F"] == F] if EG else
             [100 * (r["crossing"] / FWL.ray_boundary(F) - 1) for r in d["rows"]
              if r["act"] == "tanh" and r["F"] == F and r["crossing"] == r["crossing"]])
        m, lo, hi = boot(v); xs.append(F * 1.07); ms.append(m); los.append(m - lo); his.append(hi - m)
    ax.errorbar(xs, ms, yerr=[los, his], fmt="o", color="#222222", ms=3.5, capsize=2, label="24 graphs ($L=160$)")
    deep = [r for f in ("scaling_graphs2.jsonl", "scaling_graphs3.jsonl", "scaling_graphs4.jsonl") for r in jl(f)
            if r["act"] == "tanh" and r["L"] == 640 and r["graph"] != "rr4-n16"]
    ehp = os.path.join(_ROOT, "theory_out", "eh_audit_analysis.json")
    if os.path.exists(ehp):                                   # pooled (E-h arm C)
        deep = [dict(F=int(k.split("_F")[1].split("_")[0]), disp_pct=v["pooled"]) for k, v in json.load(open(ehp))["rows"].items()
                if k.startswith("C:") and k.endswith("_L640") and "rr4" not in k]
    if deep:
        ax.plot([r["F"] * 1.12 for r in deep], [r["disp_pct"] for r in deep], "D", color="#222222", mfc="white", ms=3,
                label=r"irregular graphs ($L=640$)")
    rr = sorted([r for r in jl("scaling_mlp.jsonl") if r["act"] == "tanh" and r["L"] == 2560], key=lambda r: r["F"])
    if EG:
        rr = sorted([dict(F=r["F"], disp_pct=r["pooled"][0], lo=r["pooled"][1], hi=r["pooled"][2]) for r in EG
                     if r["arm"] == "mlp" and r["act"] == "tanh" and r["L"] == 2560], key=lambda r: r["F"])
    ax.errorbar([r["F"] * 0.9 for r in rr], [r["disp_pct"] for r in rr],
                yerr=[[r["disp_pct"] - r["lo"] for r in rr], [r["hi"] - r["disp_pct"] for r in rr]],
                fmt="^", color="#2166ac", ms=3.5, capsize=2, label="MLP ($L=2560$)")
    ax.set_title(r"(a) $\tanh$, $\sigma_{\rm b}=0$")
    ax.set_ylabel("displacement over $\\mathcal{C}_{\\rm lin}(F)$ [%]")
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
    for act, col, mk, pref, lab in (("tanh", "#b2182b", "o", 1.0, r"exact chain, $\tanh$"),
                                    ("softsign", "#762a83", "s", PREF, r"exact chain, softsign")):
        pts = sorted((F, r) for (a, F), r in conv.items() if a == act)
        if pts:
            cx.errorbar([1 / math.sqrt(F) for F, _ in pts], [pref * SQ3 * r["R_mean"] for _, r in pts],
                        yerr=[pref * SQ3 * r["R_se"] for _, r in pts], fmt=mk, color=col, ms=3.2,
                        capsize=1.5, lw=0.8, label=lab)
    for yv, col, lab in ((SQ3, "#b2182b", None), (PREF * SQ3, "#762a83", None)):
        cx.axhline(yv, ls=":", color=col, lw=0.9)
    cx.text(0.15, SQ3 + 0.05, r"$\tanh \to \sqrt{3}$", fontsize=8.5, color="#b2182b", va="bottom")
    cx.text(0.135, PREF * SQ3 - 0.06, r"softsign $\to 1.84\sqrt{3}$", fontsize=8.5, color="#762a83", va="top")
    for jl_name, col, mk in (("scaling_mlp.jsonl", "#2166ac", "^"), ("softsign_prefactor.jsonl", "#762a83", "s")):
        rr = [r for r in jl(jl_name) if r["act"] in ("tanh", "softsign") and r.get("L") == 2560
              and r.get("disp_pct") and (jl_name != "softsign_prefactor.jsonl" or r["act"] == "softsign")]
        rr = sorted(rr, key=lambda r: r["F"])
        ehp = os.path.join(_ROOT, "theory_out", "eh_audit_analysis.json")
        if jl_name == "softsign_prefactor.jsonl" and os.path.exists(ehp):      # pooled (E-h arm B)
            rr = sorted([dict(F=int(k[len("B:F"):]), disp_pct=v["pooled"])
                         for k, v in json.load(open(ehp))["rows"].items() if k.startswith("B:F")], key=lambda r: r["F"])
        if EG and jl_name == "scaling_mlp.jsonl":
            rr = sorted([dict(F=r["F"], disp_pct=r["pooled"][0]) for r in EG
                         if r["arm"] == "mlp" and r["act"] == "tanh" and r["L"] == 2560], key=lambda r: r["F"])
        if rr:
            cx.plot([1 / math.sqrt(r["F"]) for r in rr], [y_from_disp(r["F"], r["disp_pct"]) for r in rr],
                    mk, mfc="white", color=col, ms=3.2, mew=0.8, lw=0,
                    label="network, " + ("tanh" if jl_name == "scaling_mlp.jsonl" else "softsign") + " (open)")
    cx.set_title(r"convergence to the constant")
    cx.set_xlabel(r"$1/\sqrt{F}$")
    cx.set_ylabel(r"$\sqrt{F}\,(\log g_\times - \log g_{\rm lin}(F))$")
    cx.set_xlim(0, 0.26)
    cx.set_ylim(1.4, 3.55)
    from matplotlib.lines import Line2D
    cx.legend(handles=[Line2D([], [], marker="o", ls="", color="0.25", ms=4, label="exact chain (filled)"),
                       Line2D([], [], marker="s", ls="", mfc="white", color="0.25", ms=4, label="network, $L=2560$ (open)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.5,
              handlelength=1.4, columnspacing=0.8, labelspacing=0.2)
    for a_ in (ax,):
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.set_xticks([16, 64, 256, 1024]); a_.set_xticklabels([16, 64, 256, 1024])
        a_.set_yticks([0.5, 1, 2, 5, 10, 20, 50]); a_.set_yticklabels(["0.5", 1, 2, 5, 10, 20, 50])
        a_.set_xlabel("width $F$"); a_.set_ylim(0.25, 70); a_.set_xlim(12, 2600)
        a_.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.5, handlelength=1.4,
                  columnspacing=0.8, labelspacing=0.2)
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
    for sb, mk, col in ((0.0, "s", "#2166ac"), (0.3, "o", "#E69F00")):
        rr = [r for r in b["rows"] if r["sigma_b"] == sb and r["disp_pct"] > 0]
        bx.errorbar([r["F"] for r in rr], [r["disp_pct"] for r in rr],
                    yerr=[[max(r["disp_pct"] - r["lo"], 0) for r in rr], [r["hi"] - r["disp_pct"] for r in rr]],
                    fmt=mk, color=col, ms=3.2, capsize=2,
                    label=rf"$\sigma_{{\rm b}}={sb}$: $F^{{{r2(b[f'exponent_sb{sb}'])}}}$ [{r2(ci[f'sb{sb}_F>=48']['lo'])}, {r2(ci[f'sb{sb}_F>=48']['hi'])}]")
    for sb, col, expo in ((0.0, "#2166ac", -0.5), (0.3, "#E69F00", -1.0)):
        rr = [r for r in b["rows"] if r["sigma_b"] == sb and r["F"] == 48]
        c = rr[0]["disp_pct"] * 48 ** (-expo)
        F2 = np.array([16, 1400.0]); bx.plot(F2, c * F2 ** expo, ":", color=col, lw=0.8)
        bx.text(1500, c * 1500 ** expo, r"$F^{-1/2}$" if expo == -0.5 else r"$F^{-1}$", fontsize=8, color=col, va="center")
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xticks([16, 64, 256, 1024]); bx.set_xticklabels([16, 64, 256, 1024])
    bx.set_xlabel("width $F$ (MLP)"); bx.set_ylabel("over mean-field crossing [%]")
    bx.set_title(r"(b) $\sigma_{\rm b}>0$: simple root")
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.5, labelspacing=0.2)
    bx.set_xlim(12, 3000)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_figure_relu as RELU
    RELU.draw(rx, legend=False)
    rx.set_title(r"(c) ReLU: simple root")
    rx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.5, labelspacing=0.2)
    fig.tight_layout(w_pad=0.6)
    p = os.path.join(OUT, "figW_widthlaw.pdf"); fig.savefig(p); plt.close(fig); print("wrote", p)
    fig2.tight_layout()
    p = os.path.join(OUT, "figW_constant.pdf"); fig2.savefig(p); plt.close(fig2); print("wrote", p)

if __name__ == "__main__":
    main()
