#!/usr/bin/env python3
"""Schematic (2026-09-23): why root multiplicity sets the displacement. Drawn to scale at F = 64 from the paper's formulas.
(a) sigma_b = 0: mean field 2chi = x for x < 0 (linear regime) and x^2/3 for x > 0 (double root: a touch).
    Finite width: 2chi = x - 1/F below C_lin(F) (Theorem 1) and (x - 1/F)^2/3 - c(s)/F above it (Theorem 3), crossing at
    x = 1/F + sqrt(3/F). c(s) = 1 - exp(-s/0.04), s = (x - 1/F) sqrt(F), draws the narrow boundary layer in which the
    alignment cost switches on (measured by theory/window_sweep.py: 2F chi = -0.05, -0.9, -0.95 at s = 0, 0.1, 0.25).
(b) sigma_b > 0: simple root, 2chi = s (x - x0) with s = 1; finite width lowers it by a/F with a = 1.85 (Appendix app:bias),
    so the crossing moves by a/(sF).
(c) (added 2026-09-25, P3) the whole approach past C_lin(F) at F = 256: 2F chi on the exact chain (theory/phase_points.py, 32 seeds)
    against x = F nu on a log axis, with the boundary-layer limit -min(1, 2x) (Theorem 5 + Proposition 8) and the window law
    x^2/(3F) - 1 (Theorem 3)."""
import os, json, math, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
F = 64; e = 1 / F; w = math.sqrt(3 / F); C_MF, C_FW = "#6a6a6a", "#b2182b"
fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.2)); fig.subplots_adjust(wspace=0.38)
fig2, c3 = plt.subplots(figsize=(3.6, 2.4))
x = np.linspace(-0.12, 0.34, 800)
mf = np.where(x < 0, x, x ** 2 / 3)
nu = x - e; cost = 1 - np.exp(-np.clip(nu, 0, None) * math.sqrt(F) / 0.04)
fw = np.where(x < e, x - e, nu ** 2 / 3 - e * cost)
a.plot(x, mf, color=C_MF, lw=1.2, label="mean field")
a.plot(x, fw, color=C_FW, lw=1.2, label=f"finite width ($F={F}$)")
a.axhline(0, color="k", lw=0.6)
for xv, lab, dy in ((0, r"$\mathcal{C}_{\mathrm{lin}}$", 0.018), (e + w, r"$\mathcal{C}_{\mathrm{q}}$", 0.018)):
    a.axvline(xv, color="k", ls=":", lw=0.7); a.text(xv + 0.004, 0.030, lab, fontsize=8.5)
a.annotate("", xy=(e + w, -0.03), xytext=(0, -0.03), arrowprops=dict(arrowstyle="<->", lw=0.8))
a.text((e + w) / 2, -0.046, r"$\approx\sqrt{3/F}$", ha="center", fontsize=8.5)
a.set_xlim(-0.12, 0.34); a.set_ylim(-0.07, 0.045)
a.annotate("touches", xy=(0.0, 0.0), xytext=(-0.105, 0.022), fontsize=8, style="italic", arrowprops=dict(arrowstyle="->", lw=0.6))
a.set_xlabel(r"$\log g$"); a.set_ylabel(r"$2\chi^\star$")
a.set_title(r"(a) $\sigma_b = 0$: double root", fontsize=9)
x0 = 0.1; xb = np.linspace(-0.02, 0.22, 400); a_b = 1.85
b.plot(xb, xb - x0, color=C_MF, lw=1.2, label="mean field")
b.plot(xb, xb - x0 - a_b / F, color=C_FW, lw=1.2, label=f"finite width ($F={F}$)")
b.axhline(0, color="k", lw=0.6)
for xv, lab in ((x0, r"$g_{\mathrm{mf}}$"), (x0 + a_b / F, r"$\mathcal{C}_{\mathrm{q}}$")):
    b.axvline(xv, color="k", ls=":", lw=0.7)
b.text(x0 - 0.028, 0.030, r"$g_{\mathrm{mf}}$", fontsize=8.5); b.text(x0 + a_b / F + 0.004, 0.030, r"$\mathcal{C}_{\mathrm{q}}$", fontsize=8.5)
b.annotate("", xy=(x0 + a_b / F, -0.03), xytext=(x0, -0.03), arrowprops=dict(arrowstyle="<->", lw=0.8))
b.text(x0 + a_b / F + 0.012, -0.036, r"$\propto 1/F$", ha="left", fontsize=8.5)
b.set_xlim(-0.02, 0.22); b.set_ylim(-0.07, 0.045); b.set_xlabel(r"$\log g$")
b.annotate("crosses", xy=(x0, 0.0), xytext=(-0.015, 0.022), fontsize=8, style="italic", arrowprops=dict(arrowstyle="->", lw=0.6))
b.set_title(r"(b) $\sigma_b > 0$: simple root", fontsize=9)
P = json.load(open(os.path.join(os.path.dirname(HERE), "theory_out", "phase_points.json"))); F3 = P["F"]
xs = np.geomspace(0.06, 50, 600); xc = math.sqrt(3 * F3)
c3.plot(xs, -np.minimum(1, 2 * xs), color="#2166ac", lw=1.0, ls="--", label=r"layer: $-\min(1,2x)$")
c3.plot(xs, xs ** 2 / (3 * F3) - 1, color="#6a6a6a", lw=1.0, ls=":", label=r"window: $x^2/3F - 1$")
c3.errorbar(P["x"], P["mean"], yerr=2 * np.asarray(P["se"]), fmt="o", ms=2.6, color=C_FW, lw=0.8, capsize=1.2,
            label=f"exact chain ($F={F3}$)")
c3.axhline(0, color="k", lw=0.6); c3.axvline(xc, color="k", ls=":", lw=0.7)
c3.text(xc * 1.1, -0.62, r"$\mathcal{C}_{\mathrm{q}}$", fontsize=8.5)
for xv, lab in ((0.2, "layer"), (1.5, "band"), (13.0, "window")):
    c3.text(xv, 1.12, lab, fontsize=8, ha="center", style="italic")
c3.set_xscale("log"); c3.set_xlim(0.06, 50); c3.set_ylim(-1.25, 1.35)
c3.set_xlabel(r"$x = F\nu$ (past $\mathcal{C}_{\mathrm{lin}}(F)$)"); c3.set_ylabel(r"$2F\chi^\star$", labelpad=1)
c3.set_title(r"approach to $\mathcal{C}_{\mathrm{q}}$ ($F = 256$)", fontsize=9)
c3.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=False, fontsize=7.3, handlelength=1.4, labelspacing=0.25, borderaxespad=0.1)
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.13))
p = os.path.join(HERE, "figures", "figR_schematic.pdf"); fig.savefig(p); print("wrote", p)
p = os.path.join(HERE, "figures", "figR_profile.pdf"); fig2.savefig(p); print("wrote", p)
