#!/usr/bin/env python3
"""Numerical test of the predicted form of the alignment tail (2026-09-16, review round 6).

Hypothesis (A) of Theorem thm:window asks E_pi[q 1{rho^2 >= 1/2}] = o(1/F). The proof route works in
u = 1 - rho^2, where the corner rho^2 = 1 is REPELLING: one step gives E[log(u'/u)] ~ 2 lambda(q) + 1/F > 0
with Var(log(u'/u)) ~ c/F, so log u is a random walk with upward drift mu ~ F^{-1/2} and step variance
~1/F, confined to log u <= 0. Its stationary tail is exponential with rate 2 mu / sigma^2 ~ sqrt(F), so
    pi(rho^2 >= 1/2) = pi(u <= 1/2)  <=  C exp(-c sqrt(F)),
which is o(F^{-k}) for every k and therefore implies (A) with room to spare.

This script measures pi(u <= 1/2) directly at small widths, where the event is observable, and fits
log pi against sqrt(F). A straight line supports the route; curvature or a much heavier tail kills it.
Chain: the (q, rho) chain of theory/reduced_chain.py at the predicted crossing of each width.

Usage: python theory/alignment_tail.py -> theory_out/alignment_tail.json
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "theory"))
from reduced_chain import step, act_fns  # noqa: E402
from mf_identity import kappa            # noqa: E402

def tail_at(F, act="tanh", steps=400000, seed=0, burn=20000):
    """Empirical pi(rho^2 >= 1/2) and F*E[q 1{rho^2>=1/2}] at the predicted crossing."""
    phi, dphi = act_fns(act)
    kp = kappa(2 if act == "tanh" else 1)
    mu = 1.0 / F + 1.0 / math.sqrt(kp * F)              # predicted crossing
    g = np.array([math.exp(mu)])
    rng = np.random.default_rng(seed)
    q = np.array([(mu - 1.0 / F) / 2.0]); rho = np.zeros(1)
    hits = 0; qhits = 0.0; n = 0; maxr2 = 0.0
    for l in range(burn + steps):
        r = step(q, rho, g, F, 0.0, rng, phi, dphi)
        q, rho = r["q"], r["rho"]
        if l >= burn:
            r2 = float(rho[0] ** 2); n += 1
            maxr2 = max(maxr2, r2)
            if r2 >= 0.5:
                hits += 1; qhits += float(q[0])
    return dict(F=F, steps=n, hits=hits, p_tail=hits / n, F_E_q_ind=F * qhits / n, max_rho2=maxr2)

def main():
    out = []
    for F in (8, 12, 16, 24, 32, 48, 64):
        r = tail_at(F)
        out.append(r)
        p = r["p_tail"]
        print(f"F={F:4d}  pi(rho^2>=1/2) = {p:.3e}" + ("" if p > 0 else f" (< {1/r['steps']:.1e}, none seen)") +
              f"   F*E[q 1] = {r['F_E_q_ind']:.2e}   max rho^2 = {r['max_rho2']:.3f}", flush=True)
    obs = [(r["F"], r["p_tail"]) for r in out if r["p_tail"] > 0]
    if len(obs) >= 3:
        x = np.sqrt([f for f, _ in obs]); y = np.log([p for _, p in obs])
        s, i = np.polyfit(x, y, 1)
        pred = i + s * np.sqrt([r["F"] for r in out])
        print(f"\nfit log pi = {i:+.2f} {s:+.3f} sqrt(F)   (route predicts a straight line, slope < 0)")
        print("  extrapolated:  " + "  ".join(f"F={r['F']}: {math.exp(v):.1e}" for r, v in zip(out, pred)))
        for F in (256, 1024):
            print(f"  extrapolated to F={F}: {math.exp(i + s*math.sqrt(F)):.1e}"
                  f"  (needed for (A): o(1/F) = o({1/F:.1e}))")
        # goodness of fit against the alternative log pi ~ -c F
        y2 = np.log([p for _, p in obs]); x2 = np.array([f for f, _ in obs])
        r_sqrtF = np.corrcoef(x, y)[0, 1] ** 2; r_F = np.corrcoef(x2, y2)[0, 1] ** 2
        print(f"  R^2 vs sqrt(F): {r_sqrtF:.4f}   R^2 vs F: {r_F:.4f}")
        json.dump(dict(rows=out, fit_intercept=float(i), fit_slope=float(s),
                       r2_sqrtF=float(r_sqrtF), r2_F=float(r_F)),
                  open(os.path.join(ROOT, "theory_out", "alignment_tail.json"), "w"), indent=1)
    print("wrote theory_out/alignment_tail.json")

if __name__ == "__main__":
    main()
