#!/usr/bin/env python3
"""Diagnostic (2026-09-16, exploratory): is the bipartite 'magnitude refutation' an estimator effect?

The pre-registered v3 comparison put the measured network value (C-hat at L = 2560, first sign change on
a grid) against the chain's TRUE crossing C_q = 0.92% at F = 512. Those are different objects. For the
standard branch C-hat sits BELOW C_q; for a bipartite graph chi is flat near the crossing (the -1/F
alignment cost is absent), so the first-sign-change estimator should be biased the other way. This runs
the chain through the paper's own estimator so that like is compared with like.

Two tangent blocks share the state: +d (correlation with the state as in the MLP) and -d (correlation
contracted by beta = (sigma_s^2 - sigma_n^2 d^2)/g = (g - 1/2)/g on the graph-active ray). The estimator
sees the total tangent norm |v|^2 = t_+ + t_-, exactly as the network's does, and is otherwise identical:
H0 = ones, random unit tangent, second-half log-norm mean, S fields per group, interpolated first sign
change on the same grid, same 32 seed groups.

Result: under the matched (shared-draw) protocol the chain contains the measured values in BOTH classes,
while the same underlying chain moves from 1.71% to 4.00% (non-bipartite) purely by changing how noise is
correlated across grid points. The v3 quantitative rule therefore compared incommensurable objects
(C-hat against C_q), and its verdict does not bear on the chain's magnitude.

THIS IS A DIAGNOSTIC, NOT A RE-TEST, and it was written after seeing the v3 result. The v3 verdicts stand
as recorded; this says how to read them.
Usage: python theory/bipartite_estimator.py [--F 512] [--L 2560] [--S 4] [--groups 32]
"""
import argparse, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "theory"))
import finite_width as FWL  # noqa: E402

EXTRA = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89] + EXTRA

def field_two_block(ss, F, L, seed, bipartite=True, crn=False):
    """chi-hat per grid point for one field, tracking the +d and -d tangent blocks on a shared state."""
    rng = np.random.default_rng(seed)
    nc = ss.size
    g = ss ** 2 + 0.25
    beta = (g - 0.5) / g if bipartite else np.ones(nc)     # -d block's correlation with the state
    q = g.copy()                                            # H0 = ones -> |y|^2/F = 1
    v0 = rng.standard_normal((2, nc, F))
    cos = v0.sum(2) / (math.sqrt(F) * np.linalg.norm(v0, axis=2))
    rho_p = np.sqrt(g / q) * cos[0]; rho_m = beta * np.sqrt(g / q) * cos[1]
    tp = np.full(nc, 0.5); tm = np.full(nc, 0.5)            # equal initial share in the two blocks
    acc = np.zeros(nc)
    for l in range(L):
        if crn:                                            # share draws across grid points, as the network shares weights
            x = np.broadcast_to(rng.standard_normal(F), (nc, F))
            ep = np.broadcast_to(rng.standard_normal(F), (nc, F)); em = np.broadcast_to(rng.standard_normal(F), (nc, F))
        else:
            x = rng.standard_normal((nc, F))
            ep = rng.standard_normal((nc, F)); em = rng.standard_normal((nc, F))
        zp = rho_p[:, None] * x + np.sqrt(np.clip(1 - rho_p ** 2, 0, 1))[:, None] * ep
        zm = rho_m[:, None] * x + np.sqrt(np.clip(1 - rho_m ** 2, 0, 1))[:, None] * em
        z = np.sqrt(q)[:, None] * x
        ph = np.tanh(z); dp = 1.0 - ph * ph
        A = (ph * ph).sum(1)
        Bp = (dp * dp * zp * zp).sum(1); Bm = (dp * dp * zm * zm).sum(1)
        Cp = (ph * dp * zp).sum(1);      Cm = (ph * dp * zm).sum(1)
        tp_new = tp * g * Bp / F; tm_new = tm * g * Bm / F
        tot = tp_new + tm_new
        if l >= L // 2:
            acc += 0.5 * np.log(tot / (tp + tm))
        tp, tm = tp_new / tot, tm_new / tot                  # renormalize, as the network's estimator does
        q = g * A / F
        rho_p = np.clip(Cp / np.sqrt(Bp * A), -1, 1)
        rho_m = beta * np.clip(Cm / np.sqrt(Bm * A), -1, 1)
    return acc / (L - L // 2)

def first_cross(ss, y):
    s = np.sign(y); i = np.where(np.diff(s) != 0)[0]
    if i.size == 0:
        return float("nan")
    i = i[0]
    return float(ss[i] - y[i] * (ss[i + 1] - ss[i]) / (y[i + 1] - y[i]))

def boot(v, n=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    m = v[np.random.default_rng(seed).integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--F", type=int, default=512); ap.add_argument("--L", type=int, default=2560)
    ap.add_argument("--S", type=int, default=4); ap.add_argument("--groups", type=int, default=16)
    a = ap.parse_args()
    base = FWL.ray_boundary(a.F); ss = np.linspace(0.98 * base, 1.15 * base, 48)
    out = {"F": a.F, "L": a.L, "S": a.S, "groups": a.groups, "cells": {}}
    for crn, tag in ((False, "independent_draws"), (True, "shared_draws_as_network")):
        for bip in (True, False):
            per = [first_cross(ss, np.mean([field_two_block(ss, a.F, a.L, b * 7919 + r, bipartite=bip, crn=crn)
                                            for r in range(a.S)], axis=0)) for b in SEEDS[:a.groups]]
            d = 100 * (np.array(per) / base - 1); m, lo, hi = boot(d)
            key = f"{tag}/{'bipartite' if bip else 'non_bipartite'}"
            out["cells"][key] = dict(disp_pct=m, lo=lo, hi=hi, groups=int(np.isfinite(per).sum()))
            print(f"{key:40s}: {m:5.2f}% [{lo:.2f}, {hi:.2f}]", flush=True)
    out["chain_true_Cq"] = {"bipartite": 0.92, "non_bipartite": 5.32}
    out["network_measured"] = {"Q4": [1.69, 1.10, 2.32], "C16": [1.51, 0.95, 2.13],
                               "rr4-n16": [3.92, 3.25, 4.58], "C15": [3.60, 2.98, 4.21], "mlp_L2560": 4.47}
    p_ = os.path.join(ROOT, "theory_out", "bipartite_estimator.json"); json.dump(out, open(p_, "w"), indent=1)
    print("wrote", p_)

if __name__ == "__main__":
    main()
