#!/usr/bin/env python3
"""Mean-field closure prediction for the finite-width crossing (2026-09-14, review round 4).

G(g) = g * m(q*(g)), m(q) = E phi'(sqrt(q) xi)^2, q* the nontrivial fixed point of
q = g E phi(sqrt(q) xi)^2 (sigma_b = 0). Proposition 3: G(1) = 1 and G > 1 above.
Claim checked here: G'(1) = 0 (double root), G(g) - 1 ~ c_phi (g - 1)^2.
Closure prediction (NOT a theorem): the crossing sits where the mean-field tangent gain meets
the exact finite-width linear threshold,
        G(g_F) = exp(log(F/2) - digamma(F/2)) = 1 + 1/F + O(F^-2),
so g_F - 1 ~ (c_phi F)^(-1/2) and the ray displacement ~ (g_F - 1) / (2 * 3/4).
The rigorous one-sided version (MLP / regular graphs): chi_phi <= 1/2 log(g mbar) + gamma_F,
so any crossing has g * mbar(g) >= exp(-2 gamma_F).

Usage: python theory/degenerate_crossing.py -> theory_out/degenerate_crossing.json
"""
import json, math, os
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X, W = np.polynomial.hermite_e.hermegauss(301); W = W / W.sum()
ACT = {
    "tanh": (np.tanh, lambda x: 1 / np.cosh(np.clip(x, -300, 300)) ** 2),
    "erf": (lambda x: __import__("scipy.special", fromlist=["erf"]).erf(math.sqrt(math.pi) / 2 * x),
            lambda x: np.exp(-math.pi * x ** 2 / 4)),
    "arctan": (np.arctan, lambda x: 1 / (1 + x ** 2)),
    "softsign": (lambda x: x / (1 + np.abs(x)), lambda x: 1 / (1 + np.abs(x)) ** 2),
    "sublinear": (lambda x: x * (1 + x ** 2) ** -0.25, lambda x: (1 + x ** 2) ** -1.25 * (1 + 0.5 * x ** 2)),
}

def gauss_mean(h, q, act):
    """E h(sqrt(q) xi). Gauss-Hermite for smooth activations; adaptive quadrature split at the kink for softsign, whose
    |x| term makes a fixed Hermite rule converge too slowly near g = 1, where q* ~ (g - 1)^2 (fixed 2026-09-24, R-f)."""
    if act != "softsign":
        return float((W * h(math.sqrt(q) * X)).sum())
    from scipy.integrate import quad
    s = math.sqrt(q); k = lambda x: float(h(np.array([s * x]))[0]) * math.exp(-x * x / 2)
    return 2 * quad(k, 0, 40, limit=400, epsabs=1e-15, epsrel=1e-13)[0] / math.sqrt(2 * math.pi)

def G(g, act):
    f, df = ACT[act]
    Phi = lambda q: gauss_mean(lambda z: f(z) ** 2, q, act)
    if g <= 1:
        return g
    hi = 1.0
    while g * Phi(hi) > hi:
        hi *= 2
    q = brentq(lambda q: g * Phi(q) - q, 1e-12, hi)
    return g * gauss_mean(lambda z: df(z) ** 2, q, act)

def g_lin(F):
    return math.exp(math.log(F / 2) - digamma(F / 2))

def predict(F, act):
    target = g_lin(F)
    try:
        g = brentq(lambda g: G(g, act) - target, 1.0 + 1e-4, 60.0)   # softsign's q* ~ (g-1)^2 is below 1e-12 at 1 + 1e-9
    except ValueError:
        return float("nan"), float("nan")
    base = math.sqrt(target - 0.25)
    return g, 100 * (math.sqrt(g - 0.25) / base - 1)

def main():
    out = {"G": {}, "c_phi": {}, "pred": {}}
    for act in ACT:
        gs = [1.0005, 1.001, 1.005, 1.01, 1.02, 1.05, 1.1, 1.2, 1.4, 1.6, 2.0, 3.0, 5.0, 10.0]
        Gs = [G(g, act) for g in gs]
        out["G"][act] = dict(zip(map(str, gs), Gs))
        c = [(Gv - 1) / (g - 1) ** 2 for g, Gv in zip(gs, Gs)]
        out["c_phi"][act] = c[0]
        print(f"{act:9s} (G-1)/(g-1)^2 at g-1 = 5e-4..9: " + " ".join(f"{x:.3f}" for x in c)
              + f"   G(10)={Gs[-1]:.3f}")
        out["pred"][act] = {}
        for F in (4, 6, 16, 48, 128, 256, 512, 1024, 2048):
            g, d = predict(F, act)
            out["pred"][act][str(F)] = dict(g=g, disp_pct=d)
        print("          predicted ray displacement %: " + " ".join(
            f"F{F}:{out['pred'][act][str(F)]['disp_pct']:.1f}" for F in (6, 16, 48, 128, 256, 512, 1024, 2048)))
    p = os.path.join(ROOT, "theory_out", "degenerate_crossing.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
