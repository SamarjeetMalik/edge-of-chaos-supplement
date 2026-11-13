#!/usr/bin/env python3
"""Exact mean-field identity behind Proposition 3 and the double root (2026-09-14, review round 5).

With psi(x) = phi(x)/x and X ~ N(0, q), Stein's lemma E[X h(X)] = q E[h'(X)] applied to h = X psi^2 gives
        q E[phi'(X)^2] - E[phi(X)^2] = q E[X^2 psi'(X)^2]            (identity I)
so at the fixed point q* = g E phi(X)^2 + sigma_b^2,
        G(g) - 1 = g E[X^2 psi'(X)^2] - sigma_b^2 / q*               (identity II)
and at sigma_b = 0,  g - 1 = E[X^2 (1 - psi^2)] / E[X^2 psi^2].
If psi(x) = 1 - c|x|^p + o(|x|^p), then (G - 1)/(g - 1)^2 -> kappa_p = p^2 M_{2p} / (4 M_{p+2}^2),
M_s = E|xi|^s: kappa_2 = 1/3 (tanh, erf, arctan, sublinear), kappa_1 = pi/32 (softsign).

Checks: identity I on a q grid for five activations (adaptive quadrature, not Hermite, because
softsign has a kink); identity II at sigma_b in {0, 0.3}; kappa_p against the ratio as g -> 1.
Usage: python theory/mf_identity.py -> theory_out/mf_identity.json
"""
import json, math, os
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erf, gamma as Gam

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = math.sqrt(math.pi) / 2
ACT = {  # phi, phi', (c, p) with psi = 1 - c|x|^p + ...
    "tanh": (math.tanh, lambda x: 1 / math.cosh(min(abs(x), 300)) ** 2, (1 / 3, 2)),
    "erf": (lambda x: erf(S * x), lambda x: math.exp(-math.pi * x * x / 4), (math.pi / 12, 2)),
    "arctan": (math.atan, lambda x: 1 / (1 + x * x), (1 / 3, 2)),
    "sublinear": (lambda x: x * (1 + x * x) ** -0.25, lambda x: (1 + x * x) ** -1.25 * (1 + 0.5 * x * x), (1 / 4, 2)),
    "softsign": (lambda x: x / (1 + abs(x)), lambda x: 1 / (1 + abs(x)) ** 2, (1.0, 1)),
}

def M(s):
    return 2 ** (s / 2) * Gam((s + 1) / 2) / math.sqrt(math.pi)

def kappa(p):
    return p * p * M(2 * p) / (4 * M(p + 2) ** 2)

def E(f, q):
    """E f(X), X ~ N(0, q), f even: 2 * int_0^inf, integrated in the standard variable."""
    s = math.sqrt(q)
    val, _ = quad(lambda z: f(s * z) * math.exp(-z * z / 2), 0, 40, epsabs=0, epsrel=1e-13, limit=400)
    return 2 * val / math.sqrt(2 * math.pi)

def parts(act, q):
    f, df, _ = ACT[act]
    Ephi2 = E(lambda x: f(x) ** 2, q)
    m = E(lambda x: df(x) ** 2, q)
    # X^2 psi'^2 = (x phi' - phi)^2 / x^2, with its x -> 0 limit 0
    Ex2dpsi2 = E(lambda x: ((x * df(x) - f(x)) / x) ** 2 if x != 0 else 0.0, q)
    return Ephi2, m, Ex2dpsi2

def fixed_point(act, g, sb):
    f = ACT[act][0]
    Phi = lambda q: E(lambda x: f(x) ** 2, q)
    lo = max(sb * sb, 1e-14) * (1 + 1e-12) if sb > 0 else 1e-14
    hi = 1.0
    while g * Phi(hi) + sb * sb > hi:
        hi *= 2
    return brentq(lambda q: g * Phi(q) + sb * sb - q, lo, hi, xtol=1e-15, rtol=1e-14)

def main():
    out = {"identity_I": {}, "identity_II": {}, "kappa": {}}
    print("identity I: q m - E phi^2 - q E[X^2 psi'^2]  (relative)")
    for act in ACT:
        errs = []
        for q in (1e-4, 1e-2, 0.1, 1.0, 5.0, 25.0):
            Ephi2, m, J = parts(act, q)
            lhs, rhs = q * m - Ephi2, q * J
            errs.append(abs(lhs - rhs) / max(abs(lhs), 1e-300))
        out["identity_I"][act] = max(errs)
        print(f"  {act:9s} max rel err {max(errs):.1e}")
    print("identity II: G - 1 vs g E[X^2 psi'^2] - sb^2/q*")
    for act in ACT:
        rows = []
        for sb in (0.0, 0.3):
            for g in (1.2, 2.0, 4.0):
                q = fixed_point(act, g, sb)
                Ephi2, m, J = parts(act, q)
                rows.append(abs((g * m - 1) - (g * J - sb * sb / q)))
        out["identity_II"][act] = max(rows)
        print(f"  {act:9s} max abs err {max(rows):.1e}")
    print("kappa: (G-1)/(g-1)^2 as g -> 1 against kappa_p")
    for act in ACT:
        c, p = ACT[act][2]
        ratios = {}
        for eps in (1e-1, 1e-2, 1e-3, 1e-4):
            g = 1 + eps
            q = fixed_point(act, g, 0.0)
            Ephi2, m, J = parts(act, q)
            ratios[eps] = (g * J) / eps ** 2          # G - 1 via identity II (exact, no cancellation)
        out["kappa"][act] = dict(p=p, kappa_p=kappa(p), ratios={str(k): v for k, v in ratios.items()})
        print(f"  {act:9s} p={p} kappa_p={kappa(p):.5f}  ratio at g-1=1e-1..1e-4: "
              + " ".join(f"{v:.5f}" for v in ratios.values()))
    p = os.path.join(ROOT, "theory_out", "mf_identity.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
