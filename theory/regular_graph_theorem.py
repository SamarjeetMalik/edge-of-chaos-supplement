#!/usr/bin/env python3
"""Numerical checks for the regular-graph / MLP theorem (2026-09-14, review round 4).

Theorem (claimed): phi odd, bounded, |phi'| <= phi'(0) = 1, phi'^2 non-increasing in |x|;
A d-regular (or n = 1), H0 node-uniform, sigma_b >= 0. Then a.s.
    chi_phi <= chi_lin(F) + 1/2 log mbar,
    chi_lin(F) = 1/2 log g + 1/2 (digamma(F/2) - log(F/2))   (exact, any symmetric A),
    mbar = long-run average of phi'(Z)^2 over layers and channels (realized).
Also checks: (i) the association inequality Cov(phi'(Z)^2, f(zeta^2)) <= 0 used in the
proof, by Monte Carlo at strong correlation; (ii) the reduction: a random 4-regular graph
with uniform input has the same forward state as the n=1 MLP with A=[[4]]; (iii) the
closed-form linear exponent against simulation on an irregular graph; (iv) how tight the
bound is, i.e. whether 1/mbar at the crossing accounts for the displacement.

Usage: python theory/regular_graph_theorem.py -> theory_out/regular_graph_theorem.json
"""
import json, math, os, sys
import numpy as np
import networkx as nx
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def gammaF(F):
    return 0.5 * (digamma(F / 2) - math.log(F / 2))

def simulate(A, ss, sn, sb, F, L, seed, act="tanh", uniform=True):
    """Instrumented tangent recursion (same algebra as verify.growth_field, one cell).
    Returns (exponent over second half, mbar over second half, max node-spread of q)."""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    H = np.ones((n, F)) if uniform else rng.standard_normal((n, F))
    v = rng.standard_normal((n, F)); v /= np.linalg.norm(v)
    logs, ms = [], []
    for l in range(L):
        Ws = rng.standard_normal((F, F)) / math.sqrt(F); Wn = rng.standard_normal((F, F)) / math.sqrt(F)
        b = rng.standard_normal((1, F))
        Z = ss * H @ Ws + sn * (A @ H) @ Wn + sb * b
        if act == "tanh":
            H = np.tanh(Z); dp = 1 - H ** 2
        elif act == "linear":
            H = Z; dp = np.ones_like(Z)
        else:
            raise ValueError(act)
        v = dp * (ss * v @ Ws + sn * (A @ v) @ Wn)
        nr = np.linalg.norm(v); v /= nr
        if l >= L // 2:
            logs.append(math.log(nr)); ms.append(float((dp ** 2).mean()))
    return float(np.mean(logs)), float(np.mean(ms))

def main():
    res = {}
    # (i) association inequality
    rng = np.random.default_rng(1)
    rows = []
    for rho in (0.0, 0.5, 0.9, 0.99):
        for q in (0.1, 1.0, 4.0):
            for F in (2, 6, 32):
                N = 400000
                z1 = rng.standard_normal(N); z2 = rho * z1 + math.sqrt(1 - rho ** 2) * rng.standard_normal(N)
                Z = math.sqrt(q) * z1; zeta = z2
                R = rng.chisquare(F - 1, N) if F > 1 else np.zeros(N)
                c = (1 / np.cosh(Z)) ** 4
                t = zeta ** 2; w = F * t / (t + R)
                lhs = float((c * w).mean()); rhs = float(c.mean())
                se = float((c * w).std() / math.sqrt(N))
                rows.append(dict(rho=rho, q=q, F=F, lhs=lhs, rhs=rhs, diff=lhs - rhs, se=se))
    res["association"] = rows
    worst = max(rows, key=lambda r: (r["diff"]) / max(r["se"], 1e-12))
    print(f"(i) association: max (lhs-rhs)/se = {worst['diff']/worst['se']:+.2f}  at {worst}")

    # (ii)+(iv) MLP and random regular graph: theorem slack, tightness
    rr = nx.to_numpy_array(nx.random_regular_graph(4, 32, seed=7))
    cases = []
    for gname, A in (("mlp", np.array([[4.0]])), ("rr4-n32", rr)):
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        for F in (6, 32, 256):
            for g in (1.2, 1.6, 2.5, 5.0):
                for sb in (0.0, 0.3):
                    ss = math.sqrt(g - 0.25); sn = 0.5 / mu
                    chis, ms = [], []
                    for sd in range(16):
                        c, m = simulate(A, ss, sn, sb, F, 1200 if F <= 32 else 600, sd)
                        chis.append(c); ms.append(m)
                    chi = float(np.mean(chis)); mb = float(np.mean(ms))
                    bound = 0.5 * math.log(g) + gammaF(F) + 0.5 * math.log(mb)
                    se = float(np.std(chis, ddof=1) / 4)
                    cases.append(dict(graph=gname, F=F, g=g, sb=sb, chi=chi, se=se, mbar=mb, bound=bound,
                                      slack=chi - bound))
                    print(f"(iv) {gname:8s} F={F:4d} g={g:.1f} sb={sb:.1f}  chi={chi:+.4f}+-{se:.4f}  "
                          f"bound={bound:+.4f}  slack={chi-bound:+.4f}  mbar={mb:.4f}", flush=True)
    res["theorem"] = cases
    print("    max slack/se:", max((c["slack"] / max(c["se"], 1e-9)) for c in cases))

    # (iii) exact linear exponent on irregular graphs
    lin = []
    G = {x["graph"]: x for x in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    for name in ("ba-n48-m1", "star-n16", "bintree-n63"):
        A = nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode())); mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        for F in (4, 16):
            ss = 1.1; sn = 0.5 / mu; g = ss ** 2 + 0.25
            vals = [simulate(A, ss, sn, 0.0, F, 3000, sd, act="linear", uniform=False)[0] for sd in range(8)]
            pred = 0.5 * math.log(g) + gammaF(F)
            lin.append(dict(graph=name, F=F, sim=float(np.mean(vals)), se=float(np.std(vals, ddof=1) / math.sqrt(8)), exact=pred))
            print(f"(iii) {name:12s} F={F:3d} simulated {np.mean(vals):+.5f}+-{np.std(vals,ddof=1)/math.sqrt(8):.5f}  exact {pred:+.5f}", flush=True)
    res["linear_exact"] = lin
    p = os.path.join(ROOT, "theory_out", "regular_graph_theorem.json"); json.dump(res, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
