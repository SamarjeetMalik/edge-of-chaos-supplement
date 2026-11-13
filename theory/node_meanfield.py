#!/usr/bin/env python3
"""Node-resolved infinite-width mean field for a message-passing network (2026-09-14).

The paper's C_ind (Proposition 3) uses a SCALAR state variance with gain g = s^2 + mu^2 n^2,
which is the exact infinite-width limit only when the state is node-uniform (regular graphs,
MLPs). For an irregular graph the F -> infinity limit is node-resolved:
  pre-activation covariance  Sigma = s^2 K + n^2 A K A      (n x n)
  state covariance           K'_ij = E[phi(z_i) phi(z_j)],  (z_i, z_j) ~ N(0, Sigma_{ij block})
  tangent covariance map     T(C)_ij = E[phi'(z_i) phi'(z_j)] * (s^2 C + n^2 A C A)_ij
(tangent uncorrelated with the state, the standard mean-field assumption). The mean-field
exponent is 1/2 log lambda_max(T) at the fixed point K*. This script finds the sigma_s where it
crosses zero on the graph-active ray and compares it with C_lin (0.8660).
Question: does node-resolved mean field ALREADY predict a displacement on irregular graphs?

Usage: python theory/node_meanfield.py -> theory_out/node_meanfield.json
"""
import json, math, os, sys
import numpy as np
import networkx as nx
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X, W = np.polynomial.hermite_e.hermegauss(40); W = W / W.sum()
X1, X2 = np.meshgrid(X, X, indexing="ij"); WW = np.outer(W, W)

def pair_expect(S, f, g):
    """E[f(z_i) g(z_j)] for all i, j with (z_i, z_j) ~ N(0, [[S_ii, S_ij],[S_ij, S_jj]])."""
    n = S.shape[0]; d = np.sqrt(np.clip(np.diag(S), 1e-300, None))
    R = np.clip(S / np.outer(d, d), -1, 1)
    out = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            r = R[i, j]; a = d[i] * X1; b = d[j] * (r * X1 + math.sqrt(max(1 - r * r, 0)) * X2)
            v = float((WW * f(a) * g(b)).sum()); out[i, j] = out[j, i] = v
    return out

phi = np.tanh
dphi = lambda x: 1 / np.cosh(np.clip(x, -300, 300)) ** 2

def exponent(A, ss, sn, iters=400):
    n = A.shape[0]; K = np.ones((n, n))
    for _ in range(iters):
        S = ss ** 2 * K + sn ** 2 * A @ K @ A
        K_new = pair_expect(S, phi, phi)
        if np.max(np.abs(K_new - K)) < 1e-11:
            K = K_new; break
        K = K_new
    S = ss ** 2 * K + sn ** 2 * A @ K @ A
    D = pair_expect(S, dphi, dphi)
    C = np.eye(n) / n; lam = 1.0
    for _ in range(400):
        C2 = D * (ss ** 2 * C + sn ** 2 * A @ C @ A)
        lam = np.trace(C2) / np.trace(C); C = C2 / np.trace(C2)
    return 0.5 * math.log(lam), float(np.diag(K).mean()), float(np.diag(K).std() / max(np.diag(K).mean(), 1e-12))

def main():
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    graphs = {"mlp": np.array([[2.0]]), "rr4-n16": nx.to_numpy_array(nx.random_regular_graph(4, 16, seed=7))}
    for name in ("ENZYMES-g7", "IMDB-MULTI-g5", "PTC_MR-g1", "NCI1-g2", "ba-n48-m1", "bintree-n63"):
        graphs[name] = nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode()))
    out = {}
    for name, A in graphs.items():
        mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 0.5 / mu
        f = lambda s: exponent(A, s, sn)[0]
        grid = [0.87, 0.9, 0.95, 1.0, 1.1, 1.25]
        vals = [f(s) for s in grid]
        cross = None
        for (a, fa), (b, fb) in zip(zip(grid, vals), zip(grid[1:], vals[1:])):
            if fa < 0 <= fb:
                cross = brentq(f, a, b, xtol=1e-5); break
        if cross is None and vals[0] >= 0:
            cross = brentq(f, 0.8661, 0.87, xtol=1e-6) if f(0.8661) < 0 else 0.866
        disp = 100 * (cross / math.sqrt(0.75) - 1) if cross else float("nan")
        _, kmean, kcv = exponent(A, 1.0, sn)
        out[name] = dict(n=A.shape[0], mu=mu, exponents=dict(zip(map(str, grid), vals)), crossing=cross,
                         disp_over_Clin_pct=disp, node_cv_of_state_at_sigma1=kcv)
        print(f"{name:14s} n={A.shape[0]:3d}  MF exponent at sigma_s=0.87..1.25: " + " ".join(f"{v:+.4f}" for v in vals)
              + f"   MF crossing {cross}  disp over C_lin {disp:+.2f}%  node CV of q at s=1: {kcv:.3f}", flush=True)
    p = os.path.join(ROOT, "theory_out", "node_meanfield.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
