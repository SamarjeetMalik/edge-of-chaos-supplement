#!/usr/bin/env python3
"""T3 (2026-09-23): does the conditional ratio step fail at states the tanh dynamics actually VISITS?
Along trajectories (sigma_s = 1.5, graph-active ray, F = 6), record (H, v) at layers 200, 210, ..., 390, and at each
evaluate the conditional E[ratio | H, v] by Monte Carlo (t3_ratio_step.check) against m_pi and m_w."""
import os, sys, json, math, numpy as np, networkx as nx
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory"))
from t3_ratio_step import check, dphi
G = json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]
F, ss = 6, 1.5
for nm in ("star-n40", "NCI1-g2", "barbell-14-20"):
    A = nx.to_numpy_array(nx.from_graph6_bytes(next(g for g in G if g["graph"] == nm)["g6"].encode()))
    n = A.shape[0]; mu = np.abs(np.linalg.eigvalsh(A)).max(); sn = 1 / (2 * mu)
    zs, dpi, dw = [], [], []
    for run in range(2):
        rr = np.random.default_rng(700 + run); H = np.ones((n, F)); v = rr.standard_normal((n, F)); v /= np.linalg.norm(v)
        for l in range(400):
            if l >= 200 and l % 10 == 0:
                r, se, mpi, mw = check(A, H, v, ss, sn, F, N=20000, seed=l + 1000 * run)
                zs.append((r - mpi) / se); dpi.append(r - mpi); dw.append(r - mw)
            Ws = rr.standard_normal((F, F)) / math.sqrt(F); Wn = rr.standard_normal((F, F)) / math.sqrt(F)
            Z = ss * H @ Ws + sn * (A @ H) @ Wn; u = ss * v @ Ws + sn * (A @ v) @ Wn
            H = np.tanh(Z); v = dphi(Z) * u; v /= np.linalg.norm(v)
    zs = np.array(zs)
    print(f"{nm:15s} {len(zs)} visited states: E[ratio|state] - m_pi  mean {np.mean(dpi):+.4f}, max {np.max(dpi):+.4f};"
          f"  states > +3 SE: {int((zs > 3).sum())}/{len(zs)}   | vs m_w: mean {np.mean(dw):+.4f}, max {np.max(dw):+.4f}", flush=True)
