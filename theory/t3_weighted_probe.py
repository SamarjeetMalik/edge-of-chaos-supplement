#!/usr/bin/env python3
"""Scoping probe for T3 (exploratory, 2026-09-23). Conjecture qad bounds the quenched exponent on irregular graphs by
    chi*_phi <= chi*_lin + 1/2 log m_bar,   m_bar = UNIFORM node average of E[phi'(Z)^2]   (the certificate's form).
The one-step gain is a weighted average of phi'^2 with weights u_ia^2/||u||^2, i.e. weighted by WHERE THE TANGENT IS.
Candidate sharper forms, with m_i = late-layer E[phi'(Z_i.)^2] at node i:
    m_tan = sum_i w_i m_i,  w_i = late-layer average tangent mass at node i (measured)
    m_per = sum_i e_i^2 m_i,  e = Perron vector of A (closed form in the graph)
Question: is each still an UPPER bound (slack <= 0), and is it tighter than the uniform one?
Same operating point and estimator as theory/certify_quenched_bound.py (sigma_s = 1.5, graph-active ray, F = 6,
L = 160, tanh), 64 realizations per graph, on the first 20 graphs of e8_out/e8_corpus.json."""
import os, sys, json, math, numpy as np, networkx as nx
from multiprocessing import Pool
from functools import partial
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory")); sys.path.insert(0, ROOT)
from certify_quenched_bound import ACTIVATIONS, SIGMA_S

def run(seed, A, sn, L, F, act):
    phi, dphi = ACTIVATIONS[act]; n = A.shape[0]; rng = np.random.default_rng(seed)
    H = np.ones((n, F)); v = rng.standard_normal((n, F)); v /= np.linalg.norm(v)
    logs = []; mi = np.zeros(n); wi = np.zeros(n); cnt = 0
    for l in range(L):
        Ws = rng.standard_normal((F, F)); Wn = rng.standard_normal((F, F)); rng.standard_normal((1, F))
        Z = (SIGMA_S / math.sqrt(F)) * H @ Ws + (sn / math.sqrt(F)) * (A @ H) @ Wn
        Tp = dphi(Z); H = phi(Z)
        u = (SIGMA_S / math.sqrt(F)) * v @ Ws + (sn / math.sqrt(F)) * (A @ v) @ Wn
        if l >= L // 2:
            mi += (Tp ** 2).mean(1); wi += (u ** 2).sum(1) / (u ** 2).sum(); cnt += 1
        v = Tp * u; nr = np.linalg.norm(v); logs.append(math.log(nr + 1e-300)); v /= nr + 1e-300
    return float(np.mean(logs[L // 2:])), mi / cnt, wi / cnt

def main():
    G = json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"][:20]
    F, L, S = 6, 160, 64
    out = []
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for g in G:
            A = nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode()))
            ev, V = np.linalg.eigh(A); k = int(np.argmax(np.abs(ev))); mu = abs(ev[k]); e = V[:, k] ** 2
            sn = 1 / (2 * mu)
            R = pool.map(partial(run, A=A, sn=sn, L=L, F=F, act="tanh"), range(S))
            Rl = pool.map(partial(run, A=A, sn=sn, L=L, F=F, act="identity"), range(S))
            chi = np.array([r[0] for r in R]); chil = np.array([r[0] for r in Rl])
            m = np.mean([r[1] for r in R], 0); w = np.mean([r[2] for r in R], 0)
            base = chi - chil                                             # paired by seed (common weights)
            sl = {k: base - 0.5 * math.log(val) for k, val in
                  (("uniform", m.mean()), ("tangent", float((w * m).sum())), ("perron", float((e * m).sum())))}
            row = dict(graph=g["graph"], n=int(A.shape[0]), deg_cv=float(A.sum(1).std() / A.sum(1).mean()))
            for k, v in sl.items():
                row[k] = (float(v.mean()), float(v.std(ddof=1) / math.sqrt(S)))
            out.append(row)
            print(f"{g['graph']:22s} n={row['n']:3d} degCV={row['deg_cv']:.2f} | slack  uniform {row['uniform'][0]:+.4f}  "
                  f"tangent {row['tangent'][0]:+.4f}  perron {row['perron'][0]:+.4f}  (SE ~{row['uniform'][1]:.4f})", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "t3_weighted_probe.json"), "w"), indent=1)
    for k in ("uniform", "tangent", "perron"):
        v = np.array([r[k][0] for r in out]); s = np.array([r[k][1] for r in out])
        print(f"{k:8s}: mean slack {v.mean():+.4f}; cells > +2SE (violations): {int((v - 2 * s > 0).sum())}/20; "
              f"cells < -2SE (certified): {int((v + 2 * s < 0).sum())}/20")

if __name__ == "__main__":
    main()
