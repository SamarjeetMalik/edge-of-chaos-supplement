#!/usr/bin/env python3
"""Adversarial search for violations of Conjecture 1 on irregular graphs (2026-09-14).

Conjecture 1: chi_phi <= chi_lin(F) + 1/2 log mbar, with chi_lin(F) now EXACT
(1/2 log g + 1/2(digamma(F/2) - log(F/2)), proved for every symmetric A) and mbar the realized
node- and channel-averaged phi'(Z)^2. Proved for n = 1 and regular graphs with uniform input;
this probes where it is not proved: hub-dominated and heterogeneous graphs, very small F
(where the finite-width penalty is largest), gains from near-critical to deep chaos, tanh and
softsign. A violation = slack > +3 SE over 16 seeds.

Usage: python theory/conjecture_adversarial.py -> theory_out/conjecture_adversarial.json
"""
import json, math, os, sys
import numpy as np
import networkx as nx
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory"))

def sim(A, ss, sn, F, L, seed, act):
    rng = np.random.default_rng(seed); n = A.shape[0]
    H = np.ones((n, F)); v = rng.standard_normal((n, F)); v /= np.linalg.norm(v)
    logs, ms = [], []
    for l in range(L):
        Ws = rng.standard_normal((F, F)) / math.sqrt(F); Wn = rng.standard_normal((F, F)) / math.sqrt(F)
        Z = ss * H @ Ws + sn * (A @ H) @ Wn
        if act == "tanh":
            H = np.tanh(Z); dp = 1 - H ** 2
        else:
            H = Z / (1 + np.abs(Z)); dp = 1 / (1 + np.abs(Z)) ** 2
        v = dp * (ss * v @ Ws + sn * (A @ v) @ Wn)
        nr = np.linalg.norm(v); v /= nr
        if l >= L // 2:
            logs.append(math.log(nr)); ms.append(float((dp ** 2).mean()))
    return float(np.mean(logs)), float(np.mean(ms))

def main():
    graphs = {
        "star-n16": nx.star_graph(15), "star-n64": nx.star_graph(63), "wheel-n32": nx.wheel_graph(32),
        "lollipop-8-24": nx.lollipop_graph(8, 24), "barbell-8-8": nx.barbell_graph(8, 8),
        "path-n32": nx.path_graph(32), "ba-n32-m1": nx.barabasi_albert_graph(32, 1, seed=3),
    }
    rows = []
    for gname, Gx in graphs.items():
        A = nx.to_numpy_array(Gx); mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        for F in (2, 6, 24):
            for g in (1.1, 1.5, 3.0, 8.0):
                for act in ("tanh", "softsign"):
                    ss = math.sqrt(g - 0.25); sn = 0.5 / mu
                    vals = [sim(A, ss, sn, F, 800, sd, act) for sd in range(16)]
                    chi = np.array([x[0] for x in vals]); mb = float(np.mean([x[1] for x in vals]))
                    bound = 0.5 * math.log(g) + 0.5 * (digamma(F / 2) - math.log(F / 2)) + 0.5 * math.log(mb)
                    slack = float(chi.mean() - bound); se = float(chi.std(ddof=1) / 4)
                    rows.append(dict(graph=gname, F=F, g=g, act=act, chi=float(chi.mean()), se=se, mbar=mb,
                                     bound=bound, slack=slack, z=slack / max(se, 1e-9)))
        worst = max((r for r in rows if r["graph"] == gname), key=lambda r: r["z"])
        print(f"{gname:14s} worst slack {worst['slack']:+.4f} (z={worst['z']:+.1f}) at F={worst['F']} g={worst['g']} {worst['act']}", flush=True)
    viol = [r for r in rows if r["z"] > 3]
    print("cells:", len(rows), " violations (z>3):", len(viol))
    for r in sorted(rows, key=lambda r: -r["z"])[:6]:
        print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    p = os.path.join(ROOT, "theory_out", "conjecture_adversarial.json"); json.dump(rows, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
