#!/usr/bin/env python3
"""E-d post hoc (2026-09-24, after T3-Q4 failed its registered rule): is the Q4 miss the network or the estimator?

Q4 network (ed_reimpl.chi_graph, Benettin) vs the bipartite exact chain (reduced_chain.true_exponent, bip=True) at the same
gains, F = 256, 16 groups each, at two depths and burn-ins. Reports F*2chi per gain, network-chain z per gain, and the pooled
crossing with a bootstrap-over-groups CI (the registered jackknife is not valid for a first-sign-change functional).
Exploratory; not a registered test. -> theory_out/ed_q4_posthoc.json;  --groups N: one run, N network groups at L = 60000 on a
finer grid (0-3.5%), -> theory_out/ed_q4_posthoc_G<N>.json
"""
import sys, os, math, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "theory"))
from multiprocessing import get_context
import networkx as nx
import ed_reimpl as E
import reduced_chain as RC
F = 256
G = int(sys.argv[sys.argv.index("--groups") + 1]) if "--groups" in sys.argv else 16
BIG = "--groups" in sys.argv
base = math.sqrt(E.glin(F) - 0.25)
DISP = np.linspace(0.0, 3.5, 15) if BIG else np.linspace(0.5, 4.0, 8); ssg = (1 + DISP / 100) * base; gs = ssg ** 2 + 0.25; mus = np.log(gs)
Q4 = nx.to_numpy_array(nx.hypercube_graph(4), nodelist=sorted(nx.hypercube_graph(4).nodes()))


def net(a):
    L, burn, seed = a
    E.LBURN = burn
    return E.chi_graph((Q4, gs, F, L, 0.0, "tanh", seed)) * 2 * F


def chain(a):
    L, burn, seed = a
    return RC.true_exponent(F, "tanh", mus, L, seed, burn, bip=True)[0] * F


def cross(m):
    i = np.where(np.diff(np.sign(m)) != 0)[0]
    if not i.size:
        return float("nan")
    i = i[0]; return float(DISP[i] - m[i] * (DISP[i + 1] - DISP[i]) / (m[i + 1] - m[i]))


def summarize(A, rng):
    n = len(A); b = np.array([cross(A[rng.integers(0, n, n)].mean(0)) for _ in range(4000)])
    return dict(curve=A.mean(0).tolist(), se=(A.std(0, ddof=1) / math.sqrt(G)).tolist(), root=cross(A.mean(0)),
                ci=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))], no_cross_frac=float(np.isnan(b).mean()))


if __name__ == "__main__":
    out = {}; rng = np.random.default_rng(0)
    with get_context("fork").Pool(96) as P:
        for tag, L, burn in ((("G%d_L60k_b5000" % G, 60000, 5000),) if BIG else (("L20k_b500", 20000, 500), ("L60k_b5000", 60000, 5000))):
            A = np.array(P.map(net, [(L, burn, (20000 if BIG else 9000) + k) for k in range(G)]))
            C = np.array(P.map(chain, [(L, burn, 90 + k) for k in range(min(G, 32))]))
            out[tag] = dict(net=summarize(A, rng), chain=summarize(C, rng),
                            z=((A.mean(0) - C.mean(0)) / np.sqrt(A.var(0, ddof=1) / len(A) + C.var(0, ddof=1) / len(C))).tolist())
            for nm in ("net", "chain"):
                r = out[tag][nm]
                print(f"{tag} {nm:5s} F*2chi: " + " ".join(f"{m:+.3f}" for m in r["curve"]) + f"   root {r['root']:.2f}% [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]  no-cross {r['no_cross_frac']:.2f}", flush=True)
            print(f"{tag} z(net-chain): " + " ".join(f"{z:+.1f}" for z in out[tag]["z"]), flush=True)
    out["disp_grid"] = DISP.tolist()
    json.dump(out, open(os.path.join(ROOT, "theory_out", "ed_q4_posthoc%s.json" % ("_G%d" % G if BIG else "")), "w"), indent=1)
