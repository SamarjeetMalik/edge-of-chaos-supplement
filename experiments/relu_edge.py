#!/usr/bin/env python3
"""ReLU edge of chaos at finite width (EXPLORATORY measurement, not pre-registered; written 2026-09-26 for the ReLU remark).
ReLU is positively homogeneous, so the tangent map D W and the state map scale exactly with sqrt(g): 2chi(g) = log g + 2chi(1) at every
width, and the crossing is log g_x = -2chi(1) exactly. Mean field: G(g) = g E[phi'^2] = g/2, a SIMPLE root at g = 2, so the root-shift
principle predicts log g_x - log 2 = c/F + o(1/F) (an O(1/F) shift, not F^{-1/2}).
Measure: 2chi(1) = time average of log(||D W v||^2/||v||^2) for an MLP with W_ij ~ N(0, 1/F), sigma_b = 0, state and tangent renormalized
each layer (legitimate by homogeneity). F in {8,...,512}; 16 seeds x L layers after burn-in.
Usage: python experiments/relu_edge.py [--procs 64]; output theory_out/relu_edge.json"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FS, SEEDS, SEED0 = (8, 16, 32, 64, 128, 256, 512), 16, 990000


def one(a):
    F, seed = a
    rng = np.random.default_rng(seed); L = 400000 if F <= 128 else (200000 if F == 256 else 100000); burn = 2000
    h = rng.standard_normal(F); v = rng.standard_normal(F); acc = 0.0
    for l in range(burn + L):
        W = rng.standard_normal((F, F)) / math.sqrt(F)
        z = W @ h; d = z > 0
        if not d.any():
            continue
        h = np.where(d, z, 0.0); h /= np.linalg.norm(h)
        v2 = np.where(d, W @ v, 0.0); n2 = v2 @ v2
        if l >= burn:
            acc += math.log(n2)
        v = v2 / math.sqrt(n2)
    return F, seed, acc / L


if __name__ == "__main__":
    from multiprocessing import get_context
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    with get_context("fork").Pool(procs) as P:
        R = P.map(one, [(F, SEED0 + 1000 * i + k) for i, F in enumerate(FS) for k in range(SEEDS)], chunksize=1)
    out = {}
    for F in FS:
        c = np.array([r[2] for r in R if r[0] == F]); m = -c.mean(); se = c.std(ddof=1) / math.sqrt(len(c))
        out[F] = dict(log_gx=float(m), se=float(se), shift=float(m - math.log(2)), F_shift=float(F * (m - math.log(2))), F_se=float(F * se))
        print(f"F={F:4d}: log g_x = {m:.5f} +- {se:.5f};  log g_x - log 2 = {m - math.log(2):+.5f};  F*(shift) = {F*(m - math.log(2)):.3f} +- {F*se:.3f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "relu_edge.json"), "w"), indent=1)
