#!/usr/bin/env python3
"""R6 (exploratory, 2026-09-25): is the chain's boundary-layer cost c_F(x) = F E_pi[4 q rho^2] non-decreasing in x near x = 1/2?
If so, Theorem 5's limits on both sides pin c_F(1/2) -> 1 by a sandwich. Common random numbers across x (reduced_chain.true_exponent),
8 seeds, F in {64, 256, 1024}, x on a fine grid around 1/2. Reports c_F(x), its seed SE, and the paired (CRN) differences between
neighbouring x with their SE.  Usage: python theory/r6_monotone.py [--procs 24]
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import reduced_chain as RC

XS = (0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0)
FS = (64, 256, 1024)
SEEDS = 8


def job(a):
    F, seed = a
    mus = math.log(F / 2) - digamma(F / 2) + np.array(XS) / F
    L = int(min(1.2e6, 800 * F)); burn = int(min(2e5, 50 * F))
    _, al, _ = RC.true_exponent(F, "tanh", mus, L, seed, burn)
    return F * al


if __name__ == "__main__":
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 24
    with Pool(procs) as P:
        res = P.map(job, [(F, 900 + k) for F in FS for k in range(SEEDS)])
    out = {}
    print("x:          " + "  ".join(f"{x:6.2f}" for x in XS))
    for i, F in enumerate(FS):
        A = np.array(res[i * SEEDS:(i + 1) * SEEDS]); m = A.mean(0); se = A.std(0, ddof=1) / math.sqrt(SEEDS)
        D = np.diff(A, axis=1); dm = D.mean(0); dse = D.std(0, ddof=1) / math.sqrt(SEEDS)
        out[F] = dict(x=list(XS), cost=m.tolist(), se=se.tolist(), diff=dm.tolist(), diff_se=dse.tolist())
        print(f"F={F:5d} c   " + "  ".join(f"{v:6.3f}" for v in m) + f"   (max SE {se.max():.3f})")
        print(f"F={F:5d} dc  " + "  ".join(f"{v:+6.3f}" for v in dm) + f"   (paired; min dc/SE {np.min(dm / np.maximum(dse, 1e-12)):+.1f})", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r6_monotone.json"), "w"), indent=1)
