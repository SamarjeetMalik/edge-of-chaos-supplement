#!/usr/bin/env python3
"""T-f (exploratory, 2026-09-24): is 1 the sharp constant of Proposition 6, and where exactly does the proof lose it?

Prop 5(i)'s corner term (C/F) P(u < eta) vanishes wherever E_pi rho^2 -> 0, i.e. wherever x = F nu -> infinity (E rho^2 ~ 1/(F nu)).
What remains is the layer x = F nu = Theta(1), where (F q, rho) keeps O(1) randomness and the cost should converge to a function
c(x) of x alone. This scans x at F = 256, 1024, 4096 on the exact chain (tanh, sigma_b = 0) and reports
    cost = F E_pi[4 q rho^2]   (K = K(0) = 4)   and   2F chi   (the quantity the band bound is about),
so that (a) collapse in x and (b) sup_x c(x) can be read off. Usage: python theory/tf_scaling_layer.py [--procs 96]
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import reduced_chain as RC

XS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)
FS = (256, 1024, 4096)
SEEDS = 8


def job(a):
    F, seed = a
    mus = math.log(F / 2) - digamma(F / 2) + np.array(XS) / F
    L = int(min(2.4e6, 400 * F)); burn = int(min(4e5, 40 * F))
    t, al, _ = RC.true_exponent(F, "tanh", mus, L, seed, burn)
    return F * t, F * al


def main(procs):
    with Pool(procs) as P:
        res = P.map(job, [(F, 700 + k) for F in FS for k in range(SEEDS)])
    out = {}
    print("x = F nu:      " + "  ".join(f"{x:6.2f}" for x in XS))
    for i, F in enumerate(FS):
        a = res[i * SEEDS:(i + 1) * SEEDS]; T = np.array([r[0] for r in a]); A = np.array([r[1] for r in a])
        se = lambda v: v.std(0, ddof=1) / math.sqrt(SEEDS)
        out[F] = dict(x=list(XS), F2chi=T.mean(0).tolist(), F2chi_se=se(T).tolist(), cost=A.mean(0).tolist(), cost_se=se(A).tolist())
        print(f"F={F:5d} cost   " + "  ".join(f"{m:6.3f}" for m in A.mean(0)) + f"   (max SE {se(A).max():.3f})")
        print(f"F={F:5d} 2Fchi  " + "  ".join(f"{m:+6.3f}" for m in T.mean(0)) + f"   (max SE {se(T).max():.3f})", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "tf_scaling_layer.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 24)
