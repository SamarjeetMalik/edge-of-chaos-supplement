#!/usr/bin/env python3
"""Measurement (not a test): c_F(1/2) and 2F chi at x = 1/2 on the exact chain, with more seeds and longer runs than before, to resolve
the F = 256 spread (0.70 / 0.74 / 0.79 across three earlier runs). Same estimator as verify_proofs.prop_critical (reduced_chain.true_exponent).
Arms: F in {64, 256, 1024} at L = 1600F (64, 64, 32 seeds), plus F = 256 at L = 6400F (16 seeds) as a run-length check.
Output: theory_out/cf_half.json. Usage: python theory/cf_half.py [--procs 180]"""
import json, math, os, sys
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
ARMS = [(64, 1600, 64), (256, 1600, 64), (1024, 1600, 32), (256, 6400, 16)]
SEED0 = 640000


def job(a):
    import reduced_chain as RC
    F, Lm, seed = a
    mus = np.array([math.log(F / 2) - digamma(F / 2) + 0.5 / F])
    tot, al, _ = RC.true_exponent(F, "tanh", mus, Lm * F, seed, 100 * F)
    return dict(F=F, Lm=Lm, seed=seed, cF=float(F * al[0]), twoFchi=float(F * tot[0]))


if __name__ == "__main__":
    from multiprocessing import get_context
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    tasks = [(F, Lm, SEED0 + 10000 * i + k) for i, (F, Lm, n) in enumerate(ARMS) for k in range(n)]
    with get_context("fork").Pool(procs) as P:
        R = P.map(job, tasks, chunksize=1)
    json.dump(R, open(os.path.join(ROOT, "theory_out", "cf_half.json"), "w"), indent=1)
    for F, Lm, n in ARMS:
        c = np.array([r["cF"] for r in R if r["F"] == F and r["Lm"] == Lm]); t = np.array([r["twoFchi"] for r in R if r["F"] == F and r["Lm"] == Lm])
        se = c.std(ddof=1) / math.sqrt(len(c))
        print(f"F={F:5d} L={Lm}F n={len(c):3d}: c_F(1/2) = {c.mean():.4f} +- {se:.4f} (seed sd {c.std(ddof=1):.3f}, range {c.min():.3f}-{c.max():.3f}); "
              f"2F chi = {t.mean():+.4f} +- {t.std(ddof=1) / math.sqrt(len(t)):.4f}; (1 - c) log F = {(1 - c.mean()) * math.log(F):.2f}")
