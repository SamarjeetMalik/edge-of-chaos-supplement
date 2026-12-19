#!/usr/bin/env python3
"""E2 step 5: does the first-sign-change estimator bias the width study behind the F^-1/2 rate?

For the MLP the exact chain implements the paper's estimator (theory/reduced_chain.paper_field, crn=True:
H0 = ones, random unit tangent, second-half log-norm average, draws shared across grid points). At the width
study's own cells (tanh, L = 2560, 64-point grid [0.97, hi] x C_lin(F)) this compares
  PAPER     8 groups of S = 8 (realizations 0..63), first sign change per group, then the group mean
  POOLED    all 256 realizations averaged, then the first sign change (checked for a single sign change)
and counts sign changes per group. PAPER - POOLED is the noise-trigger bias of the estimator, isolated from the
finite-depth bias that both share.

Output: theory_out/e2_step5_width_bias.json
"""
import os, sys, json, math, numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.special import digamma
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory"))
import reduced_chain as RC

CELLS = {128: 1.35, 256: 1.35, 512: 1.35, 1024: 1.35}          # hi of the width study's grid (lo = 0.97)
L, NPTS, N = 2560, 64, 256

def base(F):
    return math.sqrt(math.exp(-(digamma(F / 2) - math.log(F / 2))) - 0.25)

def one(seed, F):
    b = base(F); ss = np.linspace(0.97 * b, CELLS[F] * b, NPTS)
    return RC.paper_field(ss, F, L, 1, seed, "tanh", crn=True)

def fc(ss, y):
    i = np.where(np.diff(np.sign(y)) != 0)[0]
    return [float(ss[k] - y[k] * (ss[k + 1] - ss[k]) / (y[k + 1] - y[k])) for k in i]

def main():
    out = {}
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for F in CELLS:
            b = base(F); ss = np.linspace(0.97 * b, CELLS[F] * b, NPTS)
            R = np.array(pool.map(partial(one, F=F), range(N)))
            groups = [fc(ss, R[8 * k: 8 * k + 8].mean(0)) for k in range(8)]
            g_first = np.array([g[0] for g in groups if g]); g_n = [len(g) for g in groups]
            pooled = fc(ss, R.mean(0))
            disp = lambda x: 100 * (x / b - 1)
            out[F] = dict(paper=float(disp(g_first.mean())), paper_se=float(100 * g_first.std(ddof=1) / math.sqrt(len(g_first)) / b),
                          group_sign_changes=g_n, pooled=(float(disp(pooled[0])) if pooled else None),
                          pooled_sign_changes=len(pooled))
            print(f"F={F:5d}  paper-style (8x8) {out[F]['paper']:6.2f}% +/- {out[F]['paper_se']:.2f}   pooled S=256 "
                  f"{out[F]['pooled']:6.2f}% ({len(pooled)} sign change(s))   per-group sign changes {g_n}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e2_step5_width_bias.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
