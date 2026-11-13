#!/usr/bin/env python3
"""E-a (2026-09-23): first-sign-change audit of the nonzero-bias test and the softsign prefactor test.
Both are MLP tests, so the exact chain runs the paper's own estimator (theory/reduced_chain.paper_field, crn=True).
At each registered cell it compares PAPER-style (8 groups x 8 realizations, first sign change per group, group mean)
with POOLED (all 256 realizations averaged, then the sign change) and counts sign changes per group.
  bias:     sigma_b = 0.3, L = 160, grid 64 pts on [0.97, 1.9 or 1.4] x sigma_ind (as experiments/bias_scaling.py)
  softsign: sigma_b = 0,   L = 2560, grid 64 pts on [0.97, HI(F)] x C_lin(F) (as experiments/softsign_prefactor.py)
The quantity reported is the displacement in % of the grid's baseline, as in the paper."""
import os, sys, json, math, numpy as np
from multiprocessing import Pool
from functools import partial
from scipy.special import digamma
from scipy.optimize import brentq
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import reduced_chain as RC

def s_ind(sb):
    X, W = np.polynomial.hermite_e.hermegauss(301); W = W / W.sum()
    def Gb(g):
        Phi = lambda q: float((W * np.tanh(math.sqrt(q) * X) ** 2).sum())
        q = brentq(lambda q: g * Phi(q) + sb ** 2 - q, 1e-12, 50)
        return g * float((W * (1 / np.cosh(math.sqrt(q) * X)) ** 4).sum())
    return math.sqrt(brentq(lambda g: Gb(g) - 1, 1 + 1e-9, 30) - 0.25)

def base_lin(F):
    return math.sqrt(math.exp(-(digamma(F / 2) - math.log(F / 2))) - 0.25)

CASES = [("bias", F, 0.3, 160, "tanh", s_ind(0.3), (0.97, 1.9 if F <= 48 else 1.4)) for F in (48, 128, 256, 512, 1024)] + \
        [("softsign", F, 0.0, 2560, "softsign", base_lin(F), (0.97, {128: 1.45, 256: 1.35, 512: 1.3}[F])) for F in (128, 256, 512)]

def one(seed, ss, F, L, act, sb):
    return RC.paper_field(ss, F, L, 1, seed, act, sb=sb, crn=True)

def fc(ss, y):
    i = np.where(np.diff(np.sign(y)) != 0)[0]
    return [float(ss[k] - y[k] * (ss[k + 1] - ss[k]) / (y[k + 1] - y[k])) for k in i]

def main():
    out = {}
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for name, F, sb, L, act, base, (lo, hi) in CASES:
            ss = np.linspace(lo * base, hi * base, 64)
            R = np.array(pool.map(partial(one, ss=ss, F=F, L=L, act=act, sb=sb), range(256)))
            groups = [fc(ss, R[8 * k:8 * k + 8].mean(0)) for k in range(8)]
            first = np.array([g[0] for g in groups if g]); nch = [len(g) for g in groups]
            pooled = fc(ss, R.mean(0)); d = lambda x: 100 * (x / base - 1)
            row = dict(paper=float(d(first.mean())) if first.size else None,
                       paper_se=float(100 * first.std(ddof=1) / math.sqrt(first.size) / base) if first.size > 1 else None,
                       pooled=float(d(pooled[0])) if pooled else None, pooled_changes=len(pooled), group_changes=nch)
            out[f"{name}_F{F}"] = row
            print(f"{name:8s} F={F:5d}  paper-style {row['paper']:+7.3f}% +/- {row['paper_se']:.3f}   pooled S=256 "
                  f"{row['pooled'] if row['pooled'] is None else round(row['pooled'],3)}% ({len(pooled)} change(s))   per-group changes {nch}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e2_step7_bias_softsign.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
