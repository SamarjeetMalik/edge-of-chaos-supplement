#!/usr/bin/env python3
"""E-c post hoc (2026-09-24): the ReLU F = 16 gap from the exact value. The exact law says every layer's tangent growth is i.i.d. (g/F) chi^2_N,
N ~ Bin(F, 1/2), whatever the state and alignment, so a Benettin average has no transient and the pooled root is unbiased.
This reruns the F = 16 MLP (sigma_n = 1/4, sigma_b = 0, L = 640, second-half average, as in ec_relu.py) with 1024 fields in numpy,
compares the field with the exact 2chi pointwise, and measures the spread of 64-field pooled roots (E-c's size) across disjoint
batches. Exploratory. Usage (from the repo root): python experiments/ec_relu16_posthoc.py
"""
import sys, math, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ec_relu as EC
from multiprocessing import Pool
from scipy.special import digamma, gammaln
F = 16; base = math.sqrt(1.75); DISP = np.linspace(9.0, 12.5, 15); ss = (1 + DISP / 100) * base; gs = ss ** 2 + 0.25
N = np.arange(1, F + 1); lp = gammaln(F + 1) - gammaln(N + 1) - gammaln(F - N + 1) - F * math.log(2); p = np.exp(lp); p /= p.sum()
exact = 0.5 * (np.log(gs) + float((p * (digamma(N / 2) + math.log(2))).sum()) - math.log(F))
def field(seed, L=640):
    rng = np.random.default_rng(seed); h = np.ones((len(gs), F)); v = rng.standard_normal((len(gs), F)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    acc = np.zeros(len(gs)); dead = False
    for l in range(L):
        Ws = rng.standard_normal((F, F)) / 4; Wn = rng.standard_normal((F, F)) / 4
        M = ss[:, None, None] * Ws + 0.5 * Wn
        z = np.einsum("gi,gij->gj", h, M); u = np.einsum("gi,gij->gj", v, M)
        h = np.maximum(z, 0); v = (z > 0) * u; nv = np.linalg.norm(v, axis=1)
        if (nv == 0).any(): return None
        v /= nv[:, None]
        if l >= L // 2: acc += np.log(nv)
    return acc / (L - L // 2)
def cross(m):
    i = np.where(np.diff(np.sign(m)) != 0)[0]
    if not i.size: return float("nan")
    i = i[0]; return float(DISP[i] - m[i] * (DISP[i + 1] - DISP[i]) / (m[i + 1] - m[i]))
if __name__ == "__main__":
    with Pool(96) as P: R = [r for r in P.map(field, range(100000, 100000 + 1024)) if r is not None]
    R = np.array(R); m = R.mean(0); se = R.std(0, ddof=1) / math.sqrt(len(R))
    print(f"{len(R)} surviving fields; exact root {EC.disp(EC.gx_relu(F)):.3f}%  (exact chi crosses at {cross(exact):.3f}%)")
    print("disp   net chi      exact chi    z")
    for j in range(0, 15, 2): print(f"{DISP[j]:5.2f}  {m[j]:+.5f}±{se[j]:.5f}  {exact[j]:+.5f}  {(m[j]-exact[j])/se[j]:+.1f}")
    rng = np.random.default_rng(1); b = [cross(R[rng.integers(0, len(R), len(R))].mean(0)) for _ in range(2000)]
    print(f"pooled network root {cross(m):.3f}% [{np.nanpercentile(b,2.5):.3f}, {np.nanpercentile(b,97.5):.3f}]")
    # the E-c protocol: 64 fields in 8 groups, bootstrap over groups, repeated to see its spread
    roots = [cross(R[k*64:(k+1)*64].mean(0)) for k in range(len(R)//64)]
    print("E-c-sized (64-field) pooled roots across disjoint batches:", " ".join(f"{r:.2f}" for r in roots), f"  sd {np.nanstd(roots):.3f}")
