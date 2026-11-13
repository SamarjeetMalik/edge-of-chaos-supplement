#!/usr/bin/env python3
"""E1b step 2a (EXPLORATORY, 2026-09-19): log-normal-sum model of the C_q batch-gradient slope.
Model: per input b, X_b(n) = log||delta_b||^2 at distance n from the output is Gaussian with mean -mu*n and
variance v*n, independent across b; the batch profile is 1/2 log sum_b exp(X_b), fitted over layers >= L/8.
  parameter-free: mu = 0 (chi* = 0), v = psi'(F/2) = Var log(chi^2_F/F)   ->  0.021 / 0.010 / 0.005
  with the measured typical drift                                         ->  0.019 / 0.007 / 0.003
  measured (e1b_decompose / e1b_step2_measure)                            ->  0.031 / 0.005 / 0.0015
VERDICT ON THE MODEL: the mechanism is right (order of magnitude, and it fits once fed the network's measured
moments: 0.022 / 0.0055 / 0.0017), but from theory alone it misses by 1.5-3.5x with the wrong F-scaling. The
missing ingredient: inputs share weights, so per-layer increments correlate at +0.51..+0.59 across inputs,
and the nonlinearity inflates the single-trajectory variance. Step 2b: a two-replica chain."""
import numpy as np
from scipy.special import polygamma
rng = np.random.default_rng(0); B = 128
MEAS = {16: 0.0307, 32: 0.0050, 64: 0.0015}
DRIFT = {16: (-10.42 + 11.5) / 255, 32: (-10.2 + 13.96) / 511, 64: (-10.09 + 14.28) / 1023}

def pred(F, L, mu, v, reps=400):
    n = np.arange(L)[::-1]; out = []
    for _ in range(reps):
        Z = (-mu * n)[:, None] + np.sqrt(v * n)[:, None] * rng.standard_normal((L, B))
        h = 0.5 * np.log(np.exp(Z).sum(1))
        out.append(-np.polyfit(np.arange(L)[L // 8:], h[L // 8:], 1)[0])
    return float(np.mean(out))

for F in (16, 32, 64):
    v = float(polygamma(1, F / 2))
    print(f"F={F:3d}  parameter-free {pred(F, 16 * F, 0.0, v):.4f}   with drift {pred(F, 16 * F, DRIFT[F], v):.4f}   measured {MEAS[F]:.4f}")
