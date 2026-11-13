#!/usr/bin/env python3
"""E1b step 2b-ii (2026-09-19): PARAMETER-FREE prediction of the C_q batch-gradient slope.

Model. At distance n from the output, per-input log||delta_b||^2 has zero drift (chi* = 0) and an across-input
variance growing at rate v per layer; the batch profile is 1/2 log sum_b exp(X_b) over B = 128 inputs, and its
slope is fitted over layers >= L/8 (the same window as the measurement). The only input is
    v = psi'(F/2) * (3 E[c^2]/E[c]^2 - 1) / 2,   c = phi'(sqrt(q*) xi)^2,
with q* the mean-field fixed point at the frozen g_x. That is the delta-method variance of the log of a weighted
chi^2 sum, which reduces to psi'(F/2) ~ 2/F in the linear limit. Nothing is fitted.

Result (32 seeds, experiments/e1b_step2b_precise.py): predicted 0.0288 / 0.0121 / 0.0056 against measured
0.0288 +/- 0.0027 / 0.0120 +/- 0.0016 / 0.0063 +/- 0.0007 at F = 16 / 32 / 64, i.e. 0.0 / 0.0 / 1.0 SE.

CAVEATS, stated with the result:
  1. The correction was tried AFTER step 2a showed a gap. It is the standard first-principles one, not a fit,
     but the order of events is a forking-paths risk. Hence the out-of-sample test proposed below.
  2. v is an IDENTIFICATION, not yet a derivation. At F = 32 one input's path has variance rate 0.141, which
     splits into an across-input part (0.073) and a common part shared by all inputs through the weights
     (0.071). The formula (0.081) matches the across-input part, which is the only part the batch slope
     depends on. Why the split is equal, and why the across-input part equals the one-step formula, is open.
"""
import json, os, math, numpy as np
from scipy.special import polygamma
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xs, ws = np.polynomial.hermite_e.hermegauss(200); ws = ws / ws.sum()

def qstar(g):
    q = 1.0
    for _ in range(20000):
        q = g * (ws * np.tanh(np.sqrt(q) * xs) ** 2).sum()
    return q

def vrate(F, g):
    c = 1 / np.cosh(np.sqrt(qstar(g)) * xs) ** 4
    return float(polygamma(1, F / 2)) * (3 * (ws * c * c).sum() / (ws * c).sum() ** 2 - 1) / 2

def slope(F, L, v, B=128, reps=600, seed=1):
    rng = np.random.default_rng(seed); n = np.arange(L)[::-1]; out = []
    for _ in range(reps):
        Z = np.sqrt(v * n)[:, None] * rng.standard_normal((L, B))
        h = 0.5 * np.log(np.exp(Z).sum(1)); out.append(-np.polyfit(np.arange(L)[L // 8:], h[L // 8:], 1)[0])
    return float(np.mean(out))

if __name__ == "__main__":
    meas = json.load(open(os.path.join(ROOT, "theory_out", "e1b_step2b_precise.json")))
    gx = {16: 2.09054, 32: 1.52005, 64: 1.30283}
    for F in (16, 32, 64):
        v = vrate(F, gx[F]); p = slope(F, 16 * F, v); m, se = meas[str(F)]["slope"]
        print(f"F={F:3d}  q*={qstar(gx[F]):.3f}  v={v:.4f}  predicted {p:.4f}  measured {m:.4f}+/-{se:.4f}  ({(m - p) / se:+.1f} SE)")
