#!/usr/bin/env python3
"""E1b step 2b-i (EXPLORATORY, 2026-09-19): precise measurement of the C_q batch-gradient slope and of the
log-normal-sum model's ingredients, 32 seeds per width (step 2a used 4 and over-read the result).
Per seed: batch slope of 1/2 log||G_l||^2 over layers >= L/8; across-input variance rate of X_b = log||delta_b||^2;
typical drift of mean_b X_b; mean cross-input correlation of per-layer increments. Reports mean +/- SE over seeds
and the parameter-free model (drift 0, variance psi'(F/2)) with its own Monte-Carlo SE."""
import sys, os, math, json, numpy as np, torch
from scipy.special import polygamma
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_depth as E
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def one(F, L, seed, X, y):
    Win, Ws, Wout = E.build(F, L, seed, E.gain("A1", F), "cpu")
    zs = []; z = X @ Win
    for l in range(L):
        a = torch.tanh(z); zl = a @ Ws[l]; zl.retain_grad(); zs.append((a.detach(), zl)); z = zl
    torch.nn.functional.cross_entropy(torch.tanh(z) @ Wout, y).backward()
    Xb = np.array([np.log((zl.grad ** 2).sum(1).numpy()) for _, zl in zs])
    G = np.array([0.5 * math.log(float(((a.T @ zl.grad) ** 2).sum())) for a, zl in zs])
    n = L - 1 - np.arange(L); m = np.arange(L) >= L // 8
    slope = -np.polyfit(np.arange(L)[m], G[m], 1)[0]
    vrate = np.polyfit(n[n > 0], Xb.var(1)[n > 0], 1)[0]
    drift = -np.polyfit(n, Xb.mean(1), 1)[0]            # positive = typical norm shrinks toward the input
    inc = np.diff(Xb[::-1], axis=0); C = np.corrcoef(inc.T); corr = (C.sum() - C.shape[0]) / (C.shape[0] * (C.shape[0] - 1))
    return slope, vrate, drift, corr

def model(F, L, reps=600, B=128, rng=np.random.default_rng(0)):
    v = float(polygamma(1, F / 2)); n = np.arange(L)[::-1]; out = []
    for _ in range(reps):
        Z = np.sqrt(v * n)[:, None] * rng.standard_normal((L, B))
        h = 0.5 * np.log(np.exp(Z).sum(1)); out.append(-np.polyfit(np.arange(L)[L // 8:], h[L // 8:], 1)[0])
    return float(np.mean(out)), float(np.std(out) / math.sqrt(reps)), v

torch.manual_seed(0)
X = torch.randn(128, E.NPCA, dtype=torch.float64); y = torch.randint(0, 10, (128,))
res = {}
for F in (16, 32, 64):
    L = 16 * F
    R = np.array([one(F, L, s, X, y) for s in range(32)])
    mu, se = R.mean(0), R.std(0, ddof=1) / math.sqrt(len(R))
    pm, ps, v = model(F, L)
    res[F] = dict(slope=[mu[0], se[0]], var_rate=[mu[1], se[1]], drift=[mu[2], se[2]], inc_corr=[mu[3], se[3]],
                  model_slope=[pm, ps], psi1=v)
    print(f"F={F:3d}  slope {mu[0]:.4f}±{se[0]:.4f}  model {pm:.4f}±{ps:.4f}  ({(mu[0]-pm)/math.hypot(se[0],ps):+.1f} SE) | "
          f"var-rate {mu[1]:.4f}±{se[1]:.4f} vs psi' {v:.4f} | drift {mu[2]:+.4f}±{se[2]:.4f} | inc-corr {mu[3]:+.3f}±{se[3]:.3f}", flush=True)
json.dump(res, open(os.path.join(ROOT, "theory_out", "e1b_step2b_precise.json"), "w"), indent=1)
