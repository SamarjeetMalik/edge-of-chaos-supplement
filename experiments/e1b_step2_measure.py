#!/usr/bin/env python3
"""E1b step 2a (EXPLORATORY, 2026-09-19): test the ingredients of the log-normal-sum model of the C_q
batch-gradient profile. For each input b the log backward norm X_b(n) = log||delta_b||^2 at distance n from
the output. The model needs (i) mean_b X_b(n) roughly flat (chi* = 0), (ii) Var_b X_b(n) growing linearly in
n, and (iii) near-independence across inputs, so that the batch sum behaves like a sum of B log-normals.
It then predicts the batch profile 1/2 log sum_b exp(X_b), which is compared with the measured one."""
import sys, os, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_depth as E

def per_example(F, L, seed, X, y):
    Win, Ws, Wout = E.build(F, L, seed, E.gain("A1", F), "cpu")
    zs = []; z = X @ Win
    for l in range(L):
        a = torch.tanh(z); zl = a @ Ws[l]; zl.retain_grad(); zs.append((a.detach(), zl)); z = zl
    torch.nn.functional.cross_entropy(torch.tanh(z) @ Wout, y).backward()
    Xb = np.array([np.log((zl.grad ** 2).sum(1).numpy()) for _, zl in zs])            # (L, B)
    G = np.array([0.5 * math.log(float(((a.T @ zl.grad) ** 2).sum())) for a, zl in zs])
    return Xb, G

torch.manual_seed(0)
Xin = torch.randn(128, E.NPCA, dtype=torch.float64); y = torch.randint(0, 10, (128,))
rng = np.random.default_rng(0)
for F, L in ((16, 256), (32, 512), (64, 1024)):
    Vs, mus, Gs, preds, cors = [], [], [], [], []
    for s in range(4):
        Xb, G = per_example(F, L, s, Xin, y)
        n = L - 1 - np.arange(L)                                                        # distance from output
        mus.append(Xb.mean(1)); Vs.append(Xb.var(1)); Gs.append(G)
        # model prediction: sum of B INDEPENDENT log-normals with the measured per-layer mean and variance
        Z = mus[-1][:, None] + np.sqrt(Vs[-1])[:, None] * rng.standard_normal((L, 128))
        preds.append(0.5 * np.log(np.exp(Z).sum(1)))
        # independence check: correlation across inputs of the per-layer INCREMENTS of X_b
        inc = np.diff(Xb[::-1], axis=0)                                                 # (L-1, B), output -> input
        C = np.corrcoef(inc.T); cors.append((C.sum() - 128) / (128 * 127))
    mu, V, G, P = map(lambda a: np.mean(a, 0), (mus, Vs, Gs, preds))
    n = L - 1 - np.arange(L); q = [0, L // 4, L // 2, 3 * L // 4, L - 1]
    slope_V = np.polyfit(n[n > 0], V[n > 0], 1)[0]
    print(f"\nF={F} L={L}   columns: layers {[i + 1 for i in q]} (n = {[int(n[i]) for i in q]})")
    print(f"  mean_b X   {np.round(mu[q], 2).tolist()}      (flat if chi* = 0)")
    print(f"  var_b  X   {np.round(V[q], 2).tolist()}      slope {slope_V:.4f}/layer  vs 2/F = {2 / F:.4f}")
    print(f"  mean cross-input correlation of increments: {np.mean(cors):+.3f}  (0 = independent)")
    print(f"  batch 1/2 log||G||^2 measured {np.round(G[q], 2).tolist()}")
    print(f"  log-normal-sum model          {np.round(P[q], 2).tolist()}   (model uses measured mean/var only)")
    fit = lambda h: -np.polyfit(np.arange(L)[L // 8:], h[L // 8:], 1)[0]
    print(f"  fitted slope: measured {fit(G):.4f}   model {fit(P):.4f}")
