#!/usr/bin/env python3
"""S-a exploration (EXPLORATORY, 2026-09-23, not pre-registered). Where does the NTK stop being self-averaging?
tanh MLP, no biases, width F, depth L, weights N(0, g/F); input x in R^64 with |x|^2 = 64; scalar output f = phi(z_L).w.
For each g, the empirical NTK diagonal Theta = |grad_theta f|^2 over 96 weight draws, and CV = std/mean of log-free Theta
together with the std of log Theta. Prediction: the transition sits at C_q (g_x), not at g = 1."""
import sys, os, math, numpy as np, torch
F, L, N = int(sys.argv[1]) if len(sys.argv) > 1 else 16, int(sys.argv[2]) if len(sys.argv) > 2 else 256, 96
torch.manual_seed(0); x = torch.randn(64, dtype=torch.float64); x = x / x.norm() * 8.0

def theta(g, seed):
    gen = torch.Generator().manual_seed(seed)
    Win = (torch.randn(64, F, generator=gen, dtype=torch.float64) / 8.0).requires_grad_()
    Ws = (torch.randn(L, F, F, generator=gen, dtype=torch.float64) * math.sqrt(g / F)).requires_grad_()
    w = (torch.randn(F, generator=gen, dtype=torch.float64) / math.sqrt(F)).requires_grad_()
    z = x @ Win
    for l in range(L):
        z = torch.tanh(z) @ Ws[l]
    f = torch.tanh(z) @ w
    gr = torch.autograd.grad(f, [Win, Ws, w])
    return float(sum((t ** 2).sum() for t in gr))

gs = np.array([float(v) for v in sys.argv[3].split(',')]) if len(sys.argv) > 3 else np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 1.9, 2.1, 2.3, 2.6, 3.0, 3.5])
print(f"F={F} L={L}, {N} draws per g")
print("   g     CV(Theta)   sd(log Theta)   median Theta")
for g in gs:
    t = np.array([theta(g, s) for s in range(N)])
    print(f"  {g:4.2f}   {t.std()/t.mean():8.3f}    {np.log(t).std():8.3f}      {np.median(t):.3e}", flush=True)
