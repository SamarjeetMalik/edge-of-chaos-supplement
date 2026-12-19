#!/usr/bin/env python3
"""Diagnostic for the VOID E1 calibration (2026-09-18, run after the gate result; not pre-registered).
Prints the per-layer weight-gradient norm at initialization for L0, L1, A0, A1 (common random numbers, 6 seeds).
Result: the linear gap L1 - L0 is flat across layers (a global rescaling that per-arm learning-rate tuning absorbs
by construction), so the positive control could not show the predicted effect. A0 is flat as well; A1 is not
(8.0 nats of spread at F=16, 4.4 at F=64).
"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_depth as E
torch.manual_seed(0)
X = torch.randn(128, E.NPCA, dtype=torch.float64); y = torch.randint(0, 10, (128,))
for F, L in ((16, 256), (64, 1024)):
    prof = {}
    for arm in ("L0", "L1", "A0", "A1"):
        acc = []
        for s in range(6):
            P = E.build(F, L, s, E.gain(arm, F), "cpu")
            g = torch.autograd.grad(torch.nn.functional.cross_entropy(E.forward(X, P, E.ARMS[arm][0]), y), P)[1]
            acc.append(np.log(g.flatten(1).norm(dim=1).numpy()))
        prof[arm] = np.mean(acc, 0)
    idx = [0, L // 4, L // 2, 3 * L // 4, L - 1]
    print(f"F={F} L={L}")
    for a in prof:
        print(f"  {a}: {np.round(prof[a][idx], 1).tolist()}  spread {prof[a].max() - prof[a].min():.2f}")
    print(f"  L1-L0: {np.round((prof['L1'] - prof['L0'])[idx], 2).tolist()}   A1-A0: {np.round((prof['A1'] - prof['A0'])[idx], 2).tolist()}")
