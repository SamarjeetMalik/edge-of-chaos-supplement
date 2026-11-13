#!/usr/bin/env python3
"""S-e Stage 0 (exploratory feasibility gate; registered in experiments/PREREG_se_training.md).

At initialization, the per-layer weight-gradient norm profile of the cross-entropy loss of E1's tanh MLP (experiments/e1_depth.py:
build/forward, MNIST PCA-64, batch 128) at four gains: the mean-field edge g = 1, the exact linear boundary g_lin(F), the exact
chain's C_q (E1's frozen g_x) and a point beyond it (log g = log g_lin + 1.5 (log g_x - log g_lin)).
Widths F in {16, 32, 64}, depths L = rF with r in {1, 4, 16}, 16 weight draws. Reported per cell:
  batch spread   = max - min over layers of the mean over draws of log ||dLoss/dW_l|| (batch gradient)
  typical spread = the same for the median over 32 examples of the per-example gradient norm
GATE (registered): GO iff at r >= 4 the batch spread at C_q exceeds the batch spread at g_lin(F) by more than 3 nats in >= 2 widths.
Usage: python experiments/se_stage0.py --device cuda:0   -> theory_out/se_stage0.json
"""
import argparse, json, math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import e1_depth as E  # noqa: E402

WIDTHS, RS, DRAWS, NEX = (16, 32, 64), (1, 4, 16), 16, 32


def gains(F):
    gl, gx = E.FROZEN[F]["glin"], E.FROZEN[F]["gx"]
    return {"mf": 1.0, "lin": gl, "q": gx, "beyond": math.exp(math.log(gl) + 1.5 * (math.log(gx) - math.log(gl)))}


def profile(X, y, F, L, g, seed, device):
    P = E.build(F, L, seed, g, device)
    gW = torch.autograd.grad(torch.nn.functional.cross_entropy(E.forward(X, P, "tanh"), y), P)[1]
    batch = torch.log(gW.flatten(1).norm(dim=1)).cpu().numpy()
    per = []
    for i in range(NEX):
        gi = torch.autograd.grad(torch.nn.functional.cross_entropy(E.forward(X[i:i + 1], P, "tanh"), y[i:i + 1]), P)[1]
        per.append(torch.log(gi.flatten(1).norm(dim=1)).cpu().numpy())
    return batch, np.median(np.array(per), axis=0)


def main(device):
    Xtr, ytr, Xte, yte, src = E.load_data(os.path.join(ROOT, "data", "mnist"), False)
    X = torch.as_tensor(Xte[:128], dtype=torch.float64, device=device); y = torch.as_tensor(yte[:128], device=device).long()
    out = {"source": src, "cells": {}}
    for F in WIDTHS:
        for r in RS:
            L = r * F
            for arm, g in gains(F).items():
                B, T = zip(*[profile(X, y, F, L, g, 5000 + s, device) for s in range(DRAWS)])
                b, t = np.mean(B, 0), np.mean(T, 0)
                out["cells"][f"F{F}_r{r}_{arm}"] = dict(F=F, L=L, g=g, batch_spread=float(b.max() - b.min()),
                                                       typical_spread=float(t.max() - t.min()),
                                                       batch_first_minus_last=float(b[0] - b[-1]), profile=b.tolist())
                print(f"F={F:3d} L={L:5d} {arm:6s} g={g:.4f}: batch spread {b.max() - b.min():6.2f}  typical spread "
                      f"{t.max() - t.min():6.2f}  first-last {b[0] - b[-1]:+6.2f}", flush=True)
    go = [F for F in WIDTHS if any(out["cells"][f"F{F}_r{r}_q"]["batch_spread"] - out["cells"][f"F{F}_r{r}_lin"]["batch_spread"] > 3
                                   for r in (4, 16))]
    out["gate_widths"] = go; out["gate"] = "GO" if len(go) >= 2 else "NO-GO"
    print(f"GATE: {out['gate']} (widths passing: {go})")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "se_stage0.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0")
    main(ap.parse_args().device)
