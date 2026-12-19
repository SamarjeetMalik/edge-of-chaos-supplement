#!/usr/bin/env python3
"""
edge_of_chaos_init.py -- test initialization at the linear spectral boundary.

The linear spectral boundary (Eq. 8) says a sum-aggregation GNN sits at the
edge of chaos when sigma_w^2 * rho(A+I)^2 = 1, i.e. the critical weight variance
is sigma_w^2 = 1/rho(A+I)^2 -- a quantity computable from the graph spectrum.
This tests whether initializing there actually helps trainability vs. ordered /
chaotic / default (Kaiming) inits.

For each dataset: rho_bar = mean over graphs of rho(A+I). Train GIN with weight
std = sqrt(regime / rho_bar^2 / d) for regime in {ordered .25, critical 1,
chaotic 4} and with default Kaiming, over several seeds; report final train
accuracy and epochs-to-90%-of-final (convergence speed).

    python edge_of_chaos_init.py --tudir _tudata/MUTAG --seeds 42,7,13
"""
import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU", ""))
import numpy as np
import networkx as nx
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv  # noqa: E402


def rho_bar(data, cap=300):
    vals = []
    for G, _ in data[:cap]:
        A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
        vals.append(float(np.max(np.abs(np.linalg.eigvalsh(A + np.eye(A.shape[0]))))))
    return float(np.mean(vals))


def init_weights(model, std):
    for lin in model.layers:
        nn.init.normal_(lin.weight, 0.0, std)
        nn.init.zeros_(lin.bias)


def train_acc_curve(model, data, d, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    lossfn = nn.CrossEntropyLoss()
    feats = [(tv._degree_feat(G, d), y) for G, y in data]
    accs = []
    for ep in range(epochs):
        opt.zero_grad(); loss = 0.0
        for (A, H), y in feats:
            loss = loss + lossfn(model(A, H).unsqueeze(0), torch.tensor([y], device=tv.DEVICE))
        (loss / len(feats)).backward(); opt.step()
        if ep % 5 == 0 or ep == epochs - 1:
            with torch.no_grad():
                acc = np.mean([int(model(A, H).argmax().item() == y) for (A, H), y in feats])
            accs.append((ep, float(acc)))
    return accs


def epochs_to(accs, frac=0.9):
    final = accs[-1][1]
    for ep, a in accs:
        if a >= frac * final:
            return ep
    return accs[-1][0]


def run(tudir, seeds, d=32, L=5, epochs=120, cap=600):
    data = tv.load_tu(tudir)
    if len(data) > cap:
        import random as _r; _r.Random(20260713).shuffle(data); data = data[:cap]
    rb = rho_bar(data)
    ncls = len(set(y for _, y in data))
    regimes = {"ordered(.25)": 0.25, "critical(1.0)": 1.0, "chaotic(4.0)": 4.0}
    print(f"[{os.path.basename(tudir)}] {len(data)} graphs, rho_bar(A+I)={rb:.2f}, "
          f"critical sigma_w^2=1/rho^2={1/rb**2:.3f}")
    out = {}
    for name, reg in regimes.items():
        std = float(np.sqrt(reg / rb**2 / d))
        accf, conv = [], []
        for s in seeds:
            torch.manual_seed(s)
            m = tv.MPNN(d, L, ncls, arch="gin").to(tv.DEVICE)
            init_weights(m, std)
            c = train_acc_curve(m, data, d, epochs)
            accf.append(c[-1][1]); conv.append(epochs_to(c))
        out[name] = (np.mean(accf), np.std(accf), np.mean(conv))
        print(f"  {name:14s} std={std:.3f}  final_acc={np.mean(accf):.3f}"
              f"+/-{np.std(accf):.3f}  epochs->90%={np.mean(conv):.0f}")
    # default Kaiming baseline
    accf, conv = [], []
    for s in seeds:
        torch.manual_seed(s)
        m = tv.MPNN(d, L, ncls, arch="gin").to(tv.DEVICE)  # default init
        c = train_acc_curve(m, data, d, epochs)
        accf.append(c[-1][1]); conv.append(epochs_to(c))
    out["default(Kaiming)"] = (np.mean(accf), np.std(accf), np.mean(conv))
    print(f"  {'default':14s}          final_acc={np.mean(accf):.3f}"
          f"+/-{np.std(accf):.3f}  epochs->90%={np.mean(conv):.0f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tudir", required=True)
    ap.add_argument("--seeds", default="42,7,13")
    a = ap.parse_args()
    print(f"[device] {tv.DEVICE}")
    run(a.tudir, [int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()
