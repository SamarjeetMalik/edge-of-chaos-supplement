#!/usr/bin/env python3
"""
gat_tracking.py -- broaden architecture coverage with a 4th, ATTENTION-based
message-passing family (GAT). Reviewers asked for architectural diversity beyond
GIN/GCN/GraphSAGE; GAT is the natural attention member of the taxonomy.

We train a single-head GAT, then run the same distance-tracking analysis as the
other architectures (spectral / heat / WL / effres) and report whether spectral
still leads. Reuses trained_vignette.train and trained_vignette.phase_analysis, so
the protocol is identical to the paper's other architectures.

    python gat_tracking.py --tudir _tudata/MUTAG --seeds 42,7,13
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv  # noqa: E402


class GATNet(nn.Module):
    """Single-head GAT: alpha_vu = softmax_u LeakyReLU(a_s.Wh_v + a_d.Wh_u) over
    neighbours (with self-loops); h_v' = tanh(sum_u alpha_vu W h_u). Exposes
    represent(A,H) and forward(A,H) so it plugs into trained_vignette.train and
    .phase_analysis unchanged."""
    def __init__(self, d, L, n_classes):
        super().__init__()
        self.L = L
        self.W = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.att_src = nn.ModuleList([nn.Linear(d, 1) for _ in range(L)])
        self.att_dst = nn.ModuleList([nn.Linear(d, 1) for _ in range(L)])
        self.head = nn.Linear(d, n_classes)

    def represent(self, A, H):
        n = A.shape[0]
        mask = (A + torch.eye(n, device=A.device)) > 0
        for l in range(self.L):
            WH = self.W[l](H)                                   # (n,d)
            e = F.leaky_relu(self.att_src[l](WH) + self.att_dst[l](WH).T, 0.2)
            e = e.masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(e, dim=1)                     # attention over u
            H = torch.tanh(alpha @ WH)                          # (n,d)
        return H.sum(0)

    def forward(self, A, H):
        return self.head(self.represent(A, H))


def run(tudir, seeds, d=32, L=5, epochs=120, n_pool=60):
    data = tv.load_tu(tudir)
    ncls = len(set(y for _, y in data))
    name = os.path.basename(tudir)
    print(f"[{name}] GAT tracking, n_train={min(len(data),300)}, pool={n_pool}")
    allr = {k: [] for k in ("spectral", "heat", "WL", "effres")}
    accs = []
    for s in seeds:
        torch.manual_seed(s)
        m = GATNet(d, L, ncls).to(tv.DEVICE)
        first, last, acc = tv.train(m, data[:300], d, epochs)
        pool = [G for G, _ in data[:n_pool]]
        rhos = tv.phase_analysis(m, pool, d)
        accs.append(acc)
        for k in allr:
            allr[k].append(abs(rhos[k]))
        lead = max(rhos, key=lambda k: abs(rhos[k]))
        print(f"  seed {s}: acc={acc:.3f}  "
              + ", ".join(f"{k}={abs(rhos[k]):.3f}" for k in allr) + f"  -> {lead}",
              flush=True)
    means = {k: np.mean(v) for k, v in allr.items()}
    lead = max(means, key=means.get)
    print(f"  [{name}] GAT mean |rho|: "
          + ", ".join(f"{k}={means[k]:.3f}" for k in means)
          + f"   (acc {np.mean(accs):.3f})  LEADER: {lead}")
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tudir", required=True)
    ap.add_argument("--seeds", default="42,7,13")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--n_train", type=int, default=300)
    a = ap.parse_args()
    print(f"[device] {tv.DEVICE}", flush=True)
    run(a.tudir, [int(s) for s in a.seeds.split(",")], epochs=a.epochs)


if __name__ == "__main__":
    main()
