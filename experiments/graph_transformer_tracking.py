#!/usr/bin/env python3
"""
graph_transformer_tracking.py -- does the distance-tracking result extend ABOVE the
1-WL ceiling, to Graph Transformers?

Reviewers ask whether the conclusions hold for graph transformers / higher-order
models. This is a genuine test of a BOUNDARY of the theory, not a formality:

  * Theorem 1 (effres is over-discriminative) is stated against the 1-WL ceiling.
    A >1-WL model can in principle resolve effective resistance, so the
    over-discriminative gap should SHRINK  -> effres tracking should IMPROVE.
  * The spectral boundary (Sec 6-7) assumes the graph enters only through a FIXED
    aggregation operator S. A full-attention transformer replaces S by a LEARNED
    dense attention matrix, so that assumption partially breaks
    -> the spectral lead may WEAKEN.

Both predictions are falsifiable. We report whatever happens.

Model: Graph Transformer = full (unmasked) self-attention over all nodes +
Laplacian positional encoding (top-k eigenvectors of the normalised Laplacian,
sign-flipped canonically). LapPE lifts the model above 1-WL.

    python graph_transformer_tracking.py --tudir _tudata/MUTAG --seeds 42,7,13
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv  # noqa: E402


def lap_pe(A, k):
    """Top-k non-trivial eigenvectors of the symmetric normalised Laplacian.
    Canonical sign (first nonzero entry positive) so the PE is deterministic."""
    n = A.shape[0]
    deg = A.sum(1)
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    L = np.eye(n) - (dinv[:, None] * A * dinv[None, :])
    w, V = np.linalg.eigh(L)
    idx = np.argsort(w)[1:k + 1]          # skip the trivial constant eigenvector
    P = np.zeros((n, k))
    for j, i in enumerate(idx):
        if i < V.shape[1]:
            v = V[:, i]
            nz = np.flatnonzero(np.abs(v) > 1e-9)
            if len(nz) and v[nz[0]] < 0:
                v = -v                     # canonical sign
            P[:, j] = v
    return P


class GraphTransformer(nn.Module):
    """Full-attention transformer over nodes + Laplacian PE; sum readout.
    Exposes represent(A,H)/forward(A,H) so it plugs into trained_vignette
    .train and .phase_analysis unchanged."""

    def __init__(self, d, L, n_classes, k_pe=8, heads=4):
        super().__init__()
        self.L, self.k_pe, self.heads, self.d = L, k_pe, heads, d
        self.pe_proj = nn.Linear(k_pe, d)
        self.q = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.k = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.v = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.o = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.head = nn.Linear(d, n_classes)

    def represent(self, A, H):
        n = A.shape[0]
        P = lap_pe(A.detach().cpu().numpy(), self.k_pe)
        P = torch.tensor(P, dtype=torch.float32, device=A.device)
        X = H + self.pe_proj(P)                       # inject positional info
        h = self.heads
        dh = max(1, self.d // h)
        for l in range(self.L):
            Q = self.q[l](X).view(n, h, dh).transpose(0, 1)   # (h,n,dh)
            K = self.k[l](X).view(n, h, dh).transpose(0, 1)
            V = self.v[l](X).view(n, h, dh).transpose(0, 1)
            att = torch.softmax(Q @ K.transpose(1, 2) / dh ** 0.5, dim=-1)
            Z = (att @ V).transpose(0, 1).reshape(n, h * dh)
            X = torch.tanh(X + self.o[l](Z))          # residual, full attention
        return X.sum(0)

    def forward(self, A, H):
        return self.head(self.represent(A, H))


def run(tudir, seeds, d=32, L=4, epochs=120, n_pool=60, n_train=200):
    data = tv.load_tu(tudir)
    ncls = len(set(y for _, y in data))
    name = os.path.basename(tudir)
    print(f"[{name}] Graph Transformer (full attention + LapPE), "
          f"n_train={min(len(data), n_train)}, pool={n_pool}", flush=True)
    allr = {k: [] for k in ("spectral", "heat", "WL", "effres")}
    accs = []
    for s in seeds:
        torch.manual_seed(s)
        m = GraphTransformer(d, L, ncls).to(tv.DEVICE)
        _, _, acc = tv.train(m, data[:n_train], d, epochs)
        pool = [G for G, _ in data[:n_pool]]
        rhos = tv.phase_analysis(m, pool, d)
        accs.append(acc)
        for kk in allr:
            allr[kk].append(abs(rhos[kk]))
        lead = max(rhos, key=lambda z: abs(rhos[z]))
        print(f"  seed {s}: acc={acc:.3f}  "
              + ", ".join(f"{kk}={abs(rhos[kk]):.3f}" for kk in allr)
              + f"  -> {lead}", flush=True)
    means = {kk: float(np.mean(v)) for kk, v in allr.items()}
    lead = max(means, key=means.get)
    print(f"  [{name}] GT mean |rho|: "
          + ", ".join(f"{kk}={means[kk]:.3f}" for kk in means)
          + f"   (acc {np.mean(accs):.3f})  LEADER: {lead}", flush=True)
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tudir", required=True)
    ap.add_argument("--seeds", default="42,7,13")
    ap.add_argument("--epochs", type=int, default=120)
    a = ap.parse_args()
    print(f"[device] {tv.DEVICE}", flush=True)
    run(a.tudir, [int(s) for s in a.seeds.split(",")], epochs=a.epochs)


if __name__ == "__main__":
    main()
