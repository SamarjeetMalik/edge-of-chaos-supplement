#!/usr/bin/env python3
"""
oversmoothing_link.py -- turn open problem (O4) of the project brief into a
measured criterion, using OUR linear spectral boundary.

The brief flags "formal link to oversmoothing" as open, with a heuristic:
"sum aggregation exacerbates oversmoothing (factor d_bar^2), mean mitigates
(factor 2)". Our node-level analysis predicts a SHARP threshold instead:
per-layer node-distance is amplified by sigma_w^2 * rho(S)^2, where S is the
aggregation operator. So the critical weight variance for oversmoothing is

    sigma_w^2*  =  1 / rho(S)^2 .

- GCN (sym-normalized): rho(S) = 1            -> critical sigma_w^2 = 1
- GraphSAGE (mean, +self): rho(S) = 2         -> critical sigma_w^2 = 0.25
- GIN (sum, A+I): rho(S) = 1 + d_bar (approx)  -> critical sigma_w^2 << 1

PREDICTION at a fixed moderate sigma_w^2 in (0.25, 1): GCN oversmooths
(Dirichlet energy decays across layers), while GIN preserves/amplifies -- the
OPPOSITE order to the brief's heuristic, matching Oono-Suzuki / Cai-Wang.

We measure the normalized Dirichlet energy E_l = sum_{(u,v) in E} ||h_u - h_v||^2
(node features, random-init net, tanh) across layers, per architecture, averaged
over graphs and seeds. Self-contained (numpy + networkx).

    python oversmoothing_link.py --tudir _tudata/MUTAG --seeds 42,7,13,21
"""
import argparse
import os
import sys

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv  # noqa: E402  (only for load_tu)


def prop(A, H, arch):
    """One aggregation step S@H for each architecture (S = the operator)."""
    n = A.shape[0]
    I = np.eye(n)
    if arch == "gin":               # sum with self-loop:  (A + I) H
        return (A + I) @ H
    deg = A.sum(1)
    if arch == "sage":              # mean with self-loop:  H + D^-1 A H
        Dinv = np.diag(1.0 / np.maximum(deg, 1.0))
        return H + Dinv @ A @ H
    if arch == "gcn":               # sym-normalized augmented:  D~^-1/2 (A+I) D~^-1/2 H
        At = A + I
        dt = At.sum(1)
        Dm = np.diag(1.0 / np.sqrt(np.maximum(dt, 1e-12)))
        return Dm @ At @ Dm @ H
    raise ValueError(arch)


def rho_S(A, arch):
    n = A.shape[0]; I = np.eye(n)
    if arch == "gin":
        M = A + I
    elif arch == "sage":
        deg = A.sum(1); Dinv = np.diag(1.0 / np.maximum(deg, 1.0)); M = I + Dinv @ A
    else:
        At = A + I; dt = At.sum(1); Dm = np.diag(1.0 / np.sqrt(np.maximum(dt, 1e-12))); M = Dm @ At @ Dm
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def dirichlet(A, H):
    """sum over edges ||h_u - h_v||^2 (unnormalized graph Dirichlet energy)."""
    e = 0.0
    iu, iv = np.nonzero(np.triu(A, 1))
    d = H[iu] - H[iv]
    return float(np.sum(d * d))


def run(tudir, seeds, sigma_w2=0.5, d=32, L=20, cap=120):
    data = tv.load_tu(tudir)
    import random as _r
    _r.Random(20260713).shuffle(data)
    data = data[:cap]
    graphs = [nx.to_numpy_array(G, nodelist=sorted(G.nodes())) for G, _ in data]
    archs = ("gin", "sage", "gcn")
    print(f"[{os.path.basename(tudir)}] {len(graphs)} graphs, sigma_w^2={sigma_w2}, L={L}, d={d}")
    for a in archs:
        rhos = np.mean([rho_S(A, a) for A in graphs])
        crit = 1.0 / rhos ** 2
        # decay ratio E_L / E_0 averaged over graphs x seeds
        ratios = []
        for s in seeds:
            rng = np.random.default_rng(s)
            for A in graphs:
                n = A.shape[0]
                H = rng.standard_normal((n, d)) / np.sqrt(d)
                e0 = dirichlet(A, H)
                if e0 < 1e-12:
                    continue
                for _ in range(L):
                    Wl = rng.standard_normal((d, d)) * np.sqrt(sigma_w2 / d)
                    H = np.tanh(prop(A, H, a) @ Wl)
                ratios.append(dirichlet(A, H) / e0)
        r = np.array(ratios)
        # geometric-mean per-layer factor
        med = np.median(r)
        gpl = med ** (1.0 / L)
        verdict = "OVERSMOOTH" if med < 1 else "preserve/amplify"
        print(f"  {a:5s}  rho(S)={rhos:5.2f}  crit_sw2={crit:6.3f}  "
              f"E_L/E_0(med)={med:9.3e}  per-layer={gpl:5.3f}  -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tudir", required=True)
    ap.add_argument("--seeds", default="42,7,13,21")
    ap.add_argument("--sigma_w2", type=float, default=0.5)
    ap.add_argument("--L", type=int, default=20)
    a = ap.parse_args()
    run(a.tudir, [int(s) for s in a.seeds.split(",")], sigma_w2=a.sigma_w2, L=a.L)


if __name__ == "__main__":
    main()
