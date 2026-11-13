#!/usr/bin/env python3
"""
ogb_kwl_bench.py -- extend the two empirical claims to a real large benchmark
(OGB ogbg-molhiv, 41k graphs) and test the k-WL / expressivity prediction.

Three parts:
  (A) OVERSMOOTHING ordering on molhiv graphs (rho(S): GCN >> SAGE > GIN).
  (B) TRACKING: trained-GIN representation distance vs {spectral,heat,WL,effres}
      on molhiv -- does spectral still lead on a large real benchmark?
  (C) k-WL: does effective-resistance tracking IMPROVE when the model is lifted
      above 1-WL (random node features)?  Tests Remark 6.8 of the project brief:
      over-discriminative distances become matched at higher expressive ceiling.

Loads OGB raw CSVs directly (no torch_geometric / ogb needed); topology only,
matching the unattributed analysis in the paper.

    python ogb_kwl_bench.py --part all --n_train 400 --n_pool 60
"""
import argparse
import gzip
import os
import sys

import numpy as np
import networkx as nx
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv       # noqa: E402
from experiments.oversmoothing_link import prop, rho_S, dirichlet  # noqa: E402


def load_molhiv(root="_ogb/hiv/raw", cap=None, min_nodes=8, seed=20260713):
    """Parse OGB raw CSVs into [(nx.Graph, label)], topology only."""
    def col(name):
        with gzip.open(os.path.join(root, name), "rt") as fh:
            return [ln.strip() for ln in fh if ln.strip() != ""]
    nnodes = [int(x) for x in col("num-node-list.csv.gz")]
    nedges = [int(x) for x in col("num-edge-list.csv.gz")]
    labels = [int(float(x)) for x in col("graph-label.csv.gz")]
    edges = col("edge.csv.gz")
    out, ei = [], 0
    for gi, (nn, ne) in enumerate(zip(nnodes, nedges)):
        G = nx.Graph(); G.add_nodes_from(range(nn))
        for e in edges[ei:ei + ne]:
            u, v = e.split(",")
            G.add_edge(int(u), int(v))
        ei += ne
        if G.number_of_nodes() >= min_nodes and G.number_of_edges() > 0:
            # largest connected component (distances need connectivity)
            cc = max(nx.connected_components(G), key=len)
            H = nx.convert_node_labels_to_integers(G.subgraph(cc).copy())
            if H.number_of_nodes() >= min_nodes:
                out.append((H, labels[gi]))
    rng = np.random.default_rng(seed)
    rng.shuffle(out)
    return out[:cap] if cap else out


def part_oversmoothing(graphs, seeds, sigma_w2=0.6, d=32, L=20):
    print(f"\n=== (A) OGB-molhiv oversmoothing (sigma_n^2={sigma_w2}, L={L}, "
          f"{len(graphs)} graphs) ===")
    As = [nx.to_numpy_array(G, nodelist=sorted(G.nodes())) for G in graphs]
    for a in ("gin", "sage", "gcn"):
        rhos = np.mean([rho_S(A, a) for A in As])
        ratios = []
        for s in seeds:
            rng = np.random.default_rng(s)
            for A in As:
                n = A.shape[0]
                H = rng.standard_normal((n, d)) / np.sqrt(d)
                e0 = dirichlet(A, H)
                if e0 < 1e-12:
                    continue
                for _ in range(L):
                    Wl = rng.standard_normal((d, d)) * np.sqrt(sigma_w2 / d)
                    H = np.tanh(prop(A, H, a) @ Wl)
                ratios.append(dirichlet(A, H) / e0)
        med = np.median(ratios)
        print(f"  {a:5s} rho(S)={rhos:5.2f}  E_L/E_0(med)={med:9.3e}  "
              f"per-layer={med**(1/L):5.3f}  -> "
              f"{'OVERSMOOTH' if med < 1 else 'preserve'}")


def part_tracking(data, seeds, d=32, L=5, epochs=120, n_pool=60):
    print(f"\n=== (B) OGB-molhiv trained-GIN tracking "
          f"(n_train={len(data)}, pool={n_pool}) ===")
    allrhos = {k: [] for k in ("spectral", "heat", "WL", "effres")}
    accs = []
    for s in seeds:
        summ = tv.run(data, d, L, epochs, n_pool, outdir=f"out_ogb_track_s{s}",
                      seed=s, arch="gin")
        accs.append(summ["train_acc"])
        for k in allrhos:
            allrhos[k].append(abs(summ["spearman_by_metric"][k]))
    print("  mean |rho| over seeds:  "
          + ",  ".join(f"{k}={np.mean(v):.3f}" for k, v in allrhos.items())
          + f"   (train acc {np.mean(accs):.3f})")
    lead = max(allrhos, key=lambda k: np.mean(allrhos[k]))
    print(f"  LEADER: {lead}")
    return allrhos


def _rnf_feat(G, d, rng, r=8):
    """degree feature + r random-noise columns -> representation is >1-WL."""
    A, H = tv._degree_feat(G, d)
    H = H.clone()
    noise = torch.tensor(rng.standard_normal((G.number_of_nodes(), r)),
                         dtype=torch.float32, device=tv.DEVICE)
    H[:, d - r:] = noise
    return A, H


def part_kwl(pool, seeds, d=32, L=5, draws=6):
    """At-init effres/spectral tracking: 1-WL (degree) vs >1-WL (RNF). Remark 6.8:
    a >1-WL model should track the over-discriminative effres distance better."""
    print(f"\n=== (C) k-WL / expressivity: effres tracking, 1-WL vs >1-WL RNF "
          f"(pool={len(pool)}) ===")
    idx = [(i, j) for i in range(len(pool)) for j in range(i + 1, len(pool))]
    geff = np.array([tv._d_eff(pool[i], pool[j]) for i, j in idx])
    gspec = np.array([__import__("ip_final_complete").spectral_distance(pool[i], pool[j])
                      for i, j in idx])
    for mode in ("degree(1-WL)", "RNF(>1-WL)"):
        eff_rhos, spec_rhos = [], []
        for s in seeds:
            torch.manual_seed(s)
            m = tv.MPNN(d, L, 2, arch="gin").to(tv.DEVICE)   # random init
            rng = np.random.default_rng(s)
            reps = []
            with torch.no_grad():
                for G in pool:
                    if mode.startswith("degree"):
                        A, H = tv._degree_feat(G, d)
                        reps.append(m.represent(A, H).cpu().numpy())
                    else:                                     # RNF: average draws
                        acc = 0.0
                        for _ in range(draws):
                            A, H = _rnf_feat(G, d, rng)
                            acc = acc + m.represent(A, H).cpu().numpy()
                        reps.append(acc / draws)
            rep_d = np.array([np.linalg.norm(reps[i] - reps[j]) for i, j in idx])
            eff_rhos.append(abs(spearmanr(rep_d, geff)[0]))
            spec_rhos.append(abs(spearmanr(rep_d, gspec)[0]))
        print(f"  {mode:14s}  effres |rho|={np.mean(eff_rhos):.3f}"
              f"+/-{np.std(eff_rhos):.3f}   spectral |rho|={np.mean(spec_rhos):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["A", "B", "C", "all"])
    ap.add_argument("--n_train", type=int, default=400)
    ap.add_argument("--n_pool", type=int, default=60)
    ap.add_argument("--n_over", type=int, default=150)
    ap.add_argument("--seeds", default="42,7,13")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    print(f"[device] {tv.DEVICE}  loading molhiv...")
    data = load_molhiv(cap=max(a.n_train, a.n_pool, a.n_over) + 50)
    print(f"loaded {len(data)} connected molhiv graphs, "
          f"avg nodes={np.mean([G.number_of_nodes() for G,_ in data]):.1f}")
    graphs = [G for G, _ in data]
    if a.part in ("A", "all"):
        part_oversmoothing(graphs[:a.n_over], seeds)
    if a.part in ("B", "all"):
        part_tracking(data[:a.n_train], seeds, n_pool=a.n_pool)
    if a.part in ("C", "all"):
        part_kwl(graphs[:a.n_pool], seeds)


if __name__ == "__main__":
    main()
