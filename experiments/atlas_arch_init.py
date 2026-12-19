#!/usr/bin/env python3
"""
atlas_arch_init.py -- at-initialization propagation/spectral-distance correlation
on the n=6 atlas, for several message-passing architectures (see the arch tuple in main()).

For each architecture, a random net's pairwise output separation ||z(G1)-z(G2)||
(8 weight draws, representative regime) is Spearman-correlated with the spectral
graph distance over all atlas pairs. Reports rho per architecture.
"""
import os
import sys
import itertools

import networkx as nx
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ip_final_complete as ipc  # noqa: E402


def atlas6():
    from networkx.generators.atlas import graph_atlas_g
    gs = [g for g in graph_atlas_g()
          if g.number_of_nodes() == 6 and nx.is_connected(g)]
    return [nx.convert_node_labels_to_integers(g) for g in gs]


def main():
    ipc.seed_everything(ipc.SEED)
    gs = atlas6()
    print(f"atlas: {len(gs)} connected 6-node graphs, {len(gs)*(len(gs)-1)//2} pairs")
    gen = torch.Generator(device=ipc.DEVICE); gen.manual_seed(ipc.SEED)
    d, L, S = 16, 8, 8
    sw = float(np.sqrt(1.5 / d)); sb = float(np.sqrt(0.5))
    idx = list(itertools.combinations(range(len(gs)), 2))
    sdist = np.array([ipc.spectral_distance(gs[i], gs[j]) for i, j in idx])
    for arch in ("GIN", "GraphSAGE", "GAT"):
        seps = []
        for i, j in idx:
            A1, n1 = ipc.graph_to_torch(gs[i]); A2, n2 = ipc.graph_to_torch(gs[j])
            std_w = torch.full((S, 1, 1), sw, device=ipc.DEVICE)
            std_b = torch.full((S, 1, 1), sb, device=ipc.DEVICE)
            s = ipc.forward_feedforward(arch, A1, n1, A2, n2, L, d, std_w, std_b, gen)
            seps.append(float(s.mean()))
        rho, p = spearmanr(seps, sdist)
        print(f"  {arch:10s}: spectral rho = {rho:+.3f}  (p={p:.1e})")


if __name__ == "__main__":
    main()
