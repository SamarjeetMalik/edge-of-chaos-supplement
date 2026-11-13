#!/usr/bin/env python3
"""Bipartite v3 arm on CUDA (pre-registered: PREREG_bipartite_v3.md + amendment 8f37fc0).

Identical to experiments/bipartite_v3.py in graphs, F, L, S, seed groups, grid and decision rule;
only the executor differs (float64 CUDA instead of host OpenBLAS). Writes iclr_out/bipartite_v3.jsonl
with platform="cuda"; analysis is unchanged (bipartite_v3.py --analyze).

Usage: python experiments/bipartite_v3_gpu.py GRAPH --device cuda:0   (GRAPH: Q4 | C16)
"""
import argparse, os, sys
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
from gpu_field import run  # noqa: E402

EXTRA = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89] + EXTRA
GRAPHS = {"Q4": nx.hypercube_graph(4), "C16": nx.cycle_graph(16)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("graph"); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    G = GRAPHS[a.graph]
    run(a.graph, np.asarray(nx.to_numpy_array(G, nodelist=sorted(G.nodes()))), 512, 2560, 4, 32,
        0.98, 1.15, 48, "tanh", a.device, os.path.join(ROOT, "iclr_out", "bipartite_v3.jsonl"), SEEDS)
