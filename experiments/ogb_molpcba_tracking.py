#!/usr/bin/env python3
"""
ogb_molpcba_tracking.py -- second large-scale GRAPH-level benchmark.

WHY molpcba AND NOT ogbn-arxiv / ogbn-products
----------------------------------------------
Reviewers suggested ogbn-arxiv or ogbn-products. Those belong to OGB's
*nodeproppred* family: each is a SINGLE graph used for node classification
(arxiv: 1 graph, 169,343 nodes; products: 1 graph, 2.4M nodes).

Our methodology measures, for PAIRS of graphs (G1,G2), the correlation between a
graph distance d_G(G1,G2) and the trained representation distance ||z(G1)-z(G2)||.
With a single graph there are no pairs, so d_G is undefined and the analysis simply
cannot be run -- this is a property of the task level, not a gap in our evaluation.

The correct way to scale up is a larger GRAPH-level (ogbg-*) benchmark. We therefore
add ogbg-molpcba: 437,929 graphs, ~10x the 41,127 of ogbg-molhiv already reported.

    python ogb_molpcba_tracking.py --seeds 42,7,13
"""
import argparse
import gzip
import io
import os
import ssl
import sys
import urllib.request
import zipfile

import numpy as np
import networkx as nx
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv  # noqa: E402

URL = "http://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/pcba.zip"
ROOT = "_ogb/pcba"


def download():
    if os.path.isdir(ROOT + "/raw"):
        print(f"[data] {ROOT}/raw already present", flush=True)
        return
    print(f"[data] downloading ogbg-molpcba ({URL}) ...", flush=True)
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(URL, timeout=300, context=ctx) as r:
        blob = r.read()
    print(f"[data] {len(blob)/1e6:.1f} MB downloaded, extracting", flush=True)
    zipfile.ZipFile(io.BytesIO(blob)).extractall("_ogb")
    print("[data] extracted:", sorted(os.listdir(ROOT)), flush=True)


def load(cap=600, min_nodes=10, seed=20260713):
    """Parse only the first `cap` graphs (stop reading edges early -- molpcba has
    ~12M edges and we need a few hundred graphs)."""
    raw = ROOT + "/raw"

    def col(name):
        with gzip.open(os.path.join(raw, name), "rt") as fh:
            return [ln.strip() for ln in fh if ln.strip()]

    nnodes = [int(x) for x in col("num-node-list.csv.gz")]
    nedges = [int(x) for x in col("num-edge-list.csv.gz")]
    # molpcba has 128 binary tasks with many missing entries; use task 0 where present
    labs = []
    with gzip.open(os.path.join(raw, "graph-label.csv.gz"), "rt") as fh:
        for i, ln in enumerate(fh):
            if i >= cap:
                break
            first = ln.strip().split(",")[0]
            labs.append(int(float(first)) if first not in ("", "nan") else None)
    need = sum(nedges[:cap])

    edges = []
    with gzip.open(os.path.join(raw, "edge.csv.gz"), "rt") as fh:
        for i, ln in enumerate(fh):
            if i >= need:
                break
            edges.append(ln.strip())

    out, ei = [], 0
    for gi in range(min(cap, len(nnodes))):
        nn, ne = nnodes[gi], nedges[gi]
        G = nx.Graph()
        G.add_nodes_from(range(nn))
        for e in edges[ei:ei + ne]:
            u, v = e.split(",")
            G.add_edge(int(u), int(v))
        ei += ne
        if G.number_of_edges() == 0:
            continue
        cc = max(nx.connected_components(G), key=len)
        H = nx.convert_node_labels_to_integers(G.subgraph(cc).copy())
        if H.number_of_nodes() >= min_nodes and gi < len(labs) and labs[gi] is not None:
            out.append((H, labs[gi]))   # real molpcba task-0 label, so we can TRAIN
    rng = np.random.default_rng(seed)
    rng.shuffle(out)
    return out, len(nnodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,7,13")
    ap.add_argument("--n_pool", type=int, default=60)
    ap.add_argument("--cap", type=int, default=1200)
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=120)
    a = ap.parse_args()

    download()
    data, total = load(cap=a.cap)
    sizes = [G.number_of_nodes() for G, _ in data]
    print(f"[molpcba] {total:,} graphs in dataset; parsed {len(data)} connected "
          f"(avg {np.mean(sizes):.1f} nodes)", flush=True)

    pool = [G for G, _ in data[:a.n_pool]]
    ncls = len(set(y for _, y in data))
    allr = {k: [] for k in ("spectral", "heat", "WL", "effres")}
    accs = []
    for s in [int(x) for x in a.seeds.split(",")]:
        torch.manual_seed(s)
        m = tv.MPNN(32, 5, ncls, arch="gin").to(tv.DEVICE)
        _, _, acc = tv.train(m, data[:a.n_train], 32, a.epochs)   # TRAINED, as molhiv
        rhos = tv.phase_analysis(m, pool, 32)
        accs.append(acc)
        for k in allr:
            allr[k].append(abs(rhos[k]))
        print(f"  seed {s}: acc={acc:.3f}  "
              + ", ".join(f"{k}={abs(rhos[k]):.3f}" for k in allr), flush=True)
    print(f"  mean train acc: {np.mean(accs):.3f}", flush=True)
    means = {k: float(np.mean(v)) for k, v in allr.items()}
    lead = max(means, key=means.get)
    print("  [molpcba] mean |rho|: "
          + ", ".join(f"{k}={means[k]:.3f}" for k in means)
          + f"   LEADER: {lead}", flush=True)


if __name__ == "__main__":
    main()
