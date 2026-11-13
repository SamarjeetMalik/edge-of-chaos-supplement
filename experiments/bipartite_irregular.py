#!/usr/bin/env python3
"""Irregular bipartite test (pre-registered: experiments/PREREG_bipartite_irregular.md). CUDA, float64.

Usage: python experiments/bipartite_irregular.py GRAPH --device cuda:0    (GRAPH: NCI1-g2 | NCI1-g1 | PTC_MR-g1 | MUTAG-g2)
       python experiments/bipartite_irregular.py --analyze
"""
import argparse, json, os, sys
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gpu_field import run  # noqa: E402

EXTRA = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89] + EXTRA
PAIRS = [("NCI1-g2", "NCI1-g1"), ("PTC_MR-g1", "MUTAG-g2")]
OUT = os.path.join(ROOT, "iclr_out", "bipartite_irregular.jsonl")

def corpus(name):
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    return nx.from_graph6_bytes(G[name]["g6"].encode())

def analyze():
    R = {r["graph"]: r for r in map(json.loads, open(OUT))}
    need = [g for p in PAIRS for g in p]
    if any(g not in R for g in need):
        print("incomplete:", [g for g in need if g not in R]); return
    verdicts = []
    for b, nb in PAIRS:
        B, N = R[b], R[nb]
        print(f"{b:10s} {B['disp_pct']:5.2f} [{B['lo']:.2f}, {B['hi']:.2f}]   vs   {nb:10s} {N['disp_pct']:5.2f} [{N['lo']:.2f}, {N['hi']:.2f}]")
        if N["lo"] <= 0:
            verdicts.append("VOID")
        elif N["lo"] <= B["disp_pct"] <= N["hi"]:
            verdicts.append("REFUTED")
        elif B["hi"] < N["disp_pct"] and B["disp_pct"] <= 0.5 * N["disp_pct"]:
            verdicts.append("SUPPORTED")
        else:
            verdicts.append("INCONCLUSIVE")
    v = ("VOID" if all(x == "VOID" for x in verdicts) else "REFUTED" if "REFUTED" in verdicts
         else "SUPPORTED" if all(x == "SUPPORTED" for x in verdicts) else "INCONCLUSIVE")
    print("per pair:", verdicts, "| VERDICT:", v)
    json.dump(dict(verdict=v, per_pair=dict(zip([p[0] for p in PAIRS], verdicts)),
                   rows={k: [r["disp_pct"], r["lo"], r["hi"], r["groups"]] for k, r in R.items()}),
              open(os.path.join(ROOT, "iclr_out", "bipartite_irregular_verdict.json"), "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("graph", nargs="?"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze()
    else:
        H = corpus(a.graph)
        run(a.graph, np.asarray(nx.to_numpy_array(H, nodelist=sorted(H.nodes()))), 512, 2560, 4, 32,
            0.98, 1.22, 64, "tanh", a.device, OUT, SEEDS)
