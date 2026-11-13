#!/usr/bin/env python3
"""Follow-up bipartite test at adequate depth (2026-09-14, review round 5). Committed BEFORE running.

Why a follow-up. The primary test (experiments/bipartite_test.py) used L = 640. At F = 1024 its first completed pair
(K44 1.08% [0.45, 1.74] vs K5 1.93% [0.61, 3.54]) triggers that rule's FALSIFIED clause because the non-bipartite
partner itself reads far below its exact quenched crossing (3.71%): L = 640 is too shallow at F = 1024 (the MLP at
L = 640 also reads 2.09%). The primary verdict is reported as its rule dictates; this follow-up does not replace it.
It asks the same question with depth adequate for the width and with the exact-chain predictions as the reference
rather than a noisy partner.

Predictions (exact chain, fixed before this run): at F = 512 the quenched crossing is displaced 0.92% over
C_lin(F) for a bipartite regular graph (theory_out/reduced_chain_true_bip512.json) and 5.32% for an MLP or a
non-bipartite regular graph (theory_out/reduced_chain_true_table.json).

Design: Q4 and C16 (bipartite), rr4-n16 (seed 7) and C15 (non-bipartite); node-uniform input; graph-active ray;
tanh; sigma_b = 0; F = 512; L = 2560; S = 4; 8 seed groups; 48-point grid [0.98, 1.15] x exact baseline.
Threshold T = 2.66% (half the non-bipartite prediction).
DECISION RULE
  VOID         if either non-bipartite CI upper bound is below T (controls do not resolve their displacement);
  SUPPORTED    if both bipartite CI upper bounds are below T and both non-bipartite CI lower bounds are above T;
  FALSIFIED    if either bipartite CI lower bound is at or above T, or either bipartite mean lies inside its
               partner's CI (Q4 with rr4-n16, C16 with C15);
  INCONCLUSIVE otherwise.
Usage: python experiments/bipartite_followup.py GRAPH   (Q4 | C16 | rr4-n16 | C15);  --analyze
"""
import json, os, sys, time
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
GRAPHS = {"Q4": nx.hypercube_graph(4), "C16": nx.cycle_graph(16), "rr4-n16": nx.random_regular_graph(4, 16, seed=7), "C15": nx.cycle_graph(15)}
T = 2.66

def run(name):
    from scaling_study import field
    G = GRAPHS[name]; A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    out = os.path.join(ROOT, "iclr_out", "bipartite_followup.jsonl")
    t = time.time(); r = field(A, "tanh", 512, 2560, 4, 0.98, 1.15, 48)
    r.update(graph=name, bipartite=bool(nx.is_bipartite(G)), secs=time.time() - t)
    with open(out, "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"{name:8s} bip={r['bipartite']!s:5s} F=512 L=2560 disp {r['disp_pct']:+6.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}] groups {r['groups']}/8 {r['secs']:.0f}s", flush=True)

def analyze():
    R = {r["graph"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "bipartite_followup.jsonl")))}
    if len(R) < 4:
        print("incomplete"); return
    nb, bp = (R["rr4-n16"], R["C15"]), (R["Q4"], R["C16"])
    if any(r["hi"] < T for r in nb):
        v = "VOID"
    elif any(r["lo"] >= T for r in bp) or R["rr4-n16"]["lo"] <= R["Q4"]["disp_pct"] <= R["rr4-n16"]["hi"] \
            or R["C15"]["lo"] <= R["C16"]["disp_pct"] <= R["C15"]["hi"]:
        v = "FALSIFIED"
    elif all(r["hi"] < T for r in bp) and all(r["lo"] > T for r in nb):
        v = "SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    for k, r in R.items():
        print(f"{k:8s} {r['disp_pct']:5.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
    print("follow-up verdict:", v)
    json.dump(dict(rows={k: [r["disp_pct"], r["lo"], r["hi"]] for k, r in R.items()}, verdict=v, T=T),
              open(os.path.join(ROOT, "iclr_out", "bipartite_followup.json"), "w"), indent=1)

if __name__ == "__main__":
    analyze() if sys.argv[1] == "--analyze" else run(sys.argv[1])
