#!/usr/bin/env python3
"""Pre-registered test: bipartite regular graphs are displaced O(1/F), not O(F^-1/2) (2026-09-14, review round 5).

Written and committed BEFORE any full-network run of these graphs.

Derivation (theory/reduced_chain.py; scratch check in the round-5 notes). For a d-regular graph with
node-uniform input the state is node-uniform and the tangent splits into eigen-blocks (Theorem 2, Step 1).
The +d block sees the same matrix M_d = sigma_s W_s + sigma_n d W_n as the state, so the channel pairs
(z_a, u_a) are correlated exactly as in the MLP; stationary state-tangent alignment then contributes the
-1/F that, through the double root, gives log g_x - log g_lin(F) = sqrt(3/F)(1 + o(1)) for tanh.
If the graph is bipartite it also has eigenvalue -d. That block's increment uses
M_-d = sigma_s W_s - sigma_n d W_n, whose correlation with M_d is beta = (sigma_s^2 - sigma_n^2 d^2)/g
(= 1/2 on the graph-active ray near the crossing). Alignment in that block is contracted by beta every
layer, stays O(1/F), and its effect on the exponent is O(q/F) = o(1/F). The -d block therefore crosses at
log g - log g_lin(F) = O(1/F) (exact chain: F * that = 7.6, 6.5, 5.9 at F = 64, 256, 1024), and the top
exponent of the graph is the maximum over blocks, so the whole graph crosses there.
Prediction in the ray displacement over C_lin(F): bipartite ~ 4/F (about 1.7% at F = 256, 0.4% at
F = 1024) against ~ 2/sqrt(3F) for non-bipartite regular graphs and MLPs (about 7% and 3.6%).

Design: three matched pairs, node-uniform input (H0 = ones), graph-active ray, tanh, sigma_b = 0,
L = 640, 8 seed groups, S = 8 (F <= 256) or 4 (F = 1024), interpolated first sign change on a grid
[lo, hi] x exact baseline with 48 points, identical grids within a pair:
    hypercube Q4 (n 16, d 4, bipartite)   vs  random 4-regular n 16 (seed 7, not bipartite)
    cycle C16    (d 2, bipartite)          vs  cycle C15 (d 2, not bipartite)
    K_{4,4}      (n 8, d 4, bipartite)     vs  K5 (d 4, not bipartite)
F in {64, 256, 1024}; grids F=64 [0.97, 1.5], F=256 [0.97, 1.25], F=1024 [0.98, 1.12]. Linear control on Q4
at F = 256.

DECISION RULE (primary, F = 1024):
  SUPPORTED  if in every pair the bipartite graph's 95% CI upper bound lies below the non-bipartite mean
             AND the bipartite mean is at most half the non-bipartite mean;
  FALSIFIED  if in any pair the bipartite mean lies inside the non-bipartite graph's 95% CI;
  otherwise INCONCLUSIVE. F = 256 is reported as secondary, same comparisons, no separate verdict.
A pair whose non-bipartite graph has no resolved crossing (CI including 0) is void and reported as such.

Usage: python experiments/bipartite_test.py PAIR   (PAIR in Q4 C16 K44 linear) -> iclr_out/bipartite_<PAIR>.jsonl
"""
import json, os, sys, time
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from scaling_study import field  # noqa: E402  (same estimator as the width study)

PAIRS = {
    "Q4": (("Q4", nx.hypercube_graph(4)), ("rr4-n16", nx.random_regular_graph(4, 16, seed=7))),
    "C16": (("C16", nx.cycle_graph(16)), ("C15", nx.cycle_graph(15))),
    "K44": (("K44", nx.complete_bipartite_graph(4, 4)), ("K5", nx.complete_graph(5))),
}
GRID = {64: (0.97, 1.5), 256: (0.97, 1.25), 1024: (0.98, 1.12)}

def main():
    which = sys.argv[1]
    out = os.path.join(ROOT, "iclr_out", f"bipartite_{which}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {(r["graph"], r["act"], r["F"]) for r in map(json.loads, open(out))}
    if which == "linear":
        jobs = [("Q4", nx.hypercube_graph(4), "linear", 256, (0.95, 1.05))]
    else:
        jobs = [(name, G, "tanh", F, GRID[F]) for F in (64, 256, 1024) for name, G in PAIRS[which]]
    for name, G, act, F, (lo, hi) in jobs:
        if (name, act, F) in done:
            continue
        assert nx.is_regular(G)
        A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
        t = time.time()
        r = field(A, act, F, 640, 8 if F <= 256 else 4, lo, hi, 48)
        r.update(graph=name, bipartite=bool(nx.is_bipartite(G)), secs=time.time() - t)
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"{name:8s} bip={r['bipartite']!s:5s} {act:6s} F={F:5d} disp {r['disp_pct']:+6.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}]"
              f" groups {r['groups']}/8 {r['secs']:.0f}s", flush=True)

if __name__ == "__main__":
    main()
