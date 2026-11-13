#!/usr/bin/env python3
"""Bipartite test v3 (pre-registered: experiments/PREREG_bipartite_v3.md), run on the GPU server.

Bipartite arm at matched power: Q4 and C16 at F=512, L=2560, S=4, 32 seed groups (v2's seed set).
Controls are v2's and are not re-run. Writes iclr_out/bipartite_v3.jsonl; earlier rows untouched.

Usage: python experiments/bipartite_v3.py GRAPH   (Q4 | C16);  --analyze
"""
import json, os, platform, sys, time
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import scaling_study as SS  # noqa: E402

EXTRA = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
SS.SEEDS = list(SS.SEEDS) + EXTRA
assert len(SS.SEEDS) == 32, len(SS.SEEDS)

GRAPHS = {"Q4": nx.hypercube_graph(4), "C16": nx.cycle_graph(16)}
CHAIN_PRED = 0.92   # theory_out/reduced_chain_true_bip512.json, fixed before v1
T = 2.66

def run(name):
    from scaling_study import field
    G = GRAPHS[name]; A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    t = time.time(); r = field(A, "tanh", 512, 2560, 4, 0.98, 1.15, 48)
    r.update(graph=name, bipartite=bool(nx.is_bipartite(G)), groups_spec="32x4",
             platform="the GPU server:" + platform.node(), secs=time.time() - t)
    with open(os.path.join(ROOT, "iclr_out", "bipartite_v3.jsonl"), "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"{name:5s} disp {r['disp_pct']:+6.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}] "
          f"groups {r['groups']}/32 {r['secs']:.0f}s", flush=True)

def analyze():
    v3 = {r["graph"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "bipartite_v3.jsonl")))}
    v2 = {r["graph"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "bipartite_followup_v2.jsonl")))}
    if len(v3) < 2:
        print("incomplete:", sorted(v3)); return
    Q4, C16, rr4, C15 = v3["Q4"], v3["C16"], v2["rr4-n16"], v2["C15"]
    for r in (Q4, C16):
        print(f"{r['graph']:5s} {r['disp_pct']:5.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  groups {r['groups']}/32")
    if min(Q4["groups"], C16["groups"]) < 30:
        quant = qual = "VOID"
    else:
        quant = "SUPPORTED" if all(r["lo"] <= CHAIN_PRED <= r["hi"] for r in (Q4, C16)) else "REFUTED"
        if (rr4["lo"] <= Q4["disp_pct"] <= rr4["hi"]) or (C15["lo"] <= C16["disp_pct"] <= C15["hi"]):
            qual = "FALSIFIED"
        elif all(r["hi"] < T for r in (Q4, C16)) and all(r["lo"] > T for r in (rr4, C15)):
            qual = "SUPPORTED"
        else:
            qual = "INCONCLUSIVE"
    print(f"QUANTITATIVE (CI contains chain {CHAIN_PRED}%): {quant}")
    print(f"QUALITATIVE  (class separation, T={T}%):        {qual}")
    json.dump(dict(quantitative=quant, qualitative=qual, chain_pred=CHAIN_PRED, T=T,
                   bipartite_v3={k: [r["disp_pct"], r["lo"], r["hi"], r["groups"]] for k, r in v3.items()},
                   controls_v2={k: [r["disp_pct"], r["lo"], r["hi"]] for k, r in v2.items()}),
              open(os.path.join(ROOT, "iclr_out", "bipartite_v3_verdict.json"), "w"), indent=1)

if __name__ == "__main__":
    analyze() if sys.argv[1] == "--analyze" else run(sys.argv[1])
