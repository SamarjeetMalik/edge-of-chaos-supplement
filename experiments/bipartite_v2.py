#!/usr/bin/env python3
"""Bipartite test v2 (pre-registered: experiments/PREREG_bipartite_v2.md + amendment therein).

Controls-only power fix: rr4-n16 and C15 re-run at F=512, L=2560 with 32 seed groups x S=4
(v1: 8 groups x S=4), same grid, same activation, same everything else. Seeds: the v1 eight
plus 24 primes. Writes iclr_out/bipartite_followup_v2.jsonl; v1 rows are never modified.

Usage: python experiments/bipartite_v2.py GRAPH   (rr4-n16 | C15);  --analyze
"""
import json, os, sys, time
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import scaling_study as SS  # noqa: E402

EXTRA = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
SS.SEEDS = list(SS.SEEDS) + EXTRA
assert len(SS.SEEDS) == 32, len(SS.SEEDS)

GRAPHS = {"rr4-n16": nx.random_regular_graph(4, 16, seed=7), "C15": nx.cycle_graph(15)}
T = 2.66

def run(name):
    from scaling_study import field
    G = GRAPHS[name]; A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    out = os.path.join(ROOT, "iclr_out", "bipartite_followup_v2.jsonl")
    t = time.time(); r = field(A, "tanh", 512, 2560, 4, 0.98, 1.15, 48)
    r.update(graph=name, bipartite=bool(nx.is_bipartite(G)), groups_spec="32x4", secs=time.time() - t)
    with open(out, "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"{name:8s} disp {r['disp_pct']:+6.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}] groups {r['groups']}/32 {r['secs']:.0f}s", flush=True)

def analyze():
    v2 = {r["graph"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "bipartite_followup_v2.jsonl")))}
    v1 = {r["graph"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "bipartite_followup.jsonl")))}
    if len(v2) < 2:
        print("incomplete"); return
    nb = (v2["rr4-n16"], v2["C15"])                      # v2 controls
    bp = (v1["Q4"], v1["C16"])                           # v1 bipartite (carried over)
    print("controls (v2):", [(r["graph"], round(r["disp_pct"], 2), round(r["lo"], 2), round(r["hi"], 2)) for r in nb])
    print("bipartite (v1):", [(r["graph"], round(r["disp_pct"], 2), round(r["lo"], 2), round(r["hi"], 2)) for r in bp])
    if any(r["hi"] < T for r in nb):
        v = "VOID"
    elif any(r["lo"] >= T for r in bp) or nb[0]["lo"] <= bp[0]["disp_pct"] <= nb[0]["hi"] \
            or nb[1]["lo"] <= bp[1]["disp_pct"] <= nb[1]["hi"]:
        v = "FALSIFIED"
    elif all(r["hi"] < T for r in bp) and all(r["lo"] > T for r in nb):
        v = "SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    print("VERDICT (rule of PREREG_bipartite_v2.md):", v)
    res = dict(verdict=v, T=T, controls={k: [r["disp_pct"], r["lo"], r["hi"]] for k, r in v2.items()},
               bipartite_v1={k: [r["disp_pct"], r["lo"], r["hi"]] for k, r in v1.items()})
    with open(os.path.join(ROOT, "iclr_out", "bipartite_v2_verdict.json"), "w") as fh:
        json.dump(res, fh, indent=1)

if __name__ == "__main__":
    if sys.argv[1] == "--analyze":
        analyze()
    else:
        run(sys.argv[1])
