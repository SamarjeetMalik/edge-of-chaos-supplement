#!/usr/bin/env python3
"""Summarize the graph large-width study (scaling_graphs*.jsonl) against the MLP (2026-09-14).

Reports, per graph: displacement at F = 256 / 1024 / 2048 (L = 160) and at L = 640 where run;
the spectral gap (mu - lambda_2)/mu; the exploratory Spearman correlation between F = 1024
displacement and gap; and the depth test of Q4-Q6 in experiments/scaling_study.py.

Usage: python experiments/graph_largewidth.py -> iclr_out/graph_largewidth.json
"""
import glob, json, os
import numpy as np
import networkx as nx
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "iclr_out", "scaling_graphs*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    mlp = {(r["F"], r["L"]): r for r in (json.loads(l) for l in open(os.path.join(ROOT, "iclr_out", "scaling_mlp.jsonl"))) if r["act"] == "tanh"}
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    table = {}
    for r in rows:
        if r["act"] != "tanh":
            continue
        t = table.setdefault(r["graph"], {})
        t[f"F{r['F']}_L{r['L']}"] = [round(r["disp_pct"], 2), round(r["lo"], 2), round(r["hi"], 2)]
    gaps = {}
    for name in table:
        if name in G:
            A = nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode()))
            ev = np.sort(np.linalg.eigvalsh(A)); mu = np.abs(ev).max(); gaps[name] = float((mu - ev[-2]) / mu)
    print(f"{'graph':15s} {'gap':>5s} " + " ".join(f"{k:>18s}" for k in ("F256_L160", "F1024_L160", "F2048_L160", "F1024_L640", "F2048_L640")))
    for name, t in table.items():
        print(f"{name:15s} {gaps.get(name, float('nan')):5.2f} " + " ".join(
            f"{(str(t[k][0]) + ' [' + str(t[k][1]) + ',' + str(t[k][2]) + ']') if k in t else '':>18s}"
            for k in ("F256_L160", "F1024_L160", "F2048_L160", "F1024_L640", "F2048_L640")))
    print("MLP: " + " ".join(f"F{F}_L{L}={mlp[(F, L)]['disp_pct']:.2f}" for (F, L) in sorted(mlp) if F >= 256))
    xs = [(gaps[n], t["F1024_L160"][0]) for n, t in table.items() if n in gaps and "F1024_L160" in t]
    rho = spearmanr([a for a, _ in xs], [b for _, b in xs])
    print(f"exploratory Spearman(gap, F=1024 L=160 displacement) = {rho.statistic:+.2f}, p = {rho.pvalue:.3f}, n = {len(xs)}")
    depth = {n: (t["F1024_L160"], t["F1024_L640"]) for n, t in table.items() if "F1024_L160" in t and "F1024_L640" in t}
    for n, (a, b) in depth.items():
        print(f"depth test {n:15s} gap {gaps.get(n, float('nan')):.2f}: L=160 {a[0]} [{a[1]},{a[2]}] -> L=640 {b[0]} [{b[1]},{b[2]}]")
    out = dict(table=table, gaps=gaps, spearman=[float(rho.statistic), float(rho.pvalue), len(xs)],
               mlp={f"F{F}_L{L}": mlp[(F, L)]["disp_pct"] for (F, L) in mlp})
    p = os.path.join(ROOT, "iclr_out", "graph_largewidth.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
