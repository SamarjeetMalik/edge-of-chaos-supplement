#!/usr/bin/env python3
"""E-b: graphs larger than the corpus (n <= 97) (pre-registration: experiments/PREREG_eb_large_graphs.md).
Graphs (n = 256 unless noted, generated with fixed seeds): rr4-n256 (random 4-regular, non-bipartite: the MLP by Theorem 4 -- a
control), BA-n256-m2 (Barabasi-Albert), ER-n256-d8 (Erdos-Renyi, mean degree 8, largest component), WS-n256-k6 (Watts-Strogatz,
p = 0.1). F in {16, 256}, L = 640, 8 seed groups x S = 4, tanh, sigma_b = 0, graph-active ray; pooled crossing (mean of all 32
fields) with a bootstrap over groups. MLP references: the E-g pooled MLP at L = 640 (F = 16: 47.0 [45.1, 50.4];
F = 256: 8.3 [7.1, 9.9]).
Usage: python experiments/eb_large_graphs.py run --device cuda:0 | analyze
"""
import argparse, json, math, os, sys
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
SEEDS8 = [42, 7, 13, 21, 37, 55, 71, 89]
OUT = os.path.join(ROOT, "theory_out", "eb_audit")
MLP = {16: (47.0, 45.1, 50.4), 256: (8.3, 7.1, 9.9)}          # E-g pooled, MLP, L = 640 (eg_audit_analysis.json)


def graphs():
    G = {"rr4-n256": nx.random_regular_graph(4, 256, seed=7), "BA-n256-m2": nx.barabasi_albert_graph(256, 2, seed=7),
         "WS-n256-k6": nx.connected_watts_strogatz_graph(256, 6, 0.1, seed=7)}
    er = nx.gnp_random_graph(256, 8 / 255, seed=7); G["ER-n256-d8"] = er.subgraph(max(nx.connected_components(er), key=len)).copy()
    return {k: np.asarray(nx.to_numpy_array(g, nodelist=sorted(g.nodes()))) for k, g in G.items()}


def run(device):
    import finite_width as FWL
    from gpu_field import gpu_field
    os.makedirs(OUT, exist_ok=True)
    for name, A in graphs().items():
        mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 1.0 / (2 * mu)
        for F in (16, 256):
            p = os.path.join(OUT, f"{name}_F{F}.npz")
            if os.path.exists(p):
                continue
            base = FWL.ray_boundary(F); ss = np.linspace(0.97 * base, (1.8 if F == 16 else 1.3) * base, 48)
            fl = np.array([[gpu_field(A, ss, sn, 640, F, b * 7919 + r, act="tanh", device=device) for r in range(4)] for b in SEEDS8])
            np.savez(p, fields=fl, ss=ss, base=base, n=A.shape[0], bipartite=False)
            print(f"{name} (n={A.shape[0]}) F={F}: stored {fl.shape}", flush=True)       # no outcome printed while running


def analyze():
    from gpu_field import first_cross_interp
    rng = np.random.default_rng(0); res = {}
    for name in graphs():
        for F in (16, 256):
            d = np.load(os.path.join(OUT, f"{name}_F{F}.npz")); grp = d["fields"].mean(1); ss, base = d["ss"], float(d["base"])
            pct = lambda s: 100 * (s / base - 1)
            pt = pct(first_cross_interp(ss, grp.mean(0)))
            bs = pct(np.array([first_cross_interp(ss, grp[rng.integers(0, 8, 8)].mean(0)) for _ in range(4000)]))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5]); res[(name, F)] = (float(pt), float(lo), float(hi))
            print(f"{name:12s} F={F:4d}: pooled {pt:6.2f} [{lo:.2f}, {hi:.2f}]   MLP {MLP[F][0]} [{MLP[F][1]}, {MLP[F][2]}]")
    ov = lambda a, b: not (a[2] < b[1] or b[2] < a[1])
    ctrl = all(ov(res[("rr4-n256", F)], MLP[F]) for F in (16, 256))
    irr = ["BA-n256-m2", "ER-n256-d8", "WS-n256-k6"]
    conv = all(ov(res[(g, 256)], MLP[256]) for g in irr)
    small = [g for g in irr if res[(g, 16)][2] < MLP[16][1]]
    V = dict(control=("PASS" if ctrl else "FAIL"), convergence=("SUPPORTED" if conv else "REFUTED"),
             small_width=f"{len(small)}/3 irregular graphs below the MLP at F = 16 ({', '.join(small)})")
    V["verdict"] = "VOID (control)" if not ctrl else V["convergence"]
    print(V)
    json.dump(dict(rows={f"{k[0]}_F{k[1]}": v for k, v in res.items()}, verdicts=V),
              open(os.path.join(ROOT, "theory_out", "eb_large_graphs_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "analyze"]); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); run(a.device) if a.mode == "run" else analyze()
