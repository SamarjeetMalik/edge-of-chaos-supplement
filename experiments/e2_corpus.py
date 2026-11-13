#!/usr/bin/env python3
"""E2: the zero-bias width law on a larger graph corpus (pre-registration: experiments/PREREG_e2_corpus.md).

Graphs:
- the 65-graph corpus already in the repo (e8_out/e8_corpus.json, n = 8..97), non-bipartite and non-regular ones only;
- seven new non-bipartite synthetic families at n in {128, 256, 500}: Barabasi-Albert (m = 2, 3), Erdos-Renyi (mean degree 6,
  giant component), Watts-Strogatz (k = 4, p = 0.2), a two-block SBM, a random geometric graph and a power-law cluster graph;
- three bipartite families (random tree, 2-D grid, BA m = 1), reported descriptively only, because their fields are flat near
  C_lin and a crossing is ill-conditioned (E-f, E-d).
Estimator: ed_reimpl.chi_graph (independent Benettin, tanh, sigma_b = 0, node-uniform input, graph-active ray), common random
numbers across the gain grid within a field, L = 400 with 100 burn-in layers. Grid: 20 gains in s = nu sqrt(F/3) in [0, 3.5].
Pooled crossing: the mean of 64 fields, then the first sign change by interpolation, with a 2000-resample bootstrap over fields.
Usage: python experiments/e2_corpus.py graphs | time | run [--procs 180] | analyze
"""
import json, math, os, sys
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
WIDTHS = (16, 32, 64, 128, 256)
S_GRID = np.linspace(0.0, 3.5, 20)
FIELDS, L, BURN, SEED0 = 64, 400, 100, 70000
OUT = os.path.join(ROOT, "theory_out", "e2_corpus")
NEW_FAMILIES = ("ba2", "ba3", "er6", "ws4", "sbm2", "geo", "plc")
BIP_FAMILIES = ("tree", "grid", "ba1")
SIZES = (128, 256, 500)


def _giant(G):
    return nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())


def make(fam, n, seed=1):
    if fam == "ba2": return nx.barabasi_albert_graph(n, 2, seed=seed)
    if fam == "ba3": return nx.barabasi_albert_graph(n, 3, seed=seed)
    if fam == "er6": return _giant(nx.erdos_renyi_graph(n, 6 / (n - 1), seed=seed))
    if fam == "ws4": return nx.connected_watts_strogatz_graph(n, 4, 0.2, seed=seed)
    if fam == "sbm2":
        a = n // 2; return _giant(nx.stochastic_block_model([a, n - a], [[10 / a, 2 / a], [2 / a, 10 / a]], seed=seed))
    if fam == "geo": return _giant(nx.random_geometric_graph(n, math.sqrt(6 / (math.pi * n)), seed=seed))
    if fam == "plc": return nx.powerlaw_cluster_graph(n, 2, 0.3, seed=seed)
    if fam == "tree": return nx.random_labeled_tree(n, seed=seed) if hasattr(nx, "random_labeled_tree") else nx.random_tree(n, seed=seed)
    if fam == "grid":
        k = int(round(math.sqrt(n))); return nx.convert_node_labels_to_integers(nx.grid_2d_graph(k, k))
    if fam == "ba1": return nx.barabasi_albert_graph(n, 1, seed=seed)
    raise ValueError(fam)


def corpus():
    """Returns {name: (family, adjacency, bipartite)}; regular graphs are dropped (they reduce to the MLP)."""
    out = {}
    for r in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]:
        G = nx.from_graph6_bytes(r["g6"].encode())
        if not nx.is_connected(G) or len({d for _, d in G.degree()}) == 1:
            continue
        out[r["graph"]] = ("legacy", nx.to_numpy_array(G), nx.is_bipartite(G))
    for fam in NEW_FAMILIES + BIP_FAMILIES:
        for n in SIZES:
            G = make(fam, n)
            if len({d for _, d in G.degree()}) == 1:
                continue
            out[f"{fam}-n{n}"] = (fam, nx.to_numpy_array(G, nodelist=sorted(G.nodes())), nx.is_bipartite(G))
    return out


def gains(F):
    import ed_reimpl as E
    return [E.glin(F) * math.exp(s * math.sqrt(3 / F)) for s in S_GRID]


_C = {}


def _field(a):
    name, F, k = a
    import ed_reimpl as E
    if not _C:
        _C.update(corpus())
    E.LBURN = BURN
    return name, F, k, (E.chi_graph((_C[name][1], gains(F), F, L, 0.0, "tanh", SEED0 + k)) * 2 * F).tolist()


def run(procs):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True); C = corpus()
    cells = [(n, F) for F in sorted(WIDTHS, reverse=True) for n in sorted(C, key=lambda x: -len(C[x][1]))
             if not os.path.exists(os.path.join(OUT, f"{n}_F{F}.npz"))]
    tasks = [(n, F, k) for n, F in cells for k in range(FIELDS)]; got = {c: {} for c in cells}
    with get_context("fork").Pool(procs) as P:
        for n, F, k, y in P.imap_unordered(_field, tasks, chunksize=1):
            got[(n, F)][k] = y
            if len(got[(n, F)]) == FIELDS:
                np.savez(os.path.join(OUT, f"{n}_F{F}.npz"), fields=np.array([got[(n, F)][j] for j in range(FIELDS)]))
                print(f"stored {n} F={F}", flush=True); del got[(n, F)]


def cross(m):
    for i in range(len(S_GRID) - 1):
        if m[i] < 0 <= m[i + 1]:
            return float(S_GRID[i] - m[i] * (S_GRID[i + 1] - S_GRID[i]) / (m[i + 1] - m[i]))
    return float("nan")


def analyze():
    """Registered analysis: see PREREG_e2_corpus.md."""
    C = corpus(); rng = np.random.default_rng(0); res = {}
    for name, (fam, A, bip) in C.items():
        for F in WIDTHS:
            p = os.path.join(OUT, f"{name}_F{F}.npz")
            if not os.path.exists(p):
                continue
            Y = np.load(p)["fields"]
            b = np.array([cross(Y[rng.integers(0, len(Y), len(Y))].mean(0)) for _ in range(2000)])
            res[(name, F)] = dict(fam=fam, bip=bool(bip), s=cross(Y.mean(0)), boots=b)
    fams = sorted({v["fam"] for v in res.values() if not v["bip"]}); out = {"families": {}}; allok = True
    x = np.log(WIDTHS)
    for fam in fams:
        names = sorted({n for (n, F), v in res.items() if v["fam"] == fam and not v["bip"]})
        def famD(i=None):
            vals = []
            for F in WIDTHS:
                ss = [(res[(n, F)]["s"] if i is None else res[(n, F)]["boots"][i]) for n in names if (n, F) in res]
                ss = [v for v in ss if np.isfinite(v) and v > 0]
                vals.append(np.mean(ss) * math.sqrt(3 / F) if ss else float("nan"))
            return np.array(vals)
        pt = famD(); slope = float(np.polyfit(x, np.log(pt), 1)[0]) if np.all(np.isfinite(pt)) else float("nan")
        bs = [famD(i) for i in range(2000)]; sl = [np.polyfit(x, np.log(b), 1)[0] for b in bs if np.all(np.isfinite(b)) and np.all(b > 0)]
        lo, hi = (np.percentile(sl, [2.5, 97.5]) if sl else (float("nan"), float("nan")))
        ok = bool(-0.8 <= slope <= -0.4 and hi < 0 and lo > -1)
        allok &= ok
        out["families"][fam] = dict(n_graphs=len(names), slope=[slope, float(lo), float(hi)], H1=ok, valid_boots=len(sl))
        print(f"{fam:8s} ({len(names):2d} graphs): slope {slope:+.3f} [{lo:+.3f}, {hi:+.3f}]  H1 {'pass' if ok else 'FAIL'}", flush=True)
    sds = []
    for F in WIDTHS:
        ss = [v["s"] for (n, FF), v in res.items() if FF == F and not v["bip"] and np.isfinite(v["s"])]
        sds.append(np.std(ss, ddof=1))
    sl_sd = float(np.polyfit(x, np.log(sds), 1)[0])
    names_nb = sorted({n for (n, F), v in res.items() if not v["bip"]})
    bsd = []
    for _ in range(2000):
        pick = rng.choice(names_nb, len(names_nb))
        sd = [np.std([res[(n, F)]["s"] for n in pick if (n, F) in res and np.isfinite(res[(n, F)]["s"])], ddof=1) for F in WIDTHS]
        bsd.append(np.polyfit(x, np.log(sd), 1)[0])
    lo2, hi2 = np.percentile(bsd, [2.5, 97.5]); H2 = bool(hi2 < 0)
    print(f"H2 between-graph SD of s_x vs F: slope {sl_sd:+.3f} [{lo2:+.3f}, {hi2:+.3f}] -> {'pass' if H2 else 'FAIL'}")
    refuted = any(v["slope"][1] >= 0 or v["slope"][2] <= -1 for v in out["families"].values() if np.isfinite(v["slope"][0]))
    V = "SUPPORTED" if allok and H2 else ("REFUTED" if refuted else "INCONCLUSIVE")
    print(f"verdict {V}")
    out.update(H2=dict(slope=[sl_sd, float(lo2), float(hi2)], ok=H2), verdict=V,
               bipartite={f"{n}_F{F}": v["s"] for (n, F), v in res.items() if v["bip"]})
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e2_corpus_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "graphs":
        C = corpus(); from collections import Counter
        print(len(C), "graphs;", sum(not v[2] for v in C.values()), "non-bipartite;", Counter(v[0] for v in C.values()))
        print("n range", min(len(v[1]) for v in C.values()), max(len(v[1]) for v in C.values()))
    elif mode == "time":
        import time, ed_reimpl as E
        C = corpus(); E.LBURN = BURN
        for nm in ("ba3-n500", "er6-n256", "ws4-n128"):
            for F in (64, 256):
                t = time.time(); E.chi_graph((C[nm][1], gains(F), F, 20, 0.0, "tanh", 1)); dt = (time.time() - t) / 20
                print(f"{nm} F={F}: {dt*1e3:.1f} ms/layer -> field {dt*L:.0f} s")
    elif mode == "run":
        run(procs)
    else:
        analyze()
