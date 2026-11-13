#!/usr/bin/env python3
"""E3b: boundary-layer universality, replication with the exact reference (pre-registration: experiments/PREREG_e3b_layer.md).

Differences from E3 (e3_layer.py), all fixed before running:
  * reference = the exact two-state chain (exact in law for the MLP; reduced_chain.step), 64 seeds, same (F, x, burn-in, window)
    and the same estimator form (time average of log(g B / F) per layer = 2 chi; time average of rho^2);
  * NEW graph instances (generator seed 5, not 3) of the same seven families, plus the same out-of-scope probe;
  * INDEPENDENT seeds for every graph (no common random numbers across graphs), 32 per (graph, F).
Graph arms reuse e3_layer.run_one unchanged.
Usage: python experiments/e3b_layer.py graphs | time | run [--procs 180] | analyze

Note added 2026-11-11 (analysis code only; no rule changed). `analyze` now reads the per-seed files in sorted order and
stops if there are none. Before, it read them in directory order, so the bootstrap interval ends depended on the machine,
and with no files it printed SUPPORTED for 0 of 0 graphs and overwrote the stored analysis. theory_out/e3b_layer_analysis.json
is the original output of 2026-09-25 (directory order). Re-running `analyze` on the shipped per-seed files gives the same
verdict (6 of 6 at F = 256) and the same point estimates; interval ends differ from the stored ones by less than 0.004. One
flag changes: sbm2 at F = 64 has H1 False in the stored file (lower end -0.1001) and True on re-analysis (-0.0998). The
F = 64 cells do not enter the verdict. Over 200 independent bootstrap draws every in-scope F = 256 cell passes every time;
at F = 64 er6 never passes, ba3 and plc always pass, and sbm2, ws4 and ba2 pass in 38%, 35% and 82% of draws.
"""
import json, math, os, sys
import numpy as np
import networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "theory"))
import e3_layer as E3

OUT = os.path.join(ROOT, "theory_out", "e3b_layer")
WIDTHS, XS = E3.WIDTHS, E3.XS
GSEEDS, CSEEDS, SEED0 = 32, 64, 120000
GEN_SEED = 5


def graphs():
    N = E3.N
    gs = {
        "er6": E3._giant(nx.erdos_renyi_graph(N, 6 / (N - 1), seed=GEN_SEED)),
        "ws4": nx.connected_watts_strogatz_graph(N, 4, 0.2, seed=GEN_SEED),
        "sbm2": E3._giant(nx.stochastic_block_model([N // 2, N // 2], [[10 / 24, 2 / 24], [2 / 24, 10 / 24]], seed=GEN_SEED)),
        "geo": E3._giant(nx.random_geometric_graph(N, math.sqrt(8 / (math.pi * N)), seed=GEN_SEED)),
        "ba2": nx.barabasi_albert_graph(N, 2, seed=GEN_SEED),
        "ba3": nx.barabasi_albert_graph(N, 3, seed=GEN_SEED),
        "plc": nx.powerlaw_cluster_graph(N, 2, 0.3, seed=GEN_SEED),
        "star-tri": nx.convert_node_labels_to_integers(nx.compose(nx.star_graph(N - 1), nx.Graph([(1, 2)]))),
    }
    out = {}
    for k, G in gs.items():
        assert nx.is_connected(G) and not nx.is_bipartite(G), k
        out[k] = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    return out


def chain_ref(a):
    """Exact chain (MLP), one seed: time averages of 2F chi (= F * mean log(g B/F)) and rho^2 over the same window as the graphs."""
    F, seed = a
    import reduced_chain as RC
    phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(seed); G = len(XS)
    g = E3.glin(F) * np.exp(np.asarray(XS) / F); q = np.full(G, g.mean()); rho = np.zeros(G)
    burn, L = E3.CFG["BURNU"] * F, E3.CFG["TU"] * F; lg = np.zeros(G); r2 = np.zeros(G)
    for l in range(burn + L):
        if l >= burn:
            r2 += rho * rho
        r = RC.step(q, rho, g, F, 0.0, rng, phi, dphi)
        if l >= burn:
            lg += np.log(g * r["B"] / F)
        q, rho = r["q"], r["rho"]
    return dict(graph="chain", F=F, seed=seed, x=list(XS), chi2F=(F * lg / L).tolist(), rho2=(r2 / L).tolist())


def tasks():
    Gs = graphs(); t = []
    for F in sorted(WIDTHS, reverse=True):
        for gi, (name, A) in enumerate(Gs.items()):
            for k in range(GSEEDS):
                t.append(("graph", (name, A, F, SEED0 + 100000 * (gi + 1) + 1000 * WIDTHS.index(F) + k, "tanh", XS)))
        for k in range(CSEEDS):
            t.append(("chain", (F, SEED0 + 1000 * WIDTHS.index(F) + k)))
    return t


def _do(item):
    kind, a = item
    return E3.run_one(a) if kind == "graph" else chain_ref(a)


def run(procs):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    def fname(kind, a):
        return f"{a[0]}_F{a[2]}_s{a[3]}.json" if kind == "graph" else f"chain_F{a[0]}_s{a[1]}.json"
    todo = [it for it in tasks() if not os.path.exists(os.path.join(OUT, fname(*it)))]
    with get_context("fork").Pool(procs) as P:
        for r in P.imap_unordered(_do, todo, chunksize=1):
            json.dump(r, open(os.path.join(OUT, f"{r['graph']}_F{r['F']}_s{r['seed']}.json"), "w"))
            print(f"stored {r['graph']} F={r['F']} seed={r['seed']}", flush=True)


def analyze():
    """Registered analysis: see PREREG_e3b_layer.md (same rules as E3, reference = exact chain)."""
    import glob
    Gs = graphs(); st = {k: E3.spectrum_stats(A) for k, A in Gs.items()}
    files = sorted(glob.glob(os.path.join(OUT, "*.json")))   # sorted (2026-11-11): directory order made the bootstrap ends machine-dependent
    if not files:                                            # with no inputs the verdict rule below would read 0/0 as SUPPORTED
        raise SystemExit(f"no per-seed outputs in {OUT}; they ship with the supplement, or run `e3b_layer.py run` first")
    R = [json.load(open(p)) for p in files]; rng = np.random.default_rng(0)
    arr = lambda g, F, key: np.array([r[key] for r in R if r["graph"] == g and r["F"] == F])
    def diffci(a, b):
        d = a.mean(0) - b.mean(0)
        bs = np.array([a[rng.integers(0, len(a), len(a))].mean(0) - b[rng.integers(0, len(b), len(b))].mean(0) for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); return d, lo, hi
    out = {"spectra": st, "cells": {}}; vc = {}
    for F in WIDTHS:
        cc, cr = arr("chain", F, "chi2F"), arr("chain", F, "rho2")
        for g in Gs:
            c, r2 = arr(g, F, "chi2F"), arr(g, F, "rho2")
            if not len(c):
                continue
            dc, lc, hc = diffci(c, cc); dr, lr, hr = diffci(r2, cr)
            H1 = bool(np.all((lc >= -0.1) & (hc <= 0.1))); H2 = bool(np.all((lr >= -0.05) & (hr <= 0.05)))
            R1 = bool(np.any((lc > 0.1) | (hc < -0.1)))
            out["cells"][f"{g}_F{F}"] = dict(d_chi=[dc.tolist(), lc.tolist(), hc.tolist()], d_rho2=[dr.tolist(), lr.tolist(), hr.tolist()],
                                           H1=H1, H2=H2, R1=R1)
            if F == 256 and g not in E3.PROBES and st[g]["gap"] <= E3.GAP_MAX:
                vc[g] = (H1 and H2, R1)
            print(f"F={F:4d} {g:9s} gap={st[g]['gap']:.2f} pi4={st[g]['pi4']:.3f} | d(2F chi) " +
                  " ".join(f"{d:+.3f}[{a:+.2f},{b:+.2f}]" for d, a, b in zip(dc, lc, hc)) + f" | H1 {H1} H2 {H2}", flush=True)
    m = len(vc); n_ok = sum(v[0] for v in vc.values()); n_ref = sum(v[1] for v in vc.values())
    V = "SUPPORTED" if n_ok >= m - 1 else ("REFUTED" if n_ref >= 3 else "INCONCLUSIVE")
    out.update(in_scope=sorted(vc), n_equivalent_F256=n_ok, n_refuting_F256=n_ref, verdict=V)
    print(f"verdict {V}: {n_ok}/{m} in-scope graphs equivalent to the exact chain at F = 256; {n_ref} refute")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e3b_layer_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "graphs":
        for k, A in graphs().items():
            print(k, E3.spectrum_stats(A))
    elif mode == "time":
        import time
        E3.CFG.update(TU=2, BURNU=0)
        for F in WIDTHS:
            t = time.time(); chain_ref((F, 1)); dt = time.time() - t
            print(f"chain F={F}: {dt / (2 * F) * 1e3:.3f} ms/layer -> one seed {dt / (2 * F) * 450 * F / 60:.1f} min")
    elif mode == "run":
        run(procs)
    else:
        analyze()
