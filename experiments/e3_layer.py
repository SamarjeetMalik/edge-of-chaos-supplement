#!/usr/bin/env python3
"""E3: boundary-layer universality on irregular graphs (pre-registration: experiments/PREREG_e3_layer_universality.md).

Near the linearized boundary the state and tangent of a message-passing network collapse onto the top eigenvector v of A, and to
cubic order the network is an MLP whose cubic Taylor coefficient is multiplied by pi4 = sum_i v_i^4. That factor cancels from every
scale-free quantity, so Theorem 5 (proved for MLPs and regular graphs) should hold on any connected non-bipartite graph with a
spectral gap, at the same (F, x), with the state variance rescaled by 1/pi4.

Measured at log g = log g_lin(F) + x/F on the graph-active ray (sigma_n = 1/(2 mu_max), sigma_s^2 = g - 1/4; common random numbers
across x within a seed; state H0 = 1, tangent random; independent Benettin, tangent renormalized every layer):
  chi2F  2F x (time-averaged log tangent growth)        prediction: equal to the MLP's at the same (F, x)
  rho2   time average of cos^2(H, V)                    prediction: equal to the MLP's at the same (F, x)
  qz     time average of F * g ||H||^2 / F               prediction: pi4 * 2 * qz / x -> 1 (tanh, 6|a| = 2)
The MLP reference is the same code with A = [[2]] (sigma_n mu = 1/2, so the gain is g).
Usage: python experiments/e3_layer.py graphs | time | run [--procs 180] | analyze
"""
import json, math, os, sys
import numpy as np
import networkx as nx
from scipy.special import digamma

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "theory_out", "e3_layer")
WIDTHS = (64, 256)
XS = (0.25, 0.6, 1.0, 2.0, 4.0)
SEEDS, LIN_SEEDS, SEED0 = 16, 8, 81000
CFG = {"TU": 400, "BURNU": 50}      # averaging window and burn-in, in units of F layers
GAP_MAX = 0.9          # graphs with |mu_2|/mu_1 > GAP_MAX are outside the hypothesis: reported, not in the verdict
PROBES = ("star-tri",)  # declared out-of-scope probe (nearly bipartite: an eigenvalue near -mu_max)
N = 48


def glin(F):
    return math.exp(-(digamma(F / 2) - math.log(F / 2)))


def _giant(G):
    return nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())


def graphs():
    """name -> adjacency. Fixed seeds; every graph is checked connected and non-bipartite, and its spectrum is recorded."""
    gs = {
        "er6": _giant(nx.erdos_renyi_graph(N, 6 / (N - 1), seed=3)),
        "ws4": nx.connected_watts_strogatz_graph(N, 4, 0.2, seed=3),
        "sbm2": _giant(nx.stochastic_block_model([N // 2, N // 2], [[10 / 24, 2 / 24], [2 / 24, 10 / 24]], seed=3)),
        "geo": _giant(nx.random_geometric_graph(N, math.sqrt(8 / (math.pi * N)), seed=3)),
        "ba2": nx.barabasi_albert_graph(N, 2, seed=3),
        "ba3": nx.barabasi_albert_graph(N, 3, seed=3),
        "plc": nx.powerlaw_cluster_graph(N, 2, 0.3, seed=3),
        "star-tri": nx.convert_node_labels_to_integers(nx.compose(nx.star_graph(N - 1), nx.Graph([(1, 2)]))),
    }
    out = {"mlp": np.array([[2.0]])}
    for k, G in gs.items():
        assert nx.is_connected(G) and not nx.is_bipartite(G), k
        out[k] = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    return out


def spectrum_stats(A):
    w, U = np.linalg.eigh(A); i = np.argmax(np.abs(w)); v = U[:, i] * np.sign(U[:, i].sum() or 1)
    other = np.delete(np.abs(w), i)
    return dict(n=int(A.shape[0]), mu=float(abs(w[i])), gap=float(other.max() / abs(w[i])) if other.size else 0.0,
                pi4=float((v ** 4).sum()), r6=float((v ** 6).sum() / (v ** 4).sum() ** 2),
                dmax_over_mean=float(A.sum(1).max() / A.sum(1).mean()))


def run_one(a):
    """One (graph, F, seed): time averages for every x (common random numbers). act = 'tanh' or 'linear' (control)."""
    name, A, F, seed, act, xs = a
    rng = np.random.default_rng(seed); n = A.shape[0]; mu = np.abs(np.linalg.eigvalsh(A)).max(); sn = 1 / (2 * mu)
    gs = glin(F) * np.exp(np.asarray(xs) / F); ss = np.sqrt(gs - 0.25)[:, None, None]; G = len(xs)
    H = np.ones((G, n, F)); V = rng.standard_normal((G, n, F)); V /= np.linalg.norm(V, axis=(1, 2), keepdims=True)
    burn, L = CFG["BURNU"] * F, CFG["TU"] * F; lg = np.zeros(G); r2 = np.zeros(G); qz = np.zeros(G)
    for l in range(burn + L):
        Ws = rng.standard_normal((F, F)) / math.sqrt(F); Wn = rng.standard_normal((F, F)) / math.sqrt(F)
        Z = ss * (H @ Ws) + sn * ((A @ H) @ Wn); U = ss * (V @ Ws) + sn * ((A @ V) @ Wn)
        if act == "linear":
            H = Z / np.linalg.norm(Z, axis=(1, 2), keepdims=True); V = U
        else:
            H = np.tanh(Z); V = (1 - H * H) * U
        nv = np.linalg.norm(V, axis=(1, 2)); V /= nv[:, None, None]
        if l >= burn:
            nh2 = (H * H).sum(axis=(1, 2))
            lg += np.log(nv); r2 += (H * V).sum(axis=(1, 2)) ** 2 / nh2; qz += gs * nh2
    return dict(graph=name, F=F, seed=seed, act=act, x=list(xs), chi2F=(2 * F * lg / L).tolist(), rho2=(r2 / L).tolist(),
                qz=(qz / L).tolist())


def tasks():
    Gs = graphs(); t = []
    for F in sorted(WIDTHS, reverse=True):
        for name, A in Gs.items():
            for k in range(SEEDS):
                t.append((name, A, F, SEED0 + 1000 * WIDTHS.index(F) + k, "tanh", XS))
        for k in range(LIN_SEEDS):                                              # linear control: 2F chi = x exactly (Theorem 1)
            t.append(("mlp", Gs["mlp"], F, SEED0 + 500 + 1000 * WIDTHS.index(F) + k, "linear", (1.0,)))
            t.append(("er6", Gs["er6"], F, SEED0 + 700 + 1000 * WIDTHS.index(F) + k, "linear", (1.0,)))
    return t


def run(procs):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    todo = [a for a in tasks() if not os.path.exists(os.path.join(OUT, f"{a[0]}_F{a[2]}_s{a[3]}_{a[4]}.json"))]
    with get_context("fork").Pool(procs) as P:
        for r in P.imap_unordered(run_one, todo, chunksize=1):
            json.dump(r, open(os.path.join(OUT, f"{r['graph']}_F{r['F']}_s{r['seed']}_{r['act']}.json"), "w"))
            print(f"stored {r['graph']} F={r['F']} seed={r['seed']} {r['act']}", flush=True)


def analyze():
    """Registered analysis (see PREREG_e3_layer_universality.md)."""
    import glob
    Gs = graphs(); st = {k: spectrum_stats(A) for k, A in Gs.items()}
    files = sorted(glob.glob(os.path.join(OUT, "*.json")))   # sorted for reproducibility; an empty folder is an error
    if not files:
        raise SystemExit(f"no per-seed outputs in {OUT}; they ship with the supplement, or run `e3_layer.py run` first")
    R = [json.load(open(p)) for p in files]
    rng = np.random.default_rng(0); out = {"spectra": st, "cells": {}, "linear_control": []}
    for g in ("mlp", "er6"):
        for F in WIDTHS:
            v = np.array([r["chi2F"][0] for r in R if r["act"] == "linear" and r["graph"] == g and r["F"] == F])
            if v.size:
                se = v.std(ddof=1) / math.sqrt(v.size)
                out["linear_control"].append(dict(graph=g, F=F, mean=float(v.mean()), se=float(se), ok=bool(abs(v.mean() - 1.0) <= 3 * se + 0.02)))
    def arr(g, F, key):
        rs = [r for r in R if r["graph"] == g and r["F"] == F and r["act"] == "tanh"]
        return np.array([r[key] for r in rs])            # (seeds, len(XS))
    verdict_cells = {}
    for F in WIDTHS:
        m_chi, m_r2 = arr("mlp", F, "chi2F"), arr("mlp", F, "rho2")
        for g in Gs:
            if g == "mlp":
                continue
            c, r2, qz = arr(g, F, "chi2F"), arr(g, F, "rho2"), arr(g, F, "qz")
            def diffci(a, b):
                d = a.mean(0) - b.mean(0)
                bs = np.array([a[rng.integers(0, len(a), len(a))].mean(0) - b[rng.integers(0, len(b), len(b))].mean(0) for _ in range(4000)])
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); return d, lo, hi
            dc, lc, hc = diffci(c, m_chi); dr, lr, hr = diffci(r2, m_r2)
            h3 = st[g]["pi4"] * 2 * qz.mean(0) / np.asarray(XS)
            H1 = bool(np.all((lc >= -0.1) & (hc <= 0.1))); H2 = bool(np.all((lr >= -0.05) & (hr <= 0.05)))
            H3 = bool(np.all((h3 >= 0.9) & (h3 <= 1.1)))
            R1 = bool(np.any((lc > 0.1) | (hc < -0.1)))    # CI entirely outside the equivalence band at some x
            out["cells"][f"{g}_F{F}"] = dict(d_chi=[dc.tolist(), lc.tolist(), hc.tolist()], d_rho2=[dr.tolist(), lr.tolist(), hr.tolist()],
                                           h3=h3.tolist(), H1=H1, H2=H2, H3=H3, R1=R1)
            if F == 256 and g not in PROBES and st[g]["gap"] <= GAP_MAX:
                verdict_cells[g] = (H1 and H2, R1)
            print(f"F={F:4d} {g:9s} gap={st[g]['gap']:.2f} pi4={st[g]['pi4']:.3f} | d(2F chi) " +
                  " ".join(f"{d:+.3f}[{a:+.2f},{b:+.2f}]" for d, a, b in zip(dc, lc, hc)) +
                  f" | H1 {H1} H2 {H2} H3 {H3} (h3 " + " ".join(f"{v:.2f}" for v in h3) + ")", flush=True)
    n_ok = sum(v[0] for v in verdict_cells.values()); n_ref = sum(v[1] for v in verdict_cells.values())
    lin_ok = all(c["ok"] for c in out["linear_control"])
    m = len(verdict_cells)
    V = "VOID (linear control failed)" if not lin_ok else ("SUPPORTED" if n_ok >= m - 1 else ("REFUTED" if n_ref >= 3 else "INCONCLUSIVE"))
    out.update(in_scope=sorted(verdict_cells), n_graphs_equivalent_F256=n_ok, n_graphs_refuting_F256=n_ref, linear_control_ok=lin_ok, verdict=V)
    print(f"verdict {V}: {n_ok}/{m} in-scope graphs equivalent at F = 256; {n_ref} refute; linear control ok = {lin_ok}")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e3_layer_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "graphs":
        for k, A in graphs().items():
            print(k, spectrum_stats(A))
    elif mode == "time":
        import time
        Gs = graphs(); CFG.update(TU=2, BURNU=0)
        for F in WIDTHS:
            t = time.time(); run_one(("er6", Gs["er6"], F, 1, "tanh", XS)); dt = time.time() - t
            print(f"F={F}: {dt / (2 * F) * 1e3:.2f} ms/layer -> one (graph, seed) job {dt / (2 * F) * 450 * F / 3600:.2f} h")
    elif mode == "run":
        run(procs)
    else:
        analyze()
