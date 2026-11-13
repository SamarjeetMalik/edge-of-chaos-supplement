#!/usr/bin/env python3
"""S2 Stage A (EXPLORATORY, not registered; approved as a pilot 2026-09-25): does a deep random message-passing reservoir with a
trained linear readout work best near the finite-width crossing C_q(F), rather than at the linearized/mean-field edge?

Reservoir: H^{l+1} = phi(sigma_s H^l W_s^l + sigma_n (A/mu_max(G)) H^l W_n^l), sigma_n = 1/2, sigma_s^2 = g - 1/4 (the paper's
graph-active ray), sigma_b = 0, node-uniform input H^0 = 1, fresh Gaussian weights per layer, shared by all graphs and all gains within a
seed (common random numbers). Features: mean-pool of H^L, standardized across graphs. Readout: ridge regression on one-hot labels,
10-fold stratified CV with lambda chosen by inner 5-fold CV. Gains g = g_lin(F) exp(s sqrt(3/F)), s in [-1, 4].
Arms: tanh (test), linear (control 1: phi = id with per-layer renormalization; no crossing, but the operator mix still changes with g),
shuffle (control 2: tanh on degree-preserving rewired graphs).
Usage: python experiments/s2_reservoir.py time | run [--procs 180] [--quick] | summary
"""
import json, math, os, sys
import numpy as np
import networkx as nx
from scipy.special import digamma

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
TUDIR = os.path.join(ROOT, "_tudata")
OUT = os.path.join(ROOT, "theory_out", "s2_reservoir")
DATASETS = ("MUTAG", "PROTEINS", "IMDB-BINARY")
WIDTHS = (16, 32, 64)
DEPTHS = ("F", "4F")
S_GRID = np.round(np.arange(-1.0, 4.01, 0.25), 2)
ARMS = ("tanh", "linear", "shuffle")
SEEDS = 8
LAMBDAS = 10.0 ** np.arange(-4, 4)


def glin(F):
    return math.exp(-(digamma(F / 2) - math.log(F / 2)))


def load_tu(name):
    d = os.path.join(TUDIR, name)
    rd = lambda suf: [ln.strip() for ln in open(os.path.join(d, f"{name}_{suf}.txt")) if ln.strip()]
    edges = [tuple(int(v) for v in ln.split(",")) for ln in rd("A")]; gind = [int(v) for v in rd("graph_indicator")]
    glab = [int(v) for v in rd("graph_labels")]; n2g = {i + 1: g for i, g in enumerate(gind)}
    Gs = {g: nx.Graph() for g in set(gind)}
    for i, g in enumerate(gind):
        Gs[g].add_node(i + 1)
    for u, v in edges:
        if u != v:
            Gs[n2g[u]].add_edge(u, v)
    labs = {l: i for i, l in enumerate(sorted(set(glab)))}; out = []
    for g in sorted(Gs):
        G = Gs[g].subgraph(max(nx.connected_components(Gs[g]), key=len)).copy()
        if G.number_of_nodes() >= 3 and G.number_of_edges() >= 2:
            out.append((nx.convert_node_labels_to_integers(G), labs[glab[g - 1]]))
    return out


def norm_adj(G):
    A = nx.to_numpy_array(G); mu = np.abs(np.linalg.eigvalsh(A)).max()
    return A / mu


def features(graphs, F, L, arm, seed):
    """Mean-pooled final states for every graph and every gain: (len(S_GRID), n_graphs, F)."""
    rng = np.random.default_rng(seed)
    Ws = [rng.standard_normal((F, F)) / math.sqrt(F) for _ in range(L)]
    Wn = [rng.standard_normal((F, F)) / math.sqrt(F) for _ in range(L)]
    gs = glin(F) * np.exp(S_GRID * math.sqrt(3 / F)); ss = np.sqrt(np.maximum(gs - 0.25, 0))[:, None, None]
    X = np.zeros((len(S_GRID), len(graphs), F))
    for j, A in enumerate(graphs):
        n = A.shape[0]; H = np.ones((len(S_GRID), n, F))
        for l in range(L):
            Z = ss * (H @ Ws[l]) + 0.5 * ((A @ H) @ Wn[l])
            if arm == "linear":
                H = Z / (np.linalg.norm(Z, axis=(1, 2), keepdims=True) / math.sqrt(n * F) + 1e-300)
            else:
                H = np.tanh(Z)
        X[:, j] = H.mean(1)
    return X


def ridge_cv_acc(X, y, rng):
    """10-fold stratified CV accuracy of one-hot ridge; lambda by inner 5-fold CV on the training part."""
    K = int(y.max()) + 1; Y = np.eye(K)[y]
    def folds(idx, k):
        f = [[] for _ in range(k)]
        for c in range(K):
            ic = idx[y[idx] == c]; rng.shuffle(ic)
            for t, i in enumerate(ic):
                f[t % k].append(i)
        return [np.array(v) for v in f]
    def fit_pred(tr, te, lam):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Xt = np.column_stack([(X[tr] - mu) / sd, np.ones(len(tr))]); Xe = np.column_stack([(X[te] - mu) / sd, np.ones(len(te))])
        W = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ Y[tr])
        return (Xe @ W).argmax(1)
    idx = np.arange(len(y)); acc = []
    for te in folds(idx, 10):
        tr = np.setdiff1d(idx, te); inner = folds(tr, 5)
        sc = [np.mean([np.mean(fit_pred(np.setdiff1d(tr, v), v, lam) == y[v]) for v in inner]) for lam in LAMBDAS]
        acc.append(np.mean(fit_pred(tr, te, LAMBDAS[int(np.argmax(sc))]) == y[te]))
    return float(np.mean(acc))


def shuffled(G, seed):
    H = G.copy(); m = H.number_of_edges()
    try:
        nx.double_edge_swap(H, nswap=2 * m, max_tries=100 * m, seed=seed)
    except nx.NetworkXException:
        pass
    if not nx.is_connected(H):
        H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    return nx.convert_node_labels_to_integers(H)


_D = {}


def job(a):
    ds, F, dep, arm, seed = a
    if ds not in _D:
        _D[ds] = load_tu(ds)
    data = _D[ds]; y = np.array([l for _, l in data])
    Gs = [shuffled(G, seed + i) for i, (G, _) in enumerate(data)] if arm == "shuffle" else [G for G, _ in data]
    As = [norm_adj(G) for G in Gs]; L = F if dep == "F" else 4 * F
    X = features(As, F, L, "linear" if arm == "linear" else "tanh", 50000 + seed)
    rng = np.random.default_rng(seed)
    accs = [ridge_cv_acc(X[i], y, rng) if np.all(np.isfinite(X[i])) else float("nan") for i in range(len(S_GRID))]
    return dict(ds=ds, F=F, depth=dep, arm=arm, seed=seed, s=S_GRID.tolist(), acc=accs)


def run(procs, quick):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    tasks = [(ds, F, dep, arm, k) for ds in DATASETS for F in WIDTHS for dep in DEPTHS for arm in ARMS for k in range(SEEDS)]
    if quick:
        tasks = [t for t in tasks if t[0] == "MUTAG" and t[1] == 16 and t[4] < 2]
    todo = [t for t in tasks if not os.path.exists(os.path.join(OUT, "{}_F{}_{}_{}_s{}.json".format(*t)))]
    with get_context("fork").Pool(procs) as P:
        for r in P.imap_unordered(job, todo, chunksize=1):
            json.dump(r, open(os.path.join(OUT, f"{r['ds']}_F{r['F']}_{r['depth']}_{r['arm']}_s{r['seed']}.json"), "w"))
            print(f"stored {r['ds']} F={r['F']} L={r['depth']} {r['arm']} seed {r['seed']}", flush=True)


def summary():
    import glob
    R = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, "*.json"))]; out = {}
    for ds in DATASETS:
        for F in WIDTHS:
            for dep in DEPTHS:
                row = {}
                for arm in ARMS:
                    A = np.array([r["acc"] for r in R if (r["ds"], r["F"], r["depth"], r["arm"]) == (ds, F, dep, arm)])
                    if A.size == 0:
                        continue
                    m = np.nanmean(A, 0); se = np.nanstd(A, 0, ddof=1) / math.sqrt(len(A)) if len(A) > 1 else np.zeros_like(m)
                    k = int(np.nanargmax(m)); row[arm] = dict(mean=m.tolist(), se=se.tolist(), s_star=float(S_GRID[k]),
                                                              best=float(m[k]), at_s0=float(m[list(S_GRID).index(0.0)]),
                                                              at_s1=float(m[list(S_GRID).index(1.0)]))
                if row:
                    out[f"{ds}_F{F}_{dep}"] = row
                    print(f"{ds:12s} F={F:3d} L={dep:3s} " + " | ".join(
                        f"{a}: s*={v['s_star']:+.2f} best {v['best']:.3f} (s=0 {v['at_s0']:.3f}, s=1 {v['at_s1']:.3f})" for a, v in row.items()))
    json.dump(out, open(os.path.join(ROOT, "theory_out", "s2_reservoir_stageA.json"), "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "time":
        import time
        data = load_tu("PROTEINS")[:50]; As = [norm_adj(G) for G, _ in data]
        for F in WIDTHS:
            t = time.time(); features(As, F, F, "tanh", 1); dt = time.time() - t
            print(f"PROTEINS x50, F={F}, L=F: {dt:.1f} s -> full PROTEINS L=4F ~ {dt * 4 * 1113 / 50 / 60:.1f} min per (arm, seed)")
    elif mode == "run":
        run(procs, "--quick" in sys.argv)
    else:
        summary()
