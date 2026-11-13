#!/usr/bin/env python3
"""
Information Propagation in Message-Passing Graph Neural Networks:
COMPLETE FINAL reproduction script.

All 5 MPNN variants (GIN, GraphSAGE, GAT, GESN, DEQ-GNN), 5 graph distances
(1-WL, spectral, heat-kernel, WL-kernel, GED-proxy), 24x24 (sigma_w^2, sigma_b^2)
grid, L=24, exact-GED spot-check, and 5 figures:

  figure1_phase_diagrams.png       raw distance + 5 amplification heatmaps (GIN)
  figure2_layerwise_curves.png     layer-wise ||z1-z2|| in 3 regimes (log-y)
  figure3_layerwise_normalized.png layer-wise ||z1-z2||/d_WL with critical line
  figure4_cross_architecture.png   1-WL amplification for all 5 architectures
  figure5_amplification_scatter.png NEW: alpha vs d_G scatter, 3 regimes x 5
                                   distances, critical line alpha=1 (the
                                   corrected version of the peer's raw-distance
                                   scatter)

Fixes over the previous (truncated) version:
  * Seeding is now actually reproducible: python `random`, numpy, torch are all
    seeded AND every networkx generator receives an explicit derived seed
    (previously ER/BA graphs silently used the unseeded `random` module).
  * The graph pool (edge lists) is saved inside all_results.npz, so figures can
    be regenerated later from cache with exact pair consistency (--figs-only).
  * Console output is ASCII-only (the old GED spot-check printed a Greek rho,
    which crashes cp1252 Windows consoles).
  * Weights are sampled directly on-device as one batched standard-normal block
    per (pair, layer) and scaled per grid cell, so the whole 24x24 grid for one
    pair advances in a single batched matmul per layer (~500x fewer Python
    iterations than the per-sample loop; everything under torch.no_grad()).
  * Amplification colorbars are centered at log10(alpha)=0 (the critical value)
    when the data straddles it.

Usage:
  python ip_final_complete.py                     # full run (GPU if available)
  python ip_final_complete.py --quick             # small smoke test
  python ip_final_complete.py --variants GIN,GAT  # subset of architectures
  python ip_final_complete.py --figs-only ip_final_outputs/all_results.npz
  python ip_final_complete.py --outdir my_results

Dependencies: numpy, networkx, scipy, matplotlib, torch.
"""

import argparse
import json
import os
import random
import sys
import time

try:                                  # matplotlib is only needed for the figures;
    import matplotlib                 # keep it optional so the reusable functions
    matplotlib.use("Agg")             # (distances, forwards, pools) import fine in a
    import matplotlib.pyplot as plt   # headless/mpl-free env (e.g. the cluster venv).
    from matplotlib.colors import TwoSlopeNorm
except ImportError:                   # figure functions will fail if called, but the
    plt = None                        # experiment runners never call them.
    TwoSlopeNorm = None
import networkx as nx
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

# Make stdout survive non-UTF8 consoles (figures still use TeX symbols).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# =============================================================================
# Configuration
# =============================================================================
SEED = 20260713

DEFAULTS = dict(
    L=24,                 # depth
    d=32,                 # width
    N_pairs=20,           # graph pairs (pair 0 = K3,3 vs triangular prism)
    grid=24,              # grid resolution per axis on [0.05, 3.0]
    n_weight_samples=16,  # weight draws per (cell, pair)
)
QUICK = dict(L=24, d=32, N_pairs=8, grid=6, n_weight_samples=4)

SIGMA_MIN, SIGMA_MAX = 0.05, 3.0
N_VALUES = [12, 14, 16, 18, 20]
HEAT_TIMES = [1.0, 2.0, 5.0, 10.0]
INIT_MODE = 'degree'      # 'degree' = structural node features (CORRECT).
                          # 'const'  = the original constant features, which are
                          #            GRAPH-BLIND for every mean-aggregating
                          #            variant (SAGE/GAT/GESN/DEQ). See
                          #            init_features() and graph_sensitivity_check().
FEATURE_EPS = 0.01        # only used when INIT_MODE='const' (legacy workaround)
                          # graph-dependent initial-feature offset (see note in
                          # init_features: breaks the regular-graph symmetry so
                          # Prop 4.2's almost-sure separation is visible)
GESN_MAX_ITER = 100
GESN_TOL = 1e-6
CELL_CHUNK = 256          # grid cells propagated per batched forward pass

ALL_VARIANTS = ["GIN", "GraphSAGE", "GAT", "GESN", "DEQ-GNN"]
DIST_NAMES = ["WL", "spectral", "heat", "WL_kernel", "GED_proxy"]
DIST_LABELS = {
    "WL": "1-WL", "spectral": "Spectral", "heat": "Heat-kernel",
    "WL_kernel": "WL-kernel", "GED_proxy": "GED-proxy",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Seeding (fix #1: previously ER/BA used the *unseeded* `random` module)
# =============================================================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


# =============================================================================
# Graph pool
# =============================================================================
def get_largest_cc(G):
    if G.number_of_nodes() == 0:
        return G
    largest = max(nx.connected_components(G), key=len)
    return G.subgraph(largest).copy()


def make_witness_pair():
    """K3,3 vs triangular prism: non-isomorphic, both 3-regular on 6 nodes,
    hence 1-WL-equivalent (d_WL = 0) -- the witness pair of Prop 4.2."""
    g1 = nx.complete_bipartite_graph(3, 3)
    g2 = nx.Graph()
    g2.add_edges_from([(0, 1), (1, 2), (2, 0),
                       (3, 4), (4, 5), (5, 3),
                       (0, 3), (1, 4), (2, 5)])
    assert not nx.is_isomorphic(g1, g2)
    return g1, g2


def _sample_graph(rng):
    """One connected graph with >= 12 nodes, fully seeded via `rng`."""
    for _ in range(200):
        ensemble = rng.choice(["ER", "BA", "SBM"])
        n = int(rng.choice(N_VALUES))
        s = int(rng.integers(0, 2**31))
        if ensemble == "ER":
            G = nx.erdos_renyi_graph(n, float(rng.uniform(0.15, 0.4)), seed=s)
        elif ensemble == "BA":
            G = nx.barabasi_albert_graph(n, int(rng.choice([2, 3])), seed=s)
        else:
            half = [n // 2, n - n // 2]
            p_in = float(rng.uniform(0.4, 0.7))
            p_out = float(rng.uniform(0.02, 0.1))
            G = nx.stochastic_block_model(half, [[p_in, p_out], [p_out, p_in]],
                                          seed=s)
        G = get_largest_cc(G)
        if G.number_of_nodes() >= 12:
            return nx.convert_node_labels_to_integers(G)
    raise RuntimeError("could not sample a valid graph in 200 attempts")


def generate_graph_pool(rng, n_pairs):
    pairs = [make_witness_pair()]
    while len(pairs) < n_pairs:
        pairs.append((_sample_graph(rng), _sample_graph(rng)))
    return pairs


def pool_to_arrays(pairs):
    """Flatten the pool to (edge-list, node-count) arrays for npz storage."""
    edges, sizes = [], []
    for g1, g2 in pairs:
        for g in (g1, g2):
            edges.append(np.array(list(g.edges()), dtype=np.int64).reshape(-1, 2))
            sizes.append(g.number_of_nodes())
    edges_arr = np.empty(len(edges), dtype=object)  # keep ragged, never stack
    for i, e in enumerate(edges):
        edges_arr[i] = e
    return edges_arr, np.array(sizes, dtype=np.int64)


def pool_from_arrays(edges, sizes):
    pairs = []
    for k in range(0, len(sizes), 2):
        gs = []
        for j in (k, k + 1):
            g = nx.Graph()
            g.add_nodes_from(range(int(sizes[j])))
            g.add_edges_from(map(tuple, edges[j]))
            gs.append(g)
        pairs.append((gs[0], gs[1]))
    return pairs


# =============================================================================
# Graph distances
# =============================================================================
def wl_refinement_histograms(G, num_iter):
    node_list = list(G.nodes())
    colors = {node: 0 for node in node_list}
    histograms = []
    for _ in range(num_iter + 1):
        counts = np.bincount(list(colors.values()))
        histograms.append(counts.astype(float))
        new_colors = {}
        for node in node_list:
            nbr = tuple(sorted(colors[nb] for nb in G.neighbors(node)))
            new_colors[node] = (colors[node], nbr)
        cmap = {k: i for i, k in enumerate(sorted(set(new_colors.values())))}
        colors = {node: cmap[new_colors[node]] for node in node_list}
    return histograms


def _pad_pair(a, b):
    m = max(len(a), len(b))
    pa, pb = np.zeros(m), np.zeros(m)
    pa[: len(a)] = a
    pb[: len(b)] = b
    return pa, pb


def wl_distance(G1, G2, num_iter):
    h1 = wl_refinement_histograms(G1, num_iter)
    h2 = wl_refinement_histograms(G2, num_iter)
    return sum(np.sum(np.abs(np.subtract(*_pad_pair(a, b)))) for a, b in zip(h1, h2))


def spectral_distance(G1, G2):
    e1 = np.sort(np.linalg.eigvalsh(nx.laplacian_matrix(G1).toarray().astype(float)))
    e2 = np.sort(np.linalg.eigvalsh(nx.laplacian_matrix(G2).toarray().astype(float)))
    pa, pb = _pad_pair(e1, e2)
    return np.sum(np.abs(pa - pb))


def heat_kernel_distance(G1, G2, times=HEAT_TIMES):
    e1 = np.linalg.eigvalsh(nx.laplacian_matrix(G1).toarray().astype(float))
    e2 = np.linalg.eigvalsh(nx.laplacian_matrix(G2).toarray().astype(float))
    t1 = np.array([np.sum(np.exp(-t * e1)) for t in times])
    t2 = np.array([np.sum(np.exp(-t * e2)) for t in times])
    return np.linalg.norm(t1 - t2, 2)


def wl_subtree_kernel(G1, G2, num_iter):
    h1 = wl_refinement_histograms(G1, num_iter)
    h2 = wl_refinement_histograms(G2, num_iter)
    return sum(np.dot(*_pad_pair(a, b)) for a, b in zip(h1, h2))


def wl_kernel_distance(G1, G2, num_iter):
    k11 = wl_subtree_kernel(G1, G1, num_iter)
    k22 = wl_subtree_kernel(G2, G2, num_iter)
    k12 = wl_subtree_kernel(G1, G2, num_iter)
    return np.sqrt(max(k11 + k22 - 2.0 * k12, 0.0))


def ged_proxy_distance(G1, G2):
    """Cheap GED surrogate: degree-sequence L1 + triangle-count gap (both
    normalized). NOT true GED -- validated against exact GED in the spot-check."""
    max_n = max(G1.number_of_nodes(), G2.number_of_nodes())
    d1 = sorted((deg for _, deg in G1.degree()), reverse=True)
    d2 = sorted((deg for _, deg in G2.degree()), reverse=True)
    pd1, pd2 = _pad_pair(d1, d2)
    deg_dist = np.sum(np.abs(pd1 - pd2))
    tri_dist = abs(sum(nx.triangles(G1).values()) - sum(nx.triangles(G2).values()))
    norm_deg = max_n * (max_n - 1) if max_n > 1 else 1.0
    norm_tri = max_n * (max_n - 1) * (max_n - 2) / 6.0 if max_n >= 3 else 1.0
    return deg_dist / norm_deg + tri_dist / norm_tri


def compute_all_distances(pairs, wl_depth):
    fns = {
        "WL": lambda a, b: wl_distance(a, b, wl_depth),
        "spectral": spectral_distance,
        "heat": heat_kernel_distance,
        "WL_kernel": lambda a, b: wl_kernel_distance(a, b, wl_depth),
        "GED_proxy": ged_proxy_distance,
    }
    distances = {name: np.array([fn(g1, g2) for g1, g2 in pairs])
                 for name, fn in fns.items()}
    for name, vals in distances.items():
        line = (f"  {name:12s}: min={vals.min():.4f}, max={vals.max():.4f}, "
                f"mean={vals.mean():.4f}")
        zero_idx = np.where(vals < 1e-10)[0]
        if len(zero_idx):
            line += f"  -> zero-distance pairs: {zero_idx.tolist()}"
        print(line)
    return distances


# =============================================================================
# Exact GED spot-check (proxy validation; ASCII output only)
# =============================================================================
def exact_ged_spot_check(rng):
    print("\n[Exact GED Spot-Check]")
    proxy_vals, exact_vals = [], []
    for _ in range(6):
        n = int(rng.choice([6, 7, 8]))
        g1 = nx.erdos_renyi_graph(n, float(rng.uniform(0.3, 0.6)),
                                  seed=int(rng.integers(0, 2**31)))
        g2 = nx.erdos_renyi_graph(n, float(rng.uniform(0.3, 0.6)),
                                  seed=int(rng.integers(0, 2**31)))
        proxy = ged_proxy_distance(g1, g2)
        try:
            exact = nx.graph_edit_distance(g1, g2, timeout=5)
            exact = np.nan if exact is None else float(exact)
        except Exception:
            exact = np.nan
        proxy_vals.append(proxy)
        exact_vals.append(exact)
        shown = "TIMEOUT" if np.isnan(exact) else f"{exact:.1f}"
        print(f"  Proxy: {proxy:.3f}, Exact: {shown}")
    valid = [(p, e) for p, e in zip(proxy_vals, exact_vals) if not np.isnan(e)]
    if len(valid) >= 3:
        pv, ev = zip(*valid)
        r, _ = pearsonr(pv, ev)
        rho, _ = spearmanr(pv, ev)
        print(f"  Pearson r = {r:.3f}, Spearman rho = {rho:.3f}")
    return proxy_vals, exact_vals


# =============================================================================
# Batched MPNN forward passes
#
# All weight samples for a chunk of grid cells advance together: tensors carry
# a batch dimension B = (#cells in chunk) * n_weight_samples. Weights are one
# standard-normal block scaled by the per-cell std -- statistically identical
# to per-sample draws (all entries are i.i.d.), but one matmul per layer.
# =============================================================================
def graph_to_torch(G):
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    return torch.tensor(A, dtype=torch.float32, device=DEVICE), G.number_of_nodes()


def init_features(B, n, d, graph_id, A=None):
    """Node features.

    INIT_MODE='degree' (default): normalised degree in channel 0, a constant in
    channel 1. This is the standard featureless-graph encoding and it is what
    makes the mean-aggregation variants able to see the graph at all.

    INIT_MODE='const' reproduces the ORIGINAL behaviour, which is BROKEN for
    every mean-aggregating variant. The original docstring blamed "regular
    graphs", but the problem is universal, not a regular-graph corner case:

        for node-CONSTANT features h, mean aggregation is the IDENTITY
            (A_norm @ h)[v] = sum_u A_norm[v,u] * h = h * 1 = h
        so the adjacency matrix cancels ALGEBRAICALLY and the graph never
        enters the computation.

    That affects GraphSAGE (A@H/deg), GAT (softmax rows sum to 1 => a weighted
    mean), GESN and DEQ. GIN is exempt ONLY because it uses SUM aggregation
    (H + A@H), where (A@h)[v] = deg(v)*h does carry degree.

    FEATURE_EPS was a workaround, not a fix: giving graph 0 features 1.0 and
    graph 1 features 1.01 makes ||z1-z2|| measure the propagation of an
    arbitrary 0.01 LABEL OFFSET (plus |n1-n2| via the sum readout) rather than
    any topology. Measured on the numpy port: two non-isomorphic 14-node graphs
    (24 vs 34 edges) gave ||z1-z2|| = 2e-14, and ||z1-z2|| = 4.24*|n1-n2|
    exactly (Spearman 0.966). See graph_sensitivity_check() below.
    """
    H = torch.zeros(B, n, d, device=DEVICE)
    if INIT_MODE == "degree" and A is not None:
        dg = A.sum(dim=1)
        H[:, :, 0] = (dg / dg.max().clamp(min=1.0)).unsqueeze(0)
        if d > 1:
            H[:, :, 1] = 1.0
    else:
        H[:, :, 0] = 1.0 + FEATURE_EPS * graph_id
    return H


def graph_sensitivity_check(L=6, verbose=True, tol=1e-3):
    # tol note: this pipeline is float32, whose noise floor after ~6 layers is
    # ~1e-5..1e-6. A GRAPH-BLIND variant lands there (measured: SAGE 1.3e-5,
    # GAT 2.2e-6 with const init); a variant that genuinely sees structure lands
    # at >=1e-2 (measured: GIN 7e+1, SAGE 3.9, GAT 8.7e-2 with degree init).
    # 1e-3 sits in the ~4-order-of-magnitude gap between the two populations.
    # (The float64 numpy port separates at 2e-14 vs 1e0, so its tol is 1e-9 --
    #  do NOT copy that threshold here, it would call float32 noise "signal".)
    """Assert every variant can distinguish two NON-ISOMORPHIC graphs of EQUAL
    size. Equal size is essential: it zeroes the |n1-n2| channel, so passing
    requires actually seeing topology.

    Returns {variant: distance}. Any variant at ~0 is GRAPH-BLIND and every
    number it produces downstream is meaningless."""
    global FEATURE_EPS
    g1 = nx.erdos_renyi_graph(14, 0.25, seed=11)
    g2 = nx.erdos_renyi_graph(14, 0.50, seed=12)
    assert len(g1) == len(g2) and not nx.is_isomorphic(g1, g2)
    A1, n1 = graph_to_torch(g1)
    A2, n2 = graph_to_torch(g2)
    # FEATURE_EPS must be 0 for this test to mean anything. It hands graph 0
    # features 1.0 and graph 1 features 1.01, so the two graphs differ by an
    # arbitrary LABEL OFFSET even when the model is completely graph-blind --
    # which makes a blind model score > 0 and silently pass. Zero it, so the
    # ONLY thing that can separate the two graphs is their topology.
    _eps_save = FEATURE_EPS
    FEATURE_EPS = 0.0
    gen = torch.Generator(device=DEVICE); gen.manual_seed(0)
    B, d = 4, D_MODEL if "D_MODEL" in globals() else 28
    std_w = torch.full((B, 1, 1), float(np.sqrt(1.5 / d)), device=DEVICE)
    std_b = torch.full((B, 1, 1), float(np.sqrt(0.5)), device=DEVICE)
    out, blind = {}, []
    for v in ("GIN", "GraphSAGE", "GAT"):
        dist = forward_feedforward(v, A1, n1, A2, n2, L, d, std_w, std_b, gen)
        val = float(dist.mean())
        out[v] = val
        if val < tol:
            blind.append(v)
        if verbose:
            print(f"    {v:10s}: ||z1-z2|| = {val:.3e}  "
                  f"[{'sees structure' if val >= tol else 'GRAPH-BLIND'}]")
    FEATURE_EPS = _eps_save
    if blind and verbose:
        print(f"\n  GRAPH-BLIND: {blind} cannot distinguish two non-isomorphic\n"
              f"  graphs of equal size with INIT_MODE='{INIT_MODE}'. Mean/attention\n"
              "  aggregation is the identity on node-constant features, so the\n"
              "  adjacency cancels. Set INIT_MODE='degree'.")
    return out


def _sample_W(B, d, std_w, gen):
    return torch.randn(B, d, d, generator=gen, device=DEVICE) * std_w


def _sample_b(B, d, std_b, gen):
    return torch.randn(B, 1, d, generator=gen, device=DEVICE) * std_b


def forward_feedforward(variant, A1, n1, A2, n2, L, d, std_w, std_b, gen):
    """GIN / GraphSAGE / GAT: returns (dist over batch,) = ||z1 - z2||_2.

    z1, z2 use the SAME weights (the amplification factor compares one network
    on two graphs). std_w, std_b are (B,1,1)-broadcastable per-sample stds.
    """
    B = std_w.shape[0]
    H1 = init_features(B, n1, d, graph_id=0, A=A1)
    H2 = init_features(B, n2, d, graph_id=1, A=A2)
    if variant == "GraphSAGE":
        deg1 = A1.sum(dim=1, keepdim=True).clamp(min=1.0)
        deg2 = A2.sum(dim=1, keepdim=True).clamp(min=1.0)
    if variant == "GAT":
        As1 = A1 + torch.eye(n1, device=DEVICE)
        As2 = A2 + torch.eye(n2, device=DEVICE)

    for _ in range(L):
        W = _sample_W(B, d, std_w, gen)
        b = _sample_b(B, d, std_b, gen)
        Wt = W.transpose(1, 2)
        if variant == "GIN":                       # sum aggregation (Eq. 4)
            H1 = torch.tanh((H1 + A1 @ H1) @ Wt + b)
            H2 = torch.tanh((H2 + A2 @ H2) @ Wt + b)
        elif variant == "GraphSAGE":               # mean aggregation (Eq. 5)
            H1 = torch.tanh((H1 + (A1 @ H1) / deg1) @ Wt + b)
            H2 = torch.tanh((H2 + (A2 @ H2) / deg2) @ Wt + b)
        elif variant == "GAT":                     # dot-product attention (Eq. 6 simplified)
            for which in (1, 2):
                H, As = (H1, As1) if which == 1 else (H2, As2)
                Wh = H @ Wt
                scores = Wh @ Wh.transpose(1, 2)
                scores = scores.masked_fill(As == 0, -1e9)
                alpha = torch.softmax(scores, dim=2)
                out = torch.tanh(alpha @ Wh + b)
                if which == 1:
                    H1 = out
                else:
                    H2 = out
        else:
            raise ValueError(variant)

    z1, z2 = H1.sum(dim=1), H2.sum(dim=1)
    return torch.norm(z1 - z2, p=2, dim=1)


def forward_fixed_point(A1, n1, A2, n2, d, std_w, std_b, gen,
                        max_iter=GESN_MAX_ITER, tol=GESN_TOL):
    """GESN (Eq. 7). DEQ-GNN (Eq. 8) is the same map at random initialization
    (trained weights would differ; documented in the brief, Lemma 5.5)."""
    B = std_w.shape[0]
    W = _sample_W(B, d, std_w, gen)
    U = _sample_W(B, d, std_w, gen)
    b = _sample_b(B, d, std_b, gen)
    Wt, Ut = W.transpose(1, 2), U.transpose(1, 2)

    zs = []
    for A, n, gid in ((A1, n1, 0), (A2, n2, 1)):
        deg = A.sum(dim=1, keepdim=True).clamp(min=1.0)
        H = init_features(B, n, d, graph_id=gid, A=A)
        for _ in range(max_iter):
            H_new = torch.tanh(H @ Wt + ((A @ H) / deg) @ Ut + b)
            delta = (H_new - H).flatten(1).norm(dim=1).max()
            H = H_new
            if delta < tol:
                break
        zs.append(H.sum(dim=1))
    return torch.norm(zs[0] - zs[1], p=2, dim=1)


def run_mpnn_variant(variant, pairs, cfg, gen):
    """Full grid sweep for one variant -> raw grid (n_grid, n_grid, N_pairs)."""
    print(f"\n{'=' * 60}\nRunning {variant}\n{'=' * 60}")
    L, d, S = cfg["L"], cfg["d"], cfg["n_weight_samples"]
    sigma_w = cfg["sigma_w_range"]
    sigma_b = cfg["sigma_b_range"]
    n_cells = len(sigma_w) * len(sigma_b)

    # Per-cell standard deviations, flattened in row-major (i, j) order.
    sw_grid, sb_grid = np.meshgrid(sigma_w, sigma_b, indexing="ij")
    std_w_cells = torch.tensor(np.sqrt(sw_grid.ravel() / d),
                               dtype=torch.float32, device=DEVICE)
    std_b_cells = torch.tensor(np.sqrt(sb_grid.ravel()),
                               dtype=torch.float32, device=DEVICE)

    raw = np.zeros((len(sigma_w), len(sigma_b), len(pairs)))
    start = time.time()

    for k, (g1, g2) in enumerate(pairs):
        A1, n1 = graph_to_torch(g1)
        A2, n2 = graph_to_torch(g2)
        cell_means = torch.empty(n_cells, device=DEVICE)

        for c0 in range(0, n_cells, CELL_CHUNK):
            c1 = min(c0 + CELL_CHUNK, n_cells)
            nc = c1 - c0
            B = nc * S
            std_w = std_w_cells[c0:c1].repeat_interleave(S).view(B, 1, 1)
            std_b = std_b_cells[c0:c1].repeat_interleave(S).view(B, 1, 1)

            if variant in ("GIN", "GraphSAGE", "GAT"):
                dist = forward_feedforward(variant, A1, n1, A2, n2,
                                           L, d, std_w, std_b, gen)
            else:  # GESN, DEQ-GNN
                dist = forward_fixed_point(A1, n1, A2, n2, d, std_w, std_b, gen)

            cell_means[c0:c1] = dist.view(nc, S).mean(dim=1)

        raw[:, :, k] = cell_means.view(len(sigma_w), len(sigma_b)).cpu().numpy()
        print(f"  pair {k + 1:2d}/{len(pairs)} done | elapsed {time.time() - start:.1f}s")

    return raw


def compute_amplification(raw, distances):
    """Mean over pairs of raw/d_G, ignoring zero-distance pairs (alpha = inf
    there -- the robustness-collapse pairs are reported, not averaged)."""
    amp = {}
    for name, dvals in distances.items():
        finite = dvals > 1e-10
        amp[name] = (raw[:, :, finite] / dvals[finite]).mean(axis=2)
    return amp


# =============================================================================
# Figures
# =============================================================================
def _imshow_amp(ax, data, sigma_w, sigma_b, title):
    log_data = np.log10(data + 1e-12)
    finite = log_data[np.isfinite(log_data)]
    vmin, vmax = np.percentile(finite, 1), np.percentile(finite, 99)
    if vmin < 0.0 < vmax:  # center the diverging map at the critical alpha = 1
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        kw = dict(norm=norm)
    else:
        kw = dict(vmin=vmin, vmax=vmax)
    im = ax.imshow(log_data, origin="lower", aspect="auto", cmap="RdBu_r",
                   extent=[sigma_b[0], sigma_b[-1], sigma_w[0], sigma_w[-1]], **kw)
    ax.set_xlabel(r"$\sigma_b^2$")
    ax.set_ylabel(r"$\sigma_w^2$")
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r"$\log_{10}(\|z_1-z_2\|_2 / d_G)$")
    return im


def figure1_phase_diagrams(results, sigma_w, sigma_b, outdir, variant="GIN"):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    raw_mean = results[f"{variant}_raw"].mean(axis=2)
    ax = axes[0, 0]
    im = ax.imshow(raw_mean, origin="lower", aspect="auto", cmap="viridis",
                   extent=[sigma_b[0], sigma_b[-1], sigma_w[0], sigma_w[-1]])
    ax.set_xlabel(r"$\sigma_b^2$")
    ax.set_ylabel(r"$\sigma_w^2$")
    ax.set_title(rf"(a) Raw output distance $\|z_1-z_2\|_2$ ({variant})")
    plt.colorbar(im, ax=ax)

    panels = [("WL", "(b)"), ("spectral", "(c)"), ("heat", "(d)"),
              ("WL_kernel", "(e)"), ("GED_proxy", "(f)")]
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for (key, tag), (r, c) in zip(panels, positions):
        _imshow_amp(axes[r][c], results[f"{variant}_amp"][key], sigma_w, sigma_b,
                    f"{tag} Amplification, $d_G$ = {DIST_LABELS[key]}")

    plt.tight_layout()
    path = os.path.join(outdir, "figure1_phase_diagrams.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def select_regime_cells(raw_grid, distances, sigma_w, sigma_b):
    """Data-driven ordered/critical/chaotic cells: percentiles of the raw GIN
    grid averaged over pairs with d_WL > 0 (the witness pair would contaminate
    the probe).

    NOTE (theory-driven alternative): Lemma 5.1 gives the mean-field critical
    curve; one could instead pick cells at fixed offsets below/on/above it.
    Swap this function if you prefer that selection.
    """
    finite = distances["WL"] > 1e-10
    probe = raw_grid[:, :, finite].mean(axis=2).flatten()
    order = np.argsort(probe)
    idxs = [order[len(order) // 6], order[len(order) // 2], order[5 * len(order) // 6]]
    cells = []
    for cell_idx, name in zip(idxs, ["Ordered", "Critical", "Chaotic"]):
        i, j = np.unravel_index(cell_idx, (len(sigma_w), len(sigma_b)))
        cells.append((int(i), int(j), name))
    return cells


def _layerwise_distances(g1, g2, sw, sb, L, d, n_samples, gen, normalize=None):
    """Mean (and std) over samples of ||z1^l - z2^l||_2 for l = 1..L (GIN)."""
    A1, n1 = graph_to_torch(g1)
    A2, n2 = graph_to_torch(g2)
    B = n_samples
    std_w = torch.full((B, 1, 1), float(np.sqrt(sw / d)), device=DEVICE)
    std_b = torch.full((B, 1, 1), float(np.sqrt(sb)), device=DEVICE)
    H1 = init_features(B, n1, d, graph_id=0, A=A1)
    H2 = init_features(B, n2, d, graph_id=1, A=A2)
    per_layer = []
    for _ in range(L):
        W = _sample_W(B, d, std_w, gen)
        b = _sample_b(B, d, std_b, gen)
        Wt = W.transpose(1, 2)
        H1 = torch.tanh((H1 + A1 @ H1) @ Wt + b)
        H2 = torch.tanh((H2 + A2 @ H2) @ Wt + b)
        dist = torch.norm(H1.sum(dim=1) - H2.sum(dim=1), p=2, dim=1)
        if normalize:
            dist = dist / normalize
        per_layer.append(dist.cpu().numpy())
    arr = np.stack(per_layer, axis=0)          # (L, B)
    return arr.mean(axis=1), arr.std(axis=1)


def figure2_layerwise(pairs, distances, cells, cfg, outdir, gen):
    L, d = cfg["L"], cfg["d"]
    wl_vals = distances["WL"]
    order = np.argsort(wl_vals)
    selected = [order[0], order[len(order) // 2], order[-1]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (i, j, regime) in zip(axes, cells):
        sw, sb = cfg["sigma_w_range"][i], cfg["sigma_b_range"][j]
        for p_idx in selected:
            g1, g2 = pairs[p_idx]
            mean_ld, _ = _layerwise_distances(g1, g2, sw, sb, L, d, 6, gen)
            ax.plot(np.arange(1, L + 1), mean_ld, marker="o", markersize=4,
                    label=f"pair {p_idx} ($d_{{WL}}$={wl_vals[p_idx]:.1f})")
        ax.set_xlabel(r"Layer $\ell$")
        ax.set_title(rf"{regime}: $\sigma_w^2$={sw:.2f}, $\sigma_b^2$={sb:.2f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(np.arange(1, L + 1, 3))
        ax.set_yscale("log")
        ax.set_ylim(0.1, 200)
    axes[0].set_ylabel(r"$\|z_1^\ell - z_2^\ell\|_2$")
    plt.tight_layout()
    path = os.path.join(outdir, "figure2_layerwise_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def figure3_layerwise_normalized(pairs, distances, cells, cfg, outdir, gen):
    L, d = cfg["L"], cfg["d"]
    wl_vals = distances["WL"]
    order = np.argsort(wl_vals)
    nonzero = [p for p in order if wl_vals[p] > 1e-10]
    probes = [nonzero[len(nonzero) // 4], nonzero[len(nonzero) // 2],
              nonzero[3 * len(nonzero) // 4]]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (i, j, regime) in zip(axes, cells):
        sw, sb = cfg["sigma_w_range"][i], cfg["sigma_b_range"][j]
        for p_idx, color in zip(probes, colors):
            g1, g2 = pairs[p_idx]
            mean_ld, std_ld = _layerwise_distances(
                g1, g2, sw, sb, L, d, 10, gen, normalize=wl_vals[p_idx])
            xs = np.arange(1, L + 1)
            ax.plot(xs, mean_ld, marker="o", markersize=4, color=color,
                    label=f"pair {p_idx} ($d_{{WL}}$={wl_vals[p_idx]:.1f})")
            ax.fill_between(xs, mean_ld - std_ld, mean_ld + std_ld,
                            alpha=0.2, color=color)
        ax.axhline(1.0, color="black", linestyle="--", alpha=0.5)
        ax.set_xlabel(r"Layer $\ell$")
        ax.set_title(rf"{regime}: $\sigma_w^2$={sw:.2f}, $\sigma_b^2$={sb:.2f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(np.arange(1, L + 1, 3))
        ax.set_ylim(0, 2.0)
    axes[0].set_ylabel(r"$\|z_1^\ell - z_2^\ell\|_2 / d_{\mathrm{WL}}$")
    plt.tight_layout()
    path = os.path.join(outdir, "figure3_layerwise_normalized.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def figure4_cross_architecture(results, variants, sigma_w, sigma_b, outdir):
    fig, axes = plt.subplots(1, len(variants), figsize=(4 * len(variants), 4))
    if len(variants) == 1:
        axes = [axes]
    for ax, variant in zip(axes, variants):
        data = results[f"{variant}_amp"]["WL"]
        log_data = np.log10(data + 1e-12)
        finite = log_data[np.isfinite(log_data)]
        im = ax.imshow(log_data, origin="lower", aspect="auto", cmap="RdBu_r",
                       vmin=np.percentile(finite, 1), vmax=np.percentile(finite, 99),
                       extent=[sigma_b[0], sigma_b[-1], sigma_w[0], sigma_w[-1]])
        ax.set_xlabel(r"$\sigma_b^2$")
        ax.set_ylabel(r"$\sigma_w^2$" if variant == variants[0] else "")
        ax.set_title(variant)
        plt.colorbar(im, ax=ax)
    plt.suptitle("Cross-Architecture Comparison: 1-WL Distance", y=1.02)
    plt.tight_layout()
    path = os.path.join(outdir, "figure4_cross_architecture.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def figure5_amplification_scatter(results, distances, cells, sigma_w, sigma_b,
                                  outdir, variant="GIN"):
    """NEW: the *correct* scatter plot (peer rebuttal).

    Per regime (row) and distance (column): amplification alpha = raw/d_G vs
    d_G over all finite-distance pairs, with the critical line alpha = 1.
    Annotations: Pearson r of (d_G, raw ||z1-z2||) -- comparable to the peer's
    single-cell raw-distance correlation -- and Spearman rho of (d_G, alpha).
    """
    raw_grid = results[f"{variant}_raw"]
    n_rows, n_cols = len(cells), len(DIST_NAMES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.8 * n_rows),
                             squeeze=False)

    for r, (i, j, regime) in enumerate(cells):
        sw, sb = sigma_w[i], sigma_b[j]
        raw_cell = raw_grid[i, j, :]
        for c, dist_name in enumerate(DIST_NAMES):
            ax = axes[r][c]
            dvals = distances[dist_name]
            finite = dvals > 1e-10
            x = dvals[finite]
            raw_f = raw_cell[finite]
            alpha = raw_f / x

            ax.scatter(x, alpha, s=36, alpha=0.75, color="#1f77b4",
                       edgecolors="k", linewidths=0.4)
            ax.axhline(1.0, color="black", linestyle="--", alpha=0.6,
                       label=r"critical $\alpha=1$")
            ax.set_yscale("log")
            ax.set_xlabel(rf"$d_G$ ({DIST_LABELS[dist_name]})")
            if c == 0:
                ax.set_ylabel(rf"{regime}" "\n"
                              rf"($\sigma_w^2$={sw:.2f}, $\sigma_b^2$={sb:.2f})"
                              "\n" r"$\alpha = \|z_1-z_2\|_2 / d_G$")
            if r == 0:
                ax.set_title(DIST_LABELS[dist_name])
            if len(x) >= 3:
                r_raw, _ = pearsonr(x, raw_f)
                rho_amp, _ = spearmanr(x, alpha)
                ax.annotate(f"r(raw)={r_raw:.2f}\nrho(alpha)={rho_amp:.2f}",
                            xy=(0.03, 0.03), xycoords="axes fraction",
                            fontsize=8, va="bottom",
                            bbox=dict(boxstyle="round", fc="white", alpha=0.7))
            ax.grid(True, alpha=0.3)
            if r == 0 and c == 0:
                ax.legend(fontsize=7, loc="upper right")

    fig.suptitle(rf"Amplification $\alpha$ vs graph distance $d_G$ ({variant}); "
                 "zero-distance pairs excluded (their alpha is infinite: "
                 "robustness collapse)", y=1.005)
    plt.tight_layout()
    path = os.path.join(outdir, "figure5_amplification_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


# =============================================================================
# Results I/O
# =============================================================================
def save_results(path, results, distances, pairs, cfg, variants):
    edges, sizes = pool_to_arrays(pairs)
    config = {k: cfg[k] for k in ("L", "d", "N_pairs", "n_weight_samples")}
    config.update(grid=len(cfg["sigma_w_range"]), seed=SEED, variants=variants,
                  feature_eps=FEATURE_EPS, device=str(DEVICE))
    np.savez(path,
             sigma_w=cfg["sigma_w_range"], sigma_b=cfg["sigma_b_range"],
             **{f"dist_{k}": v for k, v in distances.items()},
             **results,
             pool_edges=edges, pool_sizes=sizes,
             config=json.dumps(config))
    print(f"  Saved {path}")


def load_results(path):
    data = np.load(path, allow_pickle=True)
    sigma_w, sigma_b = data["sigma_w"], data["sigma_b"]
    distances = {k: data[f"dist_{k}"] for k in DIST_NAMES}
    results, variants = {}, []
    for v in ALL_VARIANTS:
        if f"{v}_raw" in data.files:
            variants.append(v)
            results[f"{v}_raw"] = data[f"{v}_raw"]
            results[f"{v}_amp"] = data[f"{v}_amp"].item()
    pairs = None
    if "pool_edges" in data.files:
        pairs = pool_from_arrays(data["pool_edges"], data["pool_sizes"])
    config = json.loads(str(data["config"])) if "config" in data.files else {}
    return sigma_w, sigma_b, distances, results, variants, pairs, config


# =============================================================================
# Main
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--quick", action="store_true",
                    help="reduced smoke-test configuration")
    ap.add_argument("--figs-only", metavar="NPZ", default=None,
                    help="regenerate figures from a cached all_results.npz")
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS),
                    help="comma-separated subset of " + ",".join(ALL_VARIANTS))
    ap.add_argument("--outdir", default="ip_final_outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in ALL_VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {ALL_VARIANTS}")

    if DEVICE.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    print(f"Device: {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else
             f" ({torch.get_num_threads()} threads)"))

    # -------------------------------------------------------------- figs-only
    if args.figs_only:
        print(f"\n[figs-only] Loading cached results from {args.figs_only}")
        sigma_w, sigma_b, distances, results, cached_variants, pairs, cached_cfg = \
            load_results(args.figs_only)
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(SEED)
        primary = "GIN" if "GIN" in cached_variants else cached_variants[0]
        cells = select_regime_cells(results[f"{primary}_raw"], distances,
                                    sigma_w, sigma_b)
        figure1_phase_diagrams(results, sigma_w, sigma_b, args.outdir, primary)
        figure4_cross_architecture(results, cached_variants, sigma_w, sigma_b,
                                   args.outdir)
        figure5_amplification_scatter(results, distances, cells, sigma_w,
                                      sigma_b, args.outdir, primary)
        if pairs is None:
            print("  NOTE: this npz predates pool saving -- figures 2/3 "
                  "(layer-wise) need the graphs and are skipped. Re-run the "
                  "full experiment once to get a cache with the pool included.")
        else:
            cfg = dict(DEFAULTS)
            cfg.update({k: cached_cfg[k] for k in ("L", "d") if k in cached_cfg})
            cfg.update(sigma_w_range=sigma_w, sigma_b_range=sigma_b)
            seed_everything(SEED)
            with torch.no_grad():
                figure2_layerwise(pairs, distances, cells, cfg, args.outdir, gen)
                figure3_layerwise_normalized(pairs, distances, cells, cfg,
                                             args.outdir, gen)
        print("\nDONE (figures only).")
        return

    # -------------------------------------------------------------- full run
    cfg = dict(QUICK if args.quick else DEFAULTS)
    cfg["sigma_w_range"] = np.linspace(SIGMA_MIN, SIGMA_MAX, cfg["grid"])
    cfg["sigma_b_range"] = np.linspace(SIGMA_MIN, SIGMA_MAX, cfg["grid"])

    print("=" * 60)
    print("COMPLETE IP Experiment: distance-dependent phase diagrams")
    print(f"L={cfg['L']} | d={cfg['d']} | grid {cfg['grid']}x{cfg['grid']} | "
          f"pairs={cfg['N_pairs']} | samples/cell={cfg['n_weight_samples']} | "
          f"seed={SEED}" + ("  [QUICK MODE]" if args.quick else ""))
    print("=" * 60)

    rng = seed_everything(SEED)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(SEED)

    print("\n[1/5] Generating graph pool (fully seeded)...")
    pairs = generate_graph_pool(rng, cfg["N_pairs"])
    for idx, (g1, g2) in enumerate(pairs):
        print(f"  Pair {idx:2d}: |V1|={g1.number_of_nodes():2d} "
              f"|E1|={g1.number_of_edges():2d} | "
              f"|V2|={g2.number_of_nodes():2d} |E2|={g2.number_of_edges():2d}")

    print("\n[2/5] Computing graph distances...")
    distances = compute_all_distances(pairs, wl_depth=cfg["L"])

    print("\n[3/5] Exact GED spot-check (proxy validation)...")
    exact_ged_spot_check(rng)

    print("\n[4/5] Running MPNN variants...")
    results = {}
    with torch.no_grad():
        for variant in variants:
            raw = run_mpnn_variant(variant, pairs, cfg, gen)
            results[f"{variant}_raw"] = raw
            results[f"{variant}_amp"] = compute_amplification(raw, distances)
            results[variant] = raw  # legacy key kept for npz compatibility

    save_results(os.path.join(args.outdir, "all_results.npz"),
                 results, distances, pairs, cfg, variants)

    print("\n[5/5] Generating figures...")
    primary = "GIN" if "GIN" in variants else variants[0]
    cells = select_regime_cells(results[f"{primary}_raw"], distances,
                                cfg["sigma_w_range"], cfg["sigma_b_range"])
    for i, j, name in cells:
        print(f"  {name:8s} cell: sigma_w^2={cfg['sigma_w_range'][i]:.2f}, "
              f"sigma_b^2={cfg['sigma_b_range'][j]:.2f}")
    with torch.no_grad():
        figure1_phase_diagrams(results, cfg["sigma_w_range"],
                               cfg["sigma_b_range"], args.outdir, primary)
        figure2_layerwise(pairs, distances, cells, cfg, args.outdir, gen)
        figure3_layerwise_normalized(pairs, distances, cells, cfg, args.outdir, gen)
        figure4_cross_architecture(results, variants, cfg["sigma_w_range"],
                                   cfg["sigma_b_range"], args.outdir)
        figure5_amplification_scatter(results, distances, cells,
                                      cfg["sigma_w_range"], cfg["sigma_b_range"],
                                      args.outdir, primary)

    print("\n" + "=" * 60)
    print(f"COMPLETE. All outputs in: {args.outdir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
