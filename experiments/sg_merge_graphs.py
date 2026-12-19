#!/usr/bin/env python3
"""S-g on graphs: do nearby inputs merge or separate at depth L = 16F in message-passing networks on irregular graphs?
(pre-registration: experiments/PREREG_sg_merge_graphs.md, written and committed before any registered cell was run)

The MLP test (experiments/sg_merge.py) carried over to graphs, with nothing else changed.
Network: tanh message-passing network at sigma_b = 0 on the graph-active ray, z = sigma_s H W_s + sigma_n A H W_n with
sigma_n = 1/(2 mu_max), so g = sigma_s^2 + 1/4; float64 on CUDA. H is (nodes, F).
Inputs: every node gets its own MNIST PCA-64 vector (iclr_out/e1_mnist_pca64.npz); an input X is (nodes, 64). It is paired with
X' = X + eps D, D a random direction orthogonal to X (Frobenius), eps set so that 1 - cos(X, X') = 1e-4 exactly, the cosine taken
over all node features at once. Both inputs pass through the same weights. The difference v = h' - h is carried exactly, as in
sg_merge.py. Statistic: M(g) = median over pairs and draws of log(1 - c_L) - log(1 - c_0), c the cosine of the two hidden states
over all nodes and channels.

Usage: python experiments/sg_merge_graphs.py selftest             (n = 1, A = [[2]]: must equal sg_merge.py's field exactly; CPU)
       python experiments/sg_merge_graphs.py smoke --device cpu   (F = 8, L = 64 on one graph: pipeline check, not a registered cell)
       python experiments/sg_merge_graphs.py run --graph DD-g3 --F 32 --device cuda:0 [--linear]
       python experiments/sg_merge_graphs.py analyze
"""
import argparse, json, math, os, sys
import numpy as np
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
import sg_merge as SG

GRAPHS = ("rr4-n32", "DD-g3", "ENZYMES-g7", "IMDB-BINARY-g5", "PROTEINS-g0")       # control first; then the four irregular graphs
WIDTHS = (32, 128)
NPAIRS, NDRAWS, DRAW0, GAP = 64, 16, 300, 1e-4
OUT = os.path.join(ROOT, "theory_out", "sg_merge_graphs")


def graph(name):
    if name == "rr4-n32":
        return nx.to_numpy_array(nx.random_regular_graph(4, 32, seed=7))            # the regular control of the width study
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    return nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode()))


def pairs(n_nodes, npairs, seed=0):
    """X: (npairs, n_nodes, 64) and V0 = X' - X, orthogonal to X, with 1 - cos(X, X') = GAP over all node features."""
    Z = np.load(os.path.join(ROOT, "iclr_out", "e1_mnist_pca64.npz"))["Xte"]
    rng = np.random.default_rng(seed)
    X = Z[rng.choice(len(Z), npairs * n_nodes, replace=False)].astype(np.float64)
    X *= math.sqrt(X.shape[1]) / np.linalg.norm(X, axis=1, keepdims=True)           # every node's vector has |x|^2 = 64
    X = X.reshape(npairs, n_nodes, -1)
    D = rng.standard_normal(X.shape)
    D -= (D * X).sum((1, 2), keepdims=True) * X / (X * X).sum((1, 2), keepdims=True)
    D /= np.sqrt((D * D).sum((1, 2), keepdims=True))
    c0 = 1 - GAP; eps = np.sqrt((X * X).sum((1, 2), keepdims=True)) * math.sqrt(1 / c0 ** 2 - 1)
    return X, eps * D


def field(A, F, L, gs, draw, device, linear=False, XV=None):
    """log(1 - c_L) - log(1 - c_0) for every (g, pair): array (len(gs), npairs). A: (n, n) numpy."""
    import torch
    dev = torch.device(device); dt = torch.float64
    n = A.shape[0]; mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 1.0 / (2 * mu)
    X, V0 = XV if XV is not None else pairs(n, NPAIRS)
    At = torch.as_tensor(A, dtype=dt, device=dev)
    gen = torch.Generator(device=dev); gen.manual_seed(DRAW0 + draw)
    Win = torch.randn((X.shape[-1], F), dtype=dt, device=dev, generator=gen) / math.sqrt(X.shape[-1])
    ss = torch.as_tensor(np.sqrt(gs - 0.25), dtype=dt, device=dev).view(-1, 1, 1, 1)   # sigma_s per grid point
    h = (torch.as_tensor(X, dtype=dt, device=dev) @ Win).expand(len(gs), -1, -1, -1).clone()    # (g, pairs, nodes, F)
    v = (torch.as_tensor(V0, dtype=dt, device=dev) @ Win).expand(len(gs), -1, -1, -1).clone()
    omc = lambda a, b: SG.one_minus_c(a.flatten(2), b.flatten(2))                               # cosine over nodes and channels
    lc0 = torch.log(omc(h, v))
    for _ in range(L):
        Ws = torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F)
        Wn = torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F)
        z = ss * (h @ Ws) + sn * ((At @ h) @ Wn); d = ss * (v @ Ws) + sn * ((At @ v) @ Wn)
        if linear:                                                                  # homogeneous: a common rescale is exact
            s = z.flatten(1).norm(dim=1).view(-1, 1, 1, 1); h, v = z / s, d / s
        else:                                                                       # tanh is not homogeneous: never rescale
            tz = torch.tanh(z); h, v = tz, torch.tanh(d) * (1 - tz * torch.tanh(z + d))
    return (torch.log(omc(h, v)) - lc0).cpu().numpy()


def run(name, F, device, linear=False):
    os.makedirs(OUT, exist_ok=True)
    A = graph(name); s, gs = SG.grid(F); L = 16 * F
    M = np.array([field(A, F, L, gs, k, device, linear) for k in range(NDRAWS)])    # (draws, g, pairs)
    tag = f"{name}_F{F}{'_linear' if linear else ''}"
    np.savez(os.path.join(OUT, tag + ".npz"), M=M, s=s, g=gs, F=F, L=L, graph=name)
    print(f"{tag}: stored {M.shape}", flush=True)                                   # no outcome printed while running


def analyze():
    """Rule of PREREG_sg_merge_graphs.md. Per cell: VOID / FALSIFIED / SUPPORTED / DISPLACED (H1 only)."""
    rng = np.random.default_rng(0); out = {}; cells = []
    for name in GRAPHS:
        for F in WIDTHS:
            p, pl = (os.path.join(OUT, f"{name}_F{F}{t}.npz") for t in ("", "_linear"))
            if not (os.path.exists(p) and os.path.exists(pl)):
                print(f"{name} F={F}: missing"); cells.append("MISSING"); continue
            d, dl = np.load(p), np.load(pl); s, M, Ml = d["s"], d["M"], dl["M"]
            finite = int(np.isfinite(M).all(axis=(1, 2)).sum())
            pt, ci, med = SG.switch_ci(s, M, rng); medl = np.median(Ml.transpose(1, 0, 2).reshape(len(s), -1), axis=1)
            lin_ok = bool((medl < 0).all())
            if not lin_ok or finite < 12:
                v = "VOID"
            elif not np.isfinite(pt) or ci[0] <= 0 <= ci[1]:
                v = "FALSIFIED"
            elif pt >= 0.7 * SG.SQ[F]:
                v = "SUPPORTED"
            else:
                v = "DISPLACED"
            cells.append(v)
            out[f"{name}:F{F}"] = dict(graph=name, F=F, switch=pt, ci=ci, s_q_regular=SG.SQ[F], ratio_to_regular=pt / SG.SQ[F],
                                       gain_pct_beyond_linearized=100 * (math.exp(pt * math.sqrt(3 / F)) - 1) if np.isfinite(pt) else None,
                                       linear_all_negative=lin_ok, finite_draws=finite, verdict=v,
                                       median_curve=med.tolist(), linear_median_curve=medl.tolist(), s=s.tolist())
            print(f"{name:15s} F={F:4d}: switch at {pt:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (nu sqrt(F/3)); regular-graph C_q {SG.SQ[F]:.3f}; "
                  f"linear control all negative: {lin_ok}; finite draws {finite}/{NDRAWS} -> {v}")
    V = ("INCOMPLETE" if "MISSING" in cells else "VOID" if "VOID" in cells else "FALSIFIED" if "FALSIFIED" in cells else
         "SUPPORTED" if all(c == "SUPPORTED" for c in cells) else "INCONCLUSIVE")
    print("VERDICT:", V); out["verdict"] = V
    json.dump(out, open(os.path.join(ROOT, "theory_out", "sg_merge_graphs_analysis.json"), "w"), indent=1)


def selftest():
    """With one node and A = [[2]] the network is sg_merge.py's MLP: same inputs and same draws must give the same field."""
    F, L = 8, 48; s, gs = SG.grid(F, 4); X, V0 = SG.pairs(SG.NPAIRS)
    for lin in (False, True):
        a = SG.field(F, L, gs, 0, "cpu", linear=lin)
        b = field(np.array([[2.0]]), F, L, gs, 0, "cpu", linear=lin, XV=(X[:, None, :], V0[:, None, :]))
        err = float(np.max(np.abs(a - b))); print(f"selftest ({'linear' if lin else 'tanh'}): max |graph code - MLP code| = {err:.2e}")
        if not (np.isfinite(a).all() and err < 1e-9):
            print("FAIL"); sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "smoke", "run", "analyze"]); ap.add_argument("--F", type=int, default=32)
    ap.add_argument("--graph", default="DD-g3"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--linear", action="store_true")
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    elif a.mode == "analyze":
        analyze()
    elif a.mode == "smoke":
        s, gs = SG.grid(8, 4); A = graph(a.graph)
        r = field(A, 8, 64, gs, 0, a.device); rl = field(A, 8, 64, gs, 0, a.device, linear=True)
        print("smoke shapes", r.shape, rl.shape, "finite:", np.isfinite(r).all(), np.isfinite(rl).all())
    else:
        run(a.graph, a.F, a.device, a.linear)
