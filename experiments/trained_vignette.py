#!/usr/bin/env python3
"""
trained_vignette.py -- "does it hold away from initialisation?" (review blocker B3).

Every headline result in the project is at RANDOM init. The standard reviewer
question is whether the distance-tracking survives TRAINING. This trains a plain
GIN graph-classifier, then repeats the taxonomy phase analysis with the TRAINED
(fixed) weights: it correlates the trained network's pairwise representation
distance against each graph distance (spectral / heat / effective-resistance /
1-WL) over a graph pool, and reports the Spearman ordering. The random-init
result (C6) had spectral leading (rho=0.856); the question is whether a trained
net keeps that ordering.

Plain torch only (no torch_geometric -- the cluster has no internet). Smoke uses a
synthetic 2-family task; the cluster run points --tudir at a PRE-STAGED TU dataset
(MUTAG / PROTEINS: DS_A.txt, DS_graph_indicator.txt, DS_graph_labels.txt).

Repo idiom:
    python trained_vignette.py --selftest       # training lowers loss; analysis runs
    python trained_vignette.py --smoke          # tiny synthetic, few epochs, CPU
    python trained_vignette.py --full --gpu 0 --tudir /path/MUTAG   # the cluster
"""
import argparse
import json
import os
import sys

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--gpu", type=int, default=None)
_pre.add_argument("--smoke", action="store_true")
_pre.add_argument("--selftest", action="store_true")
_known, _ = _pre.parse_known_args()
if _known.smoke or _known.selftest:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
elif _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import ip_final_complete as ipc  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 20260713


def synthetic_dataset(n_per_class, rng):
    """Two easily separable graph families: Erdos-Renyi vs Barabasi-Albert."""
    data = []
    for _ in range(n_per_class):
        n = int(rng.integers(12, 20))
        er = ipc.get_largest_cc(nx.erdos_renyi_graph(n, 0.25, seed=int(rng.integers(0, 2**31))))
        ba = nx.barabasi_albert_graph(n, 2, seed=int(rng.integers(0, 2**31)))
        data.append((nx.convert_node_labels_to_integers(er), 0))
        data.append((nx.convert_node_labels_to_integers(ba), 1))
    rng.shuffle(data)
    return data


def load_tu(tudir):
    """Parse the standard TU graph-classification text format (no torch_geometric)."""
    name = os.path.basename(tudir.rstrip("/\\"))
    def _read(suffix):
        with open(os.path.join(tudir, f"{name}_{suffix}.txt")) as fh:
            return [ln.strip() for ln in fh if ln.strip()]
    edges = [tuple(int(x) for x in ln.split(",")) for ln in _read("A")]
    gind = [int(x) for x in _read("graph_indicator")]
    glab = [int(x) for x in _read("graph_labels")]
    node2graph = {i + 1: g for i, g in enumerate(gind)}
    graphs = {g: nx.Graph() for g in set(gind)}
    for i, g in enumerate(gind):
        graphs[g].add_node(i + 1)
    for u, v in edges:
        graphs[node2graph[u]].add_edge(u, v)
    labs = sorted(set(glab))
    lab2idx = {l: i for i, l in enumerate(labs)}
    data = []
    for g in sorted(graphs):
        G = ipc.get_largest_cc(graphs[g])
        if G.number_of_nodes() >= 3:
            data.append((nx.convert_node_labels_to_integers(G), lab2idx[glab[g - 1]]))
    return data


def _degree_feat(G, d):
    A = torch.tensor(nx.to_numpy_array(G, nodelist=sorted(G.nodes())),
                     dtype=torch.float32, device=DEVICE)
    dg = A.sum(1)
    H0 = torch.zeros(G.number_of_nodes(), d, device=DEVICE)
    H0[:, 0] = dg / dg.max().clamp(min=1.0)
    if d > 1:
        H0[:, 1] = 1.0
    return A, H0


class MPNN(nn.Module):
    """Trainable message-passing net with a selectable aggregation:
    gin (sum, H+AH), sage (mean, H+AH/deg), gcn (sym-normalised (A+I)).
    L shared-W layers, sum readout, linear head; exposes the pooled rep."""
    def __init__(self, d, L, n_classes, arch="gin"):
        super().__init__()
        self.L, self.arch = L, arch
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(L)])
        self.head = nn.Linear(d, n_classes)

    def _prop(self, A):
        n = A.shape[0]
        if self.arch == "gin":
            return lambda X: X + A @ X
        if self.arch == "sage":
            deg = A.sum(1, keepdim=True).clamp(min=1.0)
            return lambda X: X + (A @ X) / deg
        if self.arch == "gcn":
            At = A + torch.eye(n, device=A.device)
            dh = At.sum(1).clamp(min=1.0).pow(-0.5)
            An = dh.unsqueeze(1) * At * dh.unsqueeze(0)
            return lambda X: An @ X
        raise ValueError(self.arch)

    def represent(self, A, H):
        prop = self._prop(A)
        for lin in self.layers:
            H = torch.tanh(lin(prop(H)))
        return H.sum(0)                     # (d,) sum readout

    def forward(self, A, H):
        return self.head(self.represent(A, H))


def train(model, data, d, epochs, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossfn = nn.CrossEntropyLoss()
    feats = [(_degree_feat(G, d), y) for G, y in data]
    first = last = None
    for ep in range(epochs):
        opt.zero_grad()
        loss = 0.0
        for (A, H), y in feats:
            logit = model(A, H).unsqueeze(0)
            loss = loss + lossfn(logit, torch.tensor([y], device=DEVICE))
        loss = loss / len(feats)
        loss.backward()
        opt.step()
        if ep == 0:
            first = float(loss)
        last = float(loss)
    with torch.no_grad():
        acc = np.mean([int(model(A, H).argmax().item() == y) for (A, H), y in feats])
    return first, last, float(acc)


def phase_analysis(model, pool, d):
    """Spearman(trained representation distance, graph distance) per metric over
    all pairs in `pool`. Returns {metric: rho}."""
    reps = []
    with torch.no_grad():
        for G in pool:
            A, H = _degree_feat(G, d)
            reps.append(model.represent(A, H).cpu().numpy())
    idx = [(i, j) for i in range(len(pool)) for j in range(i + 1, len(pool))]
    rep_d = np.array([np.linalg.norm(reps[i] - reps[j]) for i, j in idx])
    metrics = {
        "spectral": ipc.spectral_distance,
        "heat": ipc.heat_kernel_distance,
        "WL": lambda a, b: ipc.wl_distance(a, b, 4),
        "effres": _d_eff,
    }
    out = {}
    for name, fn in metrics.items():
        gd = np.array([fn(pool[i], pool[j]) for i, j in idx])
        rho, _ = spearmanr(rep_d, gd)
        out[name] = float(rho)
    return out


def _d_eff(g1, g2):
    R1 = _res(nx.to_numpy_array(g1, nodelist=sorted(g1.nodes())))
    R2 = _res(nx.to_numpy_array(g2, nodelist=sorted(g2.nodes())))
    m = max(R1.shape[0], R2.shape[0])
    P1 = np.zeros((m, m)); P1[:R1.shape[0], :R1.shape[0]] = R1
    P2 = np.zeros((m, m)); P2[:R2.shape[0], :R2.shape[0]] = R2
    return float(np.linalg.norm(P1 - P2, "fro"))


def _res(A):
    L = np.diag(A.sum(1)) - A
    Lp = np.linalg.pinv(L)
    dd = np.diag(Lp)
    return dd[:, None] + dd[None, :] - 2 * Lp


def run(data, d, L, epochs, n_pool, outdir, seed, arch="gin"):
    torch.manual_seed(seed)
    n_classes = len(set(y for _, y in data))
    model = MPNN(d, L, n_classes, arch=arch).to(DEVICE)
    first, last, acc = train(model, data, d, epochs)
    print(f"  [{arch}] train loss {first:.4f} -> {last:.4f}  train acc={acc:.3f}")
    pool = [G for G, _ in data[:n_pool]]
    rhos = phase_analysis(model, pool, d)
    ordering = sorted(rhos, key=lambda k: -abs(rhos[k]))
    print(f"  trained-net distance-tracking (|Spearman|): "
          + ", ".join(f"{k}={rhos[k]:+.3f}" for k in ordering))
    summary = {
        "experiment": "trained_vignette", "n_graphs": len(data),
        "n_classes": n_classes, "arch": arch, "net": {"d": d, "L": L, "epochs": epochs},
        "train_loss_first": first, "train_loss_last": last, "train_acc": acc,
        "n_pool": len(pool), "spearman_by_metric": rhos,
        "ordering_by_abs_rho": ordering,
        "reading": "If |rho| is largest for spectral, the taxonomy ordering (C6, "
                   "spectral-leading at random init) SURVIVES training.",
    }
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"  wrote {path}")
    return summary


def selftest():
    """Training must reduce the loss (the net actually learns the 2-family task)
    and the phase analysis must return finite Spearman correlations."""
    rng = np.random.default_rng(0)
    data = synthetic_dataset(12, rng)
    torch.manual_seed(SEED)
    model = MPNN(16, 3, 2, arch="gin").to(DEVICE)
    first, last, acc = train(model, data, 16, epochs=40)
    assert last < first, f"training did not reduce loss ({first:.3f}->{last:.3f})"
    rhos = phase_analysis(model, [G for G, _ in data[:10]], 16)
    assert all(np.isfinite(v) for v in rhos.values()), f"non-finite rho: {rhos}"
    print(f"SELFTEST PASS: loss {first:.3f}->{last:.3f} (acc={acc:.2f}); "
          f"phase analysis returned {len(rhos)} finite Spearmans "
          f"(spectral={rhos['spectral']:+.2f}).")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--tudir", type=str, default=None, help="pre-staged TU dataset dir")
    ap.add_argument("--arch", type=str, default="gin", help="gin|sage|gcn")
    ap.add_argument("--max_graphs", type=int, default=0, help="cap training set (0=all)")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed (for across-seed CIs)")
    ap.add_argument("--outdir", type=str, default="trained_vignette_out")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    print(f"[device] {DEVICE}")
    rng = np.random.default_rng(SEED)
    if a.smoke:
        run(synthetic_dataset(10, rng), d=16, L=3, epochs=30, n_pool=12,
            outdir=a.outdir, seed=SEED, arch=a.arch)
    else:
        data = load_tu(a.tudir) if a.tudir else synthetic_dataset(60, rng)
        if a.max_graphs and len(data) > a.max_graphs:
            import random as _r; _r.Random(SEED).shuffle(data)
            data = data[:a.max_graphs]
        print(f"  dataset: {'TU:' + a.tudir if a.tudir else 'synthetic'} "
              f"({len(data)} graphs), arch={a.arch}")
        run(data, d=32, L=5, epochs=200, n_pool=40, outdir=a.outdir, seed=a.seed, arch=a.arch)


if __name__ == "__main__":
    main()
