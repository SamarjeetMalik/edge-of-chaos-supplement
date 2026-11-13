#!/usr/bin/env python3
"""
E8 corpus staging -- select >= 40 graphs that can actually separate pi from mu_max.

WHY THIS EXISTS.  The 17-graph pilot (theory/RESULT_spread.md) returned
corr(pi, mu_max) = -0.884, just inside the 0.9 threshold at which
experiments/PREREG_spread.md section 8 declares the test void.  The cause is algebraic,
not accidental:

    pi = ||A||_F^2 / (n mu_max^2) = 2m / (n mu_max^2) = dbar / mu_max^2 = r / mu_max

with  r := dbar / mu_max  in (0, 1],  r = 1 iff the graph is regular
(mu_max >= dbar always, by Perron-Frobenius / Rayleigh on the all-ones vector).

So pi is NOT a free variable: it is 1/mu_max modulated by r.  On the existing corpus
r spans only [0.698, 0.964] -- every one of the 17 graphs is near-regular -- so pi is
little more than a reparametrization of 1/mu_max and the two cannot be told apart.

**The lever is r.**  E8 must span the regularity ratio, not just the spectral radius.
Hub-dominated graphs (stars, double stars, lollipops, barbells, high-m preferential
attachment) push r well below 0.5; regular graphs (cycles, random d-regular, complete,
hypercube, circulant) pin it at exactly 1.  Crossing r against mu_max makes the design
factorial instead of confounded.

The selection below is stratified over (mu_max bin) x (r bin) -- crossed by construction,
not by search over outcomes.  No crossing measurement is read by this script.

Usage:
    python experiments/e8_corpus.py --stage [--target 48] [--out e8_out]
    python experiments/e8_corpus.py --selftest
"""
import argparse
import json
import os
import sys

import numpy as np
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "theory"))

from kronecker_spread import graph_zoo, spectral_functionals  # noqa: E402

TUDATA = os.path.join(_ROOT, "_tudata")
N_LO, N_HI = 8, 100          # plan: corpus widened to n ~ 100
SEED = 7


def props(A):
    """n, m, mu_max, dbar, r, pi for one adjacency matrix."""
    f = spectral_functionals(A)
    n = f["n"]
    dbar = float(A.sum() / n)
    mu = f["x5_mu_max"]
    return dict(n=n, m=int(A.sum() // 2), mu_max=mu, dbar=dbar,
                r=float(dbar / mu) if mu > 0 else 0.0, pi=f["x1_pi"],
                gap_ratio=f["x2_gap_ratio"], deg_disp=f["x4_deg_disp"])


def _ok(G):
    return (N_LO <= G.number_of_nodes() <= N_HI and G.number_of_edges() > 0
            and nx.is_connected(G))


def synthetic_pool():
    """Families chosen to SPAN r, which is the axis the existing corpus lacks."""
    out = []

    def add(lab, G):
        if _ok(G):
            out.append((lab, nx.to_numpy_array(G)))

    # r = 1 exactly: regular graphs.
    for n in (10, 16, 24, 32, 48, 64):
        add(f"cycle-n{n}", nx.cycle_graph(n))
    for n in (8, 12, 16, 24, 32):
        add(f"complete-n{n}", nx.complete_graph(n))
    for d in (3, 4, 5, 6, 8):
        for n in (16, 32, 48):
            if (n * d) % 2 == 0 and d < n:
                add(f"reg-d{d}-n{n}", nx.random_regular_graph(d, n, seed=SEED))
    for k in (3, 4, 5, 6):
        add(f"hypercube-q{k}", nx.hypercube_graph(k))
    for n, offs in [(16, [1, 2]), (24, [1, 3]), (32, [1, 2, 5])]:
        add(f"circulant-n{n}", nx.circulant_graph(n, offs))
    add("petersen", nx.petersen_graph())
    for a in (4, 6, 8, 12):
        add(f"completebip-{a}x{a}", nx.complete_bipartite_graph(a, a))

    # r small: hub-dominated / highly irregular.
    for n in (10, 16, 26, 40, 64):
        add(f"star-n{n}", nx.star_graph(n - 1))
    for a, b in [(6, 6), (10, 10), (16, 16), (24, 24)]:
        add(f"doublestar-{a}-{b}", nx.hypercube_graph(1) if False else _double_star(a, b))
    for a, b in [(3, 12), (4, 20), (6, 30)]:
        add(f"completebip-{a}x{b}", nx.complete_bipartite_graph(a, b))
    for n, m in [(20, 1), (32, 1), (48, 1), (32, 2), (48, 3), (64, 5)]:
        add(f"ba-n{n}-m{m}", nx.barabasi_albert_graph(n, m, seed=SEED))
    for n, k in [(16, 5), (24, 8), (32, 10), (48, 16)]:
        add(f"lollipop-{k}-{n-k}", nx.lollipop_graph(k, n - k))
    for n, k in [(20, 6), (32, 10), (48, 14)]:
        add(f"barbell-{k}-{n-2*k}", nx.barbell_graph(k, max(1, n - 2 * k)))
    for n in (16, 32, 48):
        add(f"wheel-n{n}", nx.wheel_graph(n - 1))

    # intermediate r: paths, trees, ER, WS.
    for n in (12, 24, 40, 64):
        add(f"path-n{n}", nx.path_graph(n))
    for n in (15, 31, 63):
        add(f"bintree-n{n}", nx.balanced_tree(2, int(np.log2(n + 1)) - 1))
    for n in (16, 32, 48):
        add(f"randtree-n{n}", nx.random_labeled_tree(n, seed=SEED))
    for n, p in [(16, 0.3), (24, 0.25), (32, 0.2), (48, 0.12), (64, 0.08)]:
        add(f"er-n{n}-p{p}", nx.erdos_renyi_graph(n, p, seed=SEED))
    for n, k, p in [(16, 4, 0.1), (32, 4, 0.2), (48, 6, 0.3), (64, 6, 0.1)]:
        add(f"ws-n{n}-k{k}", nx.watts_strogatz_graph(n, k, p, seed=SEED))
    return out


def _double_star(a, b):
    """Two hubs joined by an edge, with a and b leaves respectively -- small r."""
    G = nx.Graph()
    G.add_edge(0, 1)
    for i in range(a):
        G.add_edge(0, 2 + i)
    for j in range(b):
        G.add_edge(1, 2 + a + j)
    return G


def tu_pool(per_ds=8):
    """Real graphs across all eight staged TU datasets, spanning n."""
    out = []
    if not os.path.isdir(TUDATA):
        print(f"  ! {TUDATA} missing -- run: tar xzf ../datasets/_tudata.tar.gz")
        return out
    for ds in sorted(os.listdir(TUDATA)):
        try:
            A = np.loadtxt(f"{TUDATA}/{ds}/{ds}_A.txt", delimiter=",", dtype=int)
            ind = np.loadtxt(f"{TUDATA}/{ds}/{ds}_graph_indicator.txt", dtype=int)
        except Exception as e:
            print(f"  ! skipped {ds}: {e}")
            continue
        got, seen_n = 0, set()
        for g in np.unique(ind):
            nodes = np.where(ind == g)[0] + 1
            if not (N_LO <= len(nodes) <= N_HI):
                continue
            lo, hi = nodes.min(), nodes.max()
            sub = A[(A[:, 0] >= lo) & (A[:, 0] <= hi)]
            G = nx.Graph()
            G.add_nodes_from(range(len(nodes)))
            G.add_edges_from((int(u - lo), int(v - lo)) for u, v in sub)
            G.remove_edges_from(nx.selfloop_edges(G))
            if not _ok(G) or G.number_of_nodes() in seen_n:
                continue
            seen_n.add(G.number_of_nodes())
            out.append((f"{ds}-g{got}", nx.to_numpy_array(G)))
            got += 1
            if got >= per_ds:
                break
    return out


def stratify(pool, target, n_mu=4, r_edges=(0.0, 0.5, 0.7, 0.85, 1.001)):
    """Round-robin over (mu_max quantile bin) x (r bin).  Crossed by construction."""
    recs = [(lab, A, props(A)) for lab, A in pool]
    mus = np.array([p["mu_max"] for _, _, p in recs])
    mu_edges = np.quantile(mus, np.linspace(0, 1, n_mu + 1))
    mu_edges[-1] += 1e-9

    cells = {}
    for lab, A, p in recs:
        i = int(np.clip(np.searchsorted(mu_edges, p["mu_max"], "right") - 1, 0, n_mu - 1))
        j = int(np.clip(np.searchsorted(r_edges, p["r"], "right") - 1, 0, len(r_edges) - 2))
        cells.setdefault((i, j), []).append((lab, A, p))

    for v in cells.values():                     # spread within a cell by pi
        v.sort(key=lambda t: t[2]["pi"])

    chosen, k = [], 0
    order = sorted(cells)
    while len(chosen) < target:
        added = False
        for key in order:
            if k < len(cells[key]):
                chosen.append(cells[key][k])
                added = True
                if len(chosen) >= target:
                    break
        if not added:
            break
        k += 1
    return chosen, cells, mu_edges


def report(chosen, tag):
    pis = np.array([p["pi"] for _, _, p in chosen])
    mus = np.array([p["mu_max"] for _, _, p in chosen])
    rs = np.array([p["r"] for _, _, p in chosen])
    c_pi = float(np.corrcoef(pis, mus)[0, 1])
    c_r = float(np.corrcoef(rs, mus)[0, 1])
    print(f"\n  == {tag}: {len(chosen)} graphs ==")
    print(f"     mu_max {mus.min():.3f}..{mus.max():.3f}   "
          f"pi {pis.min():.4f}..{pis.max():.4f}   r {rs.min():.3f}..{rs.max():.3f}")
    print(f"     corr(pi, mu_max) = {c_pi:+.3f}    corr(r, mu_max) = {c_r:+.3f}")
    if abs(c_pi) > 0.9:
        print("     -> VOID by PREREG s.8 (|corr| > 0.9). Corpus cannot separate them.")
    elif abs(c_pi) > 0.5:
        print("     -> above the |corr| < 0.5 target; separable but not comfortably.")
    else:
        print("     -> meets the |corr| < 0.5 target set in theory/RESULT_spread.md.")
    return dict(n_graphs=len(chosen), corr_pi_mu=c_pi, corr_r_mu=c_r,
                pi_range=[float(pis.min()), float(pis.max())],
                mu_range=[float(mus.min()), float(mus.max())],
                r_range=[float(rs.min()), float(rs.max())])


def stage(target, outdir):
    pool = synthetic_pool() + tu_pool()
    legacy = graph_zoo()
    print(f"=== E8 corpus staging ===")
    print(f"  candidate pool: {len(pool)} graphs ({N_LO} <= n <= {N_HI}, connected)")
    print(f"  legacy corpus:  {len(legacy)} graphs (kept, for continuity with Table 2)")

    report([(l, A, props(A)) for l, A in legacy], "legacy 17 (for reference)")

    chosen, cells, mu_edges = stratify(pool, target)
    print(f"\n  mu_max bin edges: {np.round(mu_edges, 3).tolist()}")
    print(f"  occupied (mu bin, r bin) cells: {len(cells)} of {4*4}")
    stats_new = report(chosen, f"E8 selection")

    legacy_labels = {l for l, _ in legacy}
    combined = chosen + [(l, A, props(A)) for l, A in legacy if l not in
                         {c[0] for c in chosen}]
    stats_all = report(combined, "E8 selection + legacy 17 (the run corpus)")

    print(f"\n  {'graph':<22}{'n':>4}{'m':>5}{'mu_max':>9}{'r':>7}{'pi':>9}")
    for lab, _, p in sorted(combined, key=lambda t: t[2]["r"]):
        mark = " *" if lab in legacy_labels else "  "
        print(f" {mark}{lab:<22}{p['n']:>4}{p['m']:>5}{p['mu_max']:>9.3f}"
              f"{p['r']:>7.3f}{p['pi']:>9.4f}")
    print("   (* = legacy graph, already measured)")

    os.makedirs(outdir, exist_ok=True)
    rows = [dict(graph=lab, g6=nx.to_graph6_bytes(nx.from_numpy_array(A),
                                                  header=False).strip().decode(),
                 legacy=lab in legacy_labels, **p)
            for lab, A, p in combined]
    path = os.path.join(outdir, "e8_corpus.json")
    json.dump(dict(target=target, n_graphs=len(rows),
                   stats_new=stats_new, stats_all=stats_all,
                   note="pi = r/mu_max with r = dbar/mu_max <= 1; r is the free lever",
                   graphs=rows), open(path, "w"), indent=1)
    print(f"\n  wrote {path}  ({len(rows)} graphs, graph6-embedded for the offline runner)")
    return 0


def selftest():
    print("=== e8_corpus selftest ===")
    fails = []

    # The identity the whole design rests on.
    worst_id, worst_r = 0.0, 0.0
    for lab, A in synthetic_pool()[:40]:
        p = props(A)
        worst_id = max(worst_id, abs(p["pi"] - p["r"] / p["mu_max"]))
        worst_r = max(worst_r, p["r"] - 1.0)
    ok = worst_id < 1e-10
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] pi == r / mu_max            max dev {worst_id:.3e}")
    ok = worst_r < 1e-9
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] r <= 1 (mu_max >= dbar)     max excess {worst_r:.3e}")

    # Regular graphs must sit at r = 1 exactly; stars must sit well below.
    reg = props(nx.to_numpy_array(nx.random_regular_graph(4, 32, seed=1)))
    star = props(nx.to_numpy_array(nx.star_graph(39)))
    ok = abs(reg["r"] - 1.0) < 1e-9 and star["r"] < 0.5
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] r spans the lever           4-regular r={reg['r']:.4f}, "
          f"star(n=40) r={star['r']:.4f}")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--target", type=int, default=48)
    ap.add_argument("--out", default=os.path.join(_ROOT, "e8_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.stage:
        rc |= stage(a.target, a.out)
    if not (a.selftest or a.stage):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
