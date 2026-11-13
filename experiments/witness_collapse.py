#!/usr/bin/env python3
"""
witness_collapse.py -- the "money experiment" (review blocker B3).

Robustness collapse on 1-WL-equivalent, distance-distinct witness pairs.

Getting an HONEST separation signal took three tries (documented so the paper
doesn't repeat them):
  1. Plain GIN + degree features -> ||z1-z2|| = 0 exactly. A GIN's ceiling IS
     1-WL (Xu 2019), so it cannot separate a 1-WL-equivalent pair.
  2. Random node features (RNF, >1-WL) + SUM readout -> still ~0: RNF lift the
     network above 1-WL (per-node embeddings DO differ, gap ~0.17), but the sum
     readout cancels the node-level difference (mean readouts equal to ~1e-5).
     The readout, not the features, was the killer -- exactly the S1 confound.
  3. FIX: RNF + the permutation-invariant SORTED representation, averaged over
     RNF draws. E_rnf[ sort_nodes(H) ] is a deterministic graph descriptor that
     (a) is IDENTICAL for isomorphic graphs (permutation-invariant -> the
     iso-control separation is machine-zero), and (b) SEPARATES 1-WL-equivalent
     non-isomorphic graphs, with the separation GROWING with depth (the
     propagation-amplifies-topology signature).

Separation := || E_rnf[sort(H(G1))] - E_rnf[sort(H(G2))] ||  (shared random net).
Then:
    alpha_1WL  = separation / 0        -> +inf   (collapse: the net separates a
                                                  pair a distance calls equal)
    alpha_eff  = separation / d_eff    -> finite (effective resistance is
                                                  over-discriminative -> bounded)

The single cleanest empirical signature of the taxonomy (Prop 4.2 / Thm 6.2).
Reported as an 8-seed mean with a 95% bootstrap CI; the iso-control separation
is reported alongside as the (machine-zero) noise floor. alpha_1WL is +inf
exactly (d_1WL = 0), no estimation needed.

Repo idiom (matches ip_final_complete.py):
    python witness_collapse.py --selftest        # iso-control ~0 < witness > 0
    python witness_collapse.py --smoke           # tiny, CPU, 3 seeds
    python witness_collapse.py --full --gpu 0    # 8 seeds, full depth (the cluster)

Reuses ip_final_complete.py for the witness pair and the graph distances;
the sorted-representation GIN forward is local so ip_final_complete is untouched.
"""
import argparse
import json
import os
import sys

# --gpu / CPU selection must happen BEFORE torch is imported (via ip_final).
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--gpu", type=int, default=None)
_pre.add_argument("--smoke", action="store_true")
_pre.add_argument("--selftest", action="store_true")
_known, _ = _pre.parse_known_args()
if _known.smoke or _known.selftest:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # force CPU
elif _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ip_final_complete as ipc  # noqa: E402

SEEDS_FULL = (42, 7, 13, 21, 37, 55, 71, 89)     # project 8-seed protocol
# Representative "sees-structure" regime (same stds as ipc.graph_sensitivity_check).
SIGMA_W2, SIGMA_B2 = 1.5, 0.5


def _wl_hash(G):
    return nx.weisfeiler_lehman_graph_hash(G, iterations=G.number_of_nodes())


def witness_pairs(max_pairs, rng):
    """1-WL-equivalent (d_1WL=0), non-isomorphic pairs. The canonical
    K3,3-vs-prism pair first, then more found by bucketing random connected
    graphs on n in {6,7} by their 1-WL hash and pairing within a bucket."""
    pairs = [ipc.make_witness_pair()]                 # guaranteed witness
    buckets = {}
    for _ in range(4000):
        if len(pairs) >= max_pairs:
            break
        n = int(rng.choice([6, 7]))
        p = float(rng.uniform(0.3, 0.6))
        G = ipc.get_largest_cc(nx.erdos_renyi_graph(n, p, seed=int(rng.integers(0, 2**31))))
        if G.number_of_nodes() != n:
            continue
        G = nx.convert_node_labels_to_integers(G)
        h = (n, _wl_hash(G))
        for H in buckets.get(h, []):
            if not nx.is_isomorphic(G, H):
                pairs.append((G, H))
                break
        buckets.setdefault(h, []).append(G)
    return pairs[:max_pairs]


def _mean_sorted_rep(A, rnf, Ws, bs):
    """E_rnf[ sort_nodes(H) ] -- a permutation-invariant graph descriptor.
    H is a random GIN (sum aggregation, tanh) on random node features `rnf`; the
    per-node embeddings are column-sorted (permutation-invariant, non-cancelling)
    then averaged over the RNF-draw (batch) axis."""
    H = rnf
    for W, b in zip(Ws, bs):
        H = torch.tanh((H + A @ H) @ W.transpose(1, 2) + b)
    return torch.sort(H, dim=1).values.flatten(1).mean(0)    # (n*d,)


def separation(g1, g2, L, d, S, seed):
    """|| descriptor(G1) - descriptor(G2) || under a SHARED random net AND
    COMMON random node features (variance reduction). Because the sorted readout
    is permutation-invariant, isomorphic graphs then cancel EXACTLY (iso-control
    -> 0) and the residual is pure topology. Witness pairs are equal-size."""
    A1, n1 = ipc.graph_to_torch(g1)
    A2, n2 = ipc.graph_to_torch(g2)
    assert n1 == n2, "witness pairs must be equal-size for the coupled descriptor"
    gen = torch.Generator(device=ipc.DEVICE)
    gen.manual_seed(seed)
    sw, sb = float(np.sqrt(SIGMA_W2 / d)), float(np.sqrt(SIGMA_B2))
    Ws = [torch.randn(S, d, d, generator=gen, device=ipc.DEVICE) * sw for _ in range(L)]
    bs = [torch.randn(S, 1, d, generator=gen, device=ipc.DEVICE) * sb for _ in range(L)]
    rnf = torch.randn(S, n1, d, generator=gen, device=ipc.DEVICE)   # COMMON to both
    dsc1 = _mean_sorted_rep(A1, rnf, Ws, bs)
    dsc2 = _mean_sorted_rep(A2, rnf, Ws, bs)
    return float(torch.norm(dsc1 - dsc2).item())


def bootstrap_ci(values, n_boot=10000, ci=95, seed=0):
    """95% bootstrap CI of the mean of `values` (a 1-D array)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(v.mean()), (float(lo), float(hi))


def run(seeds, L, d, S, max_pairs, outdir):
    rng = np.random.default_rng(20260713)
    pairs = witness_pairs(max_pairs, rng)
    print(f"[witness_collapse] {len(pairs)} 1-WL-equivalent witness pair(s), "
          f"RNF-GIN L={L} d={d} draws={S}, seeds={list(seeds)}")

    d_wl = np.array([ipc.wl_distance(g1, g2, L) for g1, g2 in pairs])
    d_eff = np.array([_d_eff(g1, g2) for g1, g2 in pairs])
    d_ged = np.array([ipc.ged_proxy_distance(g1, g2) for g1, g2 in pairs])
    assert np.all(d_wl < 1e-9), f"non-witness slipped in: d_1WL={d_wl}"

    # iso-control noise floor (permutation-invariance => ~machine-zero)
    gc = ipc.make_witness_pair()[0]
    gcr = nx.relabel_nodes(gc, {i: (i + 3) % gc.number_of_nodes() for i in gc.nodes()})

    sep_by_seed, iso_by_seed = [], []
    for s in seeds:
        seps = [separation(g1, g2, L, d, S, s) for g1, g2 in pairs]
        sep_by_seed.append(float(np.mean(seps)))
        iso_by_seed.append(separation(gc, gcr, L, d, S, s))
        print(f"  seed {s:3d}: witness sep={sep_by_seed[-1]:.5f}  "
              f"iso-control={iso_by_seed[-1]:.2e}")
    sep_by_seed = np.array(sep_by_seed)

    sep_mean, sep_ci = bootstrap_ci(sep_by_seed)
    ae_mean, ae_ci = bootstrap_ci(sep_by_seed / d_eff.mean())
    ag_mean, ag_ci = bootstrap_ci(sep_by_seed / d_ged.mean())

    summary = {
        "experiment": "witness_collapse",
        "separation_definition": "|| E_rnf[sort_nodes(H(G1))] - E_rnf[sort_nodes(H(G2))] ||",
        "n_witness_pairs": len(pairs),
        "gin": {"L": L, "d": d, "n_rnf_draws": S, "sigma_w2": SIGMA_W2,
                "sigma_b2": SIGMA_B2, "features": "random (RNF, >1-WL)",
                "readout": "column-sorted node embeddings (permutation-invariant)"},
        "seeds": list(seeds),
        "witness_separation": {"mean": sep_mean, "ci95": sep_ci,
                               "per_seed": sep_by_seed.tolist()},
        "iso_control_noise_floor": {"mean": float(np.mean(iso_by_seed)),
                                    "per_seed": iso_by_seed},
        "d_1WL_mean": float(d_wl.mean()),          # 0 by construction
        "d_eff_mean": float(d_eff.mean()),
        "d_ged_proxy_mean": float(d_ged.mean()),
        "alpha_1WL": "inf",                        # separation/0 -- collapse
        "alpha_eff": {"mean": ae_mean, "ci95": ae_ci},
        "alpha_ged_proxy": {"mean": ag_mean, "ci95": ag_ci},
        "permutation_p": "n/a (d_1WL=0 is exact; the inferential object is the "
                         "witness-separation CI excluding the iso-control floor)",
        "reading": "RNF (>1-WL) + sorted readout: the random GNN's expected "
                   "representation separates 1-WL-equivalent graphs (witness sep "
                   ">> iso-control ~0) => alpha_1WL=inf (collapse) while alpha_eff "
                   "is finite (effective resistance is over-discriminative).",
    }
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "summary.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"  witness sep mean={sep_mean:.5f} 95%CI={sep_ci}")
    print(f"  iso-control floor={np.mean(iso_by_seed):.2e}  "
          f"(witness > floor: {sep_ci[0] > 10 * np.mean(iso_by_seed)})")
    print(f"  alpha_eff mean={ae_mean:.5f}  alpha_1WL=inf (d_1WL=0)")
    print(f"  wrote {path}")
    return summary


def _d_eff(g1, g2):
    """Graph-level effective-resistance distance ||R1 - R2||_F on equal-size,
    node-sorted graphs (the witness pairs are all equal size)."""
    R1 = _resistance_matrix(nx.to_numpy_array(g1, nodelist=sorted(g1.nodes())))
    R2 = _resistance_matrix(nx.to_numpy_array(g2, nodelist=sorted(g2.nodes())))
    m = max(R1.shape[0], R2.shape[0])
    P1 = np.zeros((m, m)); P1[:R1.shape[0], :R1.shape[0]] = R1
    P2 = np.zeros((m, m)); P2[:R2.shape[0], :R2.shape[0]] = R2
    return float(np.linalg.norm(P1 - P2, "fro"))


def _resistance_matrix(A):
    L = np.diag(A.sum(1)) - A
    Lp = np.linalg.pinv(L)
    d = np.diag(Lp)
    return d[:, None] + d[None, :] - 2 * Lp


def selftest():
    """Validate before any full run: (1) every witness pair is non-isomorphic yet
    1-WL-equivalent (d_1WL=0); (2) effres separates the canonical pair; (3) the
    descriptor is proper -- an ISOMORPHIC pair gives ~machine-zero separation
    (permutation invariance) while the witness pair separates strictly more."""
    rng = np.random.default_rng(0)
    pairs = witness_pairs(6, rng)
    assert len(pairs) >= 1, "no witness pairs built"
    for g1, g2 in pairs:
        assert not nx.is_isomorphic(g1, g2), "witness pair is isomorphic"
        assert ipc.wl_distance(g1, g2, g1.number_of_nodes()) < 1e-9, "d_1WL != 0"
    g1, g2 = ipc.make_witness_pair()
    assert _d_eff(g1, g2) > 1e-6, "effres should separate K3,3 vs prism"

    g1r = nx.relabel_nodes(g1, {i: (i + 3) % g1.number_of_nodes() for i in g1.nodes()})
    assert nx.is_isomorphic(g1, g1r)
    sep_iso = np.mean([separation(g1, g1r, 16, 32, 4000, s) for s in (42, 7, 13)])
    sep_wit = np.mean([separation(g1, g2, 16, 32, 4000, s) for s in (42, 7, 13)])
    assert sep_iso < 1e-3, f"iso-control should be ~0 (perm-invariant), got {sep_iso:.2e}"
    assert sep_wit > 10 * max(sep_iso, 1e-9), (
        f"witness sep ({sep_wit:.2e}) should dominate iso-control ({sep_iso:.2e})")
    print(f"SELFTEST PASS: {len(pairs)} witness pair(s), all non-iso & d_1WL=0; "
          f"effres separates canonical pair (d_eff={_d_eff(g1, g2):.3f}); "
          f"descriptor sep witness={sep_wit:.2e} >> iso-control={sep_iso:.2e}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None, help="e.g. 42,7,13")
    ap.add_argument("--outdir", type=str, default="witness_collapse_out")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    print(f"[device] {ipc.DEVICE}")
    if a.smoke:
        run(seeds=(42, 7, 13), L=8, d=16, S=2000, max_pairs=3, outdir=a.outdir)
    else:
        seeds = tuple(int(s) for s in a.seeds.split(",")) if a.seeds else SEEDS_FULL
        run(seeds=seeds, L=ipc.DEFAULTS["L"], d=ipc.DEFAULTS["d"],
            S=8000, max_pairs=8, outdir=a.outdir)


if __name__ == "__main__":
    main()
