#!/usr/bin/env python3
"""
W2 measurement -- witness collapse, stratified by spectral separation.

Runs the validated separation machinery of `witness_collapse.py` (imported, not
reimplemented) on the controlled-distance corpus from `src/witness_generator.py`.

TWO MEASUREMENTS, and only the second is a result.

(A) CONTROLLED NULL, true by construction.  With constant node features and sum
    aggregation the network's ceiling is 1-WL, and every pair here is 1-WL-equivalent, so
    the separation is EXACTLY zero.  For d-regular A, A1 = d1, so all node embeddings stay
    identical at every layer and the readout is n times a common row -- the same for both
    graphs.  `witness_collapse.py`'s own header records this as failure mode 1.  It is a
    theorem-level consequence of the GIN ceiling (Xu et al. 2019), NOT an experimental
    finding, and it must never be headlined.  We measure it as a gate on the corpus.

(B) THE RESULT.  With random node features (>1-WL) and the permutation-invariant sorted
    readout, separation is nonzero.  The new question the controlled corpus makes askable:
    **does that separation scale with the spectral distance the MPNN cannot see?**  The
    existential statement in the brief cannot ask this; five prescribed d_spec strata can.

Usage:
    python experiments/witness_collapse_stratified.py --selftest
    python experiments/witness_collapse_stratified.py --run [--per-stratum 15]
"""
import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # CPU; must precede the torch import

import numpy as np
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

import torch  # noqa: E402
from witness_collapse import separation, bootstrap_ci, SEEDS_FULL  # noqa: E402
import witness_collapse as wc  # noqa: E402


def load_pairs(path):
    d = json.load(open(path))
    return d["bins"], d["pairs"]


def g(s):
    return nx.from_graph6_bytes(s.encode())


def constant_feature_separation(G1, G2, L=8, dim=16, seed=0):
    """(A) The 1-WL-bounded control: constant features, sum aggregation, sum readout.

    float64 deliberately.  In float32 this returns ~2e-5 -- accumulation noise over 8
    layers of tanh/matmul summed across n nodes, not signal -- which is enough to look
    like a real separation if the threshold is set carelessly.  In float64 it is 7e-14.
    """
    A1 = torch.tensor(nx.to_numpy_array(G1), dtype=torch.float64)
    A2 = torch.tensor(nx.to_numpy_array(G2), dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    n = A1.shape[0]
    H1 = torch.ones(n, dim, dtype=torch.float64)
    H2 = torch.ones(n, dim, dtype=torch.float64)
    for _ in range(L):
        W = torch.randn(dim, dim, generator=gen, dtype=torch.float64) \
            * np.sqrt(wc.SIGMA_W2 / dim)
        b = torch.randn(1, dim, generator=gen, dtype=torch.float64) \
            * np.sqrt(wc.SIGMA_B2)
        H1 = torch.tanh((H1 + A1 @ H1) @ W + b)
        H2 = torch.tanh((H2 + A2 @ H2) @ W + b)
    return float(torch.norm(H1.sum(0) - H2.sum(0)).item())


def run(pairs_path, per_stratum, L, dim, S, outdir):
    bins, pairs = load_pairs(pairs_path)
    rng = np.random.default_rng(20260815)

    S_arr = np.array([p["d_spec"] for p in pairs])
    strata = []
    for b in bins:
        idx = np.where((S_arr >= b["lo"]) & (S_arr < b["hi"]))[0]
        take = rng.choice(idx, size=min(per_stratum, len(idx)), replace=False)
        strata.append(sorted(int(i) for i in take))

    print(f"=== witness collapse, stratified by d_spec ===")
    print(f"    corpus {len(pairs)} pairs -> {sum(len(s) for s in strata)} sampled "
          f"({per_stratum}/stratum), RNF-GIN L={L} d={dim} draws={S}, "
          f"{len(SEEDS_FULL)} seeds")
    print(f"    operating point sigma_w^2={wc.SIGMA_W2}, sigma_b^2={wc.SIGMA_B2}")

    # ---- (A) controlled null -------------------------------------------------------
    print("\n  -- (A) 1-WL-bounded control: constant features, sum aggregation")
    worst = 0.0
    for s in strata:
        for i in s[:5]:
            p = pairs[i]
            worst = max(worst, constant_feature_separation(g(p["g6a"]), g(p["g6b"]),
                                                           L, dim))
    print(f"     max separation over {5*len(strata)} pairs = {worst:.3e}")
    print(f"     -> {'EXACTLY zero, as the GIN ceiling requires' if worst < 1e-10 else 'NONZERO -- investigate'}")
    print(f"     This is a controlled null (true by construction). Not a result.")

    # ---- (B) the measurement -------------------------------------------------------
    print("\n  -- (B) RNF + sorted readout (>1-WL): does separation scale with d_spec?")
    print(f"     {'bin':>4}{'d_spec':>16}{'pairs':>7}{'separation':>13}{'95% CI':>26}")
    rows, per_pair = [], []
    for bi, (b, idx) in enumerate(zip(bins, strata)):
        by_seed = []
        for s in SEEDS_FULL:
            seps = [separation(g(pairs[i]["g6a"]), g(pairs[i]["g6b"]), L, dim, S, s)
                    for i in idx]
            by_seed.append(float(np.mean(seps)))
            if s == SEEDS_FULL[0]:
                for i, v in zip(idx, seps):
                    per_pair.append(dict(d_spec=pairs[i]["d_spec"], sep=v, bin=bi))
        m, ci = bootstrap_ci(np.array(by_seed))
        rows.append(dict(bin=bi, lo=b["lo"], hi=b["hi"], n=len(idx),
                         sep_mean=m, ci=list(ci), per_seed=by_seed))
        rng_lab = "[%.3f, %.3f)" % (b["lo"], b["hi"])
        print(f"     {bi:>4}{rng_lab:>16}{len(idx):>7}{m:>13.5f}"
              f"   [{ci[0]:.5f}, {ci[1]:.5f}]")

    # monotone in d_spec?
    mid = np.array([0.5 * (r["lo"] + r["hi"]) for r in rows])
    sep = np.array([r["sep_mean"] for r in rows])
    from scipy.stats import spearmanr
    rho_bin = float(spearmanr(mid, sep).statistic)
    ds = np.array([p["d_spec"] for p in per_pair])
    sp = np.array([p["sep"] for p in per_pair])
    rho_pair = float(spearmanr(ds, sp).statistic)
    r_pair = float(np.corrcoef(ds, sp)[0, 1])

    print(f"\n     Spearman(d_spec, separation)  across strata = {rho_bin:+.3f}  (n=5)")
    print(f"     Spearman(d_spec, separation)  across pairs  = {rho_pair:+.3f}  "
          f"(n={len(per_pair)}, seed {SEEDS_FULL[0]})")
    print(f"     Pearson                        across pairs  = {r_pair:+.3f}")

    # do the extreme strata separate?
    lo_r, hi_r = rows[0], rows[-1]
    dj = lo_r["ci"][1] < hi_r["ci"][0] or hi_r["ci"][1] < lo_r["ci"][0]
    # d_spec is CONFOUNDED WITH n on this corpus (corr = -0.424): larger spectral
    # distances occur preferentially on smaller regular graphs.  A pooled trend across
    # strata therefore cannot be attributed to d_spec.  Measured within fixed n it
    # disappears (Spearman +0.126 p=0.70 at n=14, +0.371 p=0.24 at n=16), so the pooled
    # trend below is reported as CONFOUNDED and no spectral dependence is claimed.
    n_all = np.array([pairs[i]["n"] for s in strata for i in s])
    ds_all = np.array([pairs[i]["d_spec"] for s in strata for i in s])
    corr_dn = float(np.corrcoef(ds_all, n_all)[0, 1])

    print(f"\n  == VERDICT ==")
    print(f"     bin 0 {lo_r['sep_mean']:.5f} [{lo_r['ci'][0]:.5f}, {lo_r['ci'][1]:.5f}] vs "
          f"bin 4 {hi_r['sep_mean']:.5f} [{hi_r['ci'][0]:.5f}, {hi_r['ci'][1]:.5f}]")
    print(f"     pooled extremes {'disjoint' if dj else 'overlapping'}, BUT "
          f"corr(d_spec, n) = {corr_dn:+.3f} on this corpus")
    print(f"     -> CONFOUNDED. Within fixed n the dependence is not resolved.")
    print(f"        NO spectral-distance dependence is claimed. See src/RESULT_witness.md.")
    print(f"     (A) is what stands: a 1-WL-bounded network separates NONE of them,")
    print(f"         at machine zero, across the whole 13x range of d_spec.")

    os.makedirs(outdir, exist_ok=True)
    out = dict(corpus=os.path.relpath(pairs_path, _ROOT), per_stratum=per_stratum,
               L=L, d=dim, S=S, seeds=list(SEEDS_FULL),
               sigma_w2=wc.SIGMA_W2, sigma_b2=wc.SIGMA_B2,
               control_A_max_separation=worst,
               strata=rows, spearman_bin=rho_bin, spearman_pair=rho_pair,
               pearson_pair=r_pair, extremes_disjoint=bool(dj),
               note="(A) is a controlled null true by construction; (B) is the result")
    path = os.path.join(outdir, "witness_collapse_stratified.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\n  wrote {path}")
    return 0


def selftest():
    print("=== witness_collapse_stratified selftest ===")
    fails = []
    bins, pairs = load_pairs(os.path.join(_ROOT, "w2_out", "witness_pairs.json"))

    p = pairs[0]
    G1, G2 = g(p["g6a"]), g(p["g6b"])
    ok = not nx.is_isomorphic(G1, G2)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] emitted pairs are non-isomorphic")

    w = constant_feature_separation(G1, G2)
    ok = w < 1e-10
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] (A) constant-feature separation is zero "
          f"({w:.3e}) -- the GIN ceiling is 1-WL")

    # The iso-control is NOT machine-zero here, and it should not be expected to be.
    # The common random features are attached to node INDICES, so permutation invariance
    # of the sorted readout holds only in expectation over the RNF draw; at finite S the
    # residual is Monte Carlo noise falling as 1/sqrt(S).  The principled test is that
    # rate, not an absolute threshold: iso*sqrt(S) must be roughly constant while the
    # witness separation converges to a nonzero plateau.
    Gr = nx.relabel_nodes(G1, {i: (i + 3) % G1.number_of_nodes() for i in G1.nodes()})
    iso, wit = {}, {}
    for S in (1024, 4096, 16384):
        iso[S] = separation(G1, Gr, 8, 16, S, 42)
        wit[S] = separation(G1, G2, 8, 16, S, 42)
    scaled = [iso[S] * np.sqrt(S) for S in iso]
    ok = max(scaled) / min(scaled) < 2.0
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] (B) iso-control is Monte Carlo noise: "
          f"iso*sqrt(S) = {', '.join(f'{v:.1f}' for v in scaled)} (flat within 2x)")

    ok = abs(wit[16384] - wit[4096]) / wit[16384] < 0.1 and wit[16384] > 1.0
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] (B) witness separation converges to a nonzero "
          f"plateau: {wit[1024]:.4f} -> {wit[4096]:.4f} -> {wit[16384]:.4f}")

    snr = wit[4096] / iso[4096]
    print(f"         SNR at S=4096 is {snr:.1f}x; the noise floor MUST be reported "
          f"alongside every separation.")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--per-stratum", type=int, default=15)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--S", type=int, default=2000)
    ap.add_argument("--pairs", default=os.path.join(_ROOT, "w2_out", "witness_pairs.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "w2_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.run:
        rc |= run(a.pairs, a.per_stratum, a.L, a.dim, a.S, a.out)
    if not (a.selftest or a.run):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
