#!/usr/bin/env python3
"""
W1 -- locating the obstruction to the quenched bound exactly.

TARGET (reframed 2026-08-15; see paper/theory/quenched_cv_bound.tex):

    chi*_phi  <=  chi*_lin  +  (1/2) log E[phi'(Z)^2]

Remark 3 blames COORDINATE HETEROGENEITY of phi'. That is not the obstruction. The
structural fact is this:

    Conditional on the state H^l and the tangent v^l, the pair (Z^l, u^l) is JOINTLY
    GAUSSIAN, because both are linear in the same Gaussian weight draw:

        Z^l = sigma_s H^l W_s + sigma_n (A H^l) W_n        (pre-activation)
        u^l = sigma_s v^l W_s + sigma_n (A v^l) W_n        (linear tangent increment)

    and per node i, channel a, with W entries iid N(0, 1/F),

        Cov(Z_ia, u_ia) = (1/F) [ sigma_s^2 <H_i, v_i> + sigma_n^2 <(AH)_i, (Av)_i> ].

So the per-step annealed identity

        E[ phi'(Z_i)^2 u_i^2 ]  =  E[ phi'(Z_i)^2 ] E[ u_i^2 ]

holds EXACTLY when that covariance vanishes -- i.e. when the tangent is orthogonal to the
state in the relevant inner product -- and the correction is governed entirely by the
STATE-TANGENT ALIGNMENT, not by the spread of phi'.

That is a sharper and more useful statement than Remark 3's: it is a single scalar per
layer, it is directly measurable along the trajectory, and it explains why Proposition 3
goes through (there D_l is a scalar, so the alignment cannot couple to it at all).

This script establishes the three claims numerically before any of it is written down:
  A1  (Z, u) is jointly Gaussian conditional on (H, v), with the stated covariance
  A2  the factorization is EXACT when the covariance is zero
  A3  the measured alignment along a real trajectory at the operating point

Usage:
    python theory/state_tangent_alignment.py --selftest
    python theory/state_tangent_alignment.py --measure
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
sys.path.insert(0, _HERE)

from kronecker_spread import graph_zoo  # noqa: E402

SIGMA_S = 1.5
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]


def cov_predicted(H, v, A, ss, sn, F):
    """(1/F)[ss^2 <H_i,v_i> + sn^2 <(AH)_i,(Av)_i>], per node i."""
    AH, Av = A @ H, A @ v
    return (ss ** 2 * (H * v).sum(1) + sn ** 2 * (AH * Av).sum(1)) / F


def draw_Z_u(H, v, A, ss, sn, F, rng, draws):
    """Sample (Z, u) for `draws` independent weight draws, at fixed (H, v)."""
    AH, Av = A @ H, A @ v
    Z = np.empty((draws,) + H.shape)
    u = np.empty((draws,) + v.shape)
    for k in range(draws):
        Ws = rng.standard_normal((F, F)) / np.sqrt(F)
        Wn = rng.standard_normal((F, F)) / np.sqrt(F)
        Z[k] = ss * (H @ Ws) + sn * (AH @ Wn)
        u[k] = ss * (v @ Ws) + sn * (Av @ Wn)
    return Z, u


def trajectory(A, ss, sn, F, L, seed, collect_from=None):
    """Run the coupled forward+tangent recursion, recording the alignment each layer."""
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    H = np.ones((n, F))
    v = rng.standard_normal((n, F))
    v /= np.linalg.norm(v)
    collect_from = L // 2 if collect_from is None else collect_from
    out = []
    for ell in range(L):
        Ws = rng.standard_normal((F, F)) / np.sqrt(F)
        Wn = rng.standard_normal((F, F)) / np.sqrt(F)
        AH, Av = A @ H, A @ v
        Z = ss * (H @ Ws) + sn * (AH @ Wn)
        u = ss * (v @ Ws) + sn * (Av @ Wn)
        if ell >= collect_from:
            # dimensionless alignment: Cov(Z,u) normalised by sqrt(Var Z * Var u)
            vz = (ss ** 2 * (H * H).sum(1) + sn ** 2 * (AH * AH).sum(1)) / F
            vu = (ss ** 2 * (v * v).sum(1) + sn ** 2 * (Av * Av).sum(1)) / F
            cv = cov_predicted(H, v, A, ss, sn, F)
            den = np.sqrt(np.maximum(vz * vu, 1e-300))
            out.append(float(np.mean(np.abs(cv) / den)))
        Tp = 1.0 - np.tanh(Z) ** 2
        H = np.tanh(Z)
        v = Tp * u
        nv = np.linalg.norm(v)
        v = v / (nv + 1e-300)
    return np.array(out)


def selftest():
    print("=== state_tangent_alignment selftest ===")
    fails = []
    rng = np.random.default_rng(0)
    zoo = dict(graph_zoo())
    A = zoo["repo-close"]
    n, F = A.shape[0], 6
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss, sn = SIGMA_S, 1.0 / (2.0 * mu)

    # ---- A1: the covariance formula -------------------------------------------------
    H = rng.standard_normal((n, F))
    v = rng.standard_normal((n, F))
    Z, u = draw_Z_u(H, v, A, ss, sn, F, rng, 200000)
    emp = (Z * u).mean(axis=0).mean(axis=1)          # average over channels per node
    pred = cov_predicted(H, v, A, ss, sn, F)
    rel = float(np.abs(emp - pred).max() / max(np.abs(pred).max(), 1e-12))
    ok = rel < 0.05
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A1 Cov(Z,u) matches the closed form "
          f"(max rel dev {rel:.3f}, 200k draws)")

    # ---- A2: exact factorization when the covariance vanishes -----------------------
    # Build v orthogonal to H in BOTH inner products by projecting out the two directions.
    v2 = rng.standard_normal((n, F))
    for _ in range(50):
        AH = A @ H
        for basis in (H, AH):
            Ab = A @ v2
            num = ss ** 2 * (H * v2).sum(1) + sn ** 2 * (AH * (A @ v2)).sum(1)
            den = ss ** 2 * (H * basis).sum(1) + sn ** 2 * (AH * (A @ basis)).sum(1)
            v2 = v2 - (num / np.where(np.abs(den) < 1e-12, 1e-12, den))[:, None] * basis
    resid = float(np.abs(cov_predicted(H, v2, A, ss, sn, F)).max())
    Z2, u2 = draw_Z_u(H, v2, A, ss, sn, F, rng, 200000)
    Tp2 = (1.0 - np.tanh(Z2) ** 2) ** 2
    # PER-COORDINATE. The factorization is a statement about each (node, channel)
    # separately: E[p(Z_ia)^2 u_ia^2] = E[p(Z_ia)^2] E[u_ia^2]. Comparing GLOBAL means
    # instead conflates it with the across-node covariance of E[p^2] and E[u^2], which
    # is a different quantity and does not vanish. An earlier version of this check did
    # exactly that and reported a spurious 7.8% failure.
    lhs_c = (Tp2 * u2 ** 2).mean(axis=0)
    rhs_c = Tp2.mean(axis=0) * (u2 ** 2).mean(axis=0)
    rel = float(np.abs(lhs_c - rhs_c).max() / np.abs(rhs_c).max())
    ok = resid < 1e-8 and rel < 0.02
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A2 factorization is exact at zero covariance "
          f"(resid {resid:.2e}, E[p^2 u^2] vs E[p^2]E[u^2] rel dev {rel:.4f})")

    # and it FAILS when the tangent is aligned with the state -- the obstruction, shown
    Z3, u3 = draw_Z_u(H, H.copy(), A, ss, sn, F, rng, 200000)
    Tp3 = (1.0 - np.tanh(Z3) ** 2) ** 2
    rel_al = abs(float((Tp3 * u3 ** 2).mean()) - float(Tp3.mean() * (u3 ** 2).mean())) \
        / float(Tp3.mean() * (u3 ** 2).mean())
    ok = rel_al > 5 * rel
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A2b factorization BREAKS when v is aligned "
          f"with H (rel dev {rel_al:.4f} vs {rel:.4f} orthogonal)")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def load_corpus(path):
    """(label, A) pairs from an e8-style corpus JSON of graph6 strings.

    Needed because the alignment was measured on graph_zoo()'s 17 graphs while the
    quenched certificate was measured on the first 40 of e8_corpus.json, and the
    two naming conventions share not one label -- so the obvious join between
    alignment and certificate slack is empty. Measuring alignment on the
    certificate's own corpus is what makes the join possible."""
    import networkx as nx
    obj = json.load(open(path))
    graphs = obj["graphs"] if isinstance(obj, dict) else obj
    return [(g["graph"], nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode())))
            for g in graphs]


def measure(outdir, corpus=None, tag=""):
    print("=== A3: state-tangent alignment along real trajectories ===")
    print("    operating point sigma_s = 1.5, graph-active ray, F = 6, L = 160")
    print("    reported as |Cov(Z,u)| / sqrt(Var Z * Var u): 0 = the factorization is")
    print("    exact, 1 = fully aligned.\n")
    zoo = graph_zoo() if corpus is None else load_corpus(corpus)
    rows = []
    print(f"    {'graph':<16}{'mean align':>12}{'sd':>9}{'max':>9}")
    for lab, A in zoo:
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        vals = np.concatenate([trajectory(A, SIGMA_S, 1.0 / (2 * mu), 6, 160, s)
                               for s in SEEDS])
        rows.append(dict(graph=lab, mu_max=mu, mean=float(vals.mean()),
                         sd=float(vals.std(ddof=1)), max=float(vals.max())))
        print(f"    {lab:<16}{vals.mean():>12.4f}{vals.std(ddof=1):>9.4f}"
              f"{vals.max():>9.4f}")
    m = float(np.mean([r["mean"] for r in rows]))
    mx = float(np.max([r["max"] for r in rows]))
    print(f"\n    corpus mean alignment {m:.4f}, worst-case {mx:.4f}")
    if m < 0.05:
        print("    -> NEGLIGIBLE. The per-step factorization holds to O(alignment), so")
        print("       the annealed form of the target is essentially exact and the")
        print("       remaining gap to the quenched exponent is the Jensen gap alone.")
    elif m < 0.25:
        print("    -> SMALL but not negligible. The correction is first order in this")
        print("       quantity; the bound needs it carried explicitly.")
    else:
        print("    -> LARGE. The factorization is not a good starting point; the")
        print("       state-tangent coupling must be handled head-on.")
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"state_tangent_alignment{tag}.json")
    json.dump(dict(sigma_s=SIGMA_S, F=6, L=160, seeds=SEEDS,
                   corpus_mean=m, corpus_max=mx, rows=rows), open(p, "w"), indent=1)
    print(f"\n  wrote {p}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--corpus", default=None,
                    help="e8-style corpus JSON; omit for the built-in 17-graph zoo. "
                         "Use the certificate's own corpus to make alignment and "
                         "slack joinable on `graph`.")
    ap.add_argument("--tag", default="", help="suffix for the output filename")
    ap.add_argument("--out", default=os.path.join(_ROOT, "theory_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.measure:
        rc |= measure(a.out, corpus=a.corpus, tag=a.tag)
    if not (a.selftest or a.measure):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
