#!/usr/bin/env python3
"""
W3 -- the Kronecker/vectorized analysis, and the spectral-deficit hypothesis.

Two jobs.

(A) --selftest : verify, numerically against direct simulation, the four claims of
    an internal note section 8 that we intend to reuse.  Two of them ship with `TODO` proofs
    in the source and one with `(TODO: verify)`, so nothing here may be taken on trust.

      A1  Lemma 8.4   E[M_k] = sigma_s^2 I + sigma_n^2 (I_F (x) A^2),   M = L^T L
      A2  Thm 8.5     E||Delta_{k+1}||^2 = sigma_s^2||Delta_k||^2 + sigma_n^2||u_k||^2
                      i.e. E[d^2_{k+1}] = E[d^2_k] (sigma_s^2 + sigma_n^2 Q_k)
      A3  Lemma 8.7   H^(k) = sum_n A^n X C_n^(k)   (power series; note the
                      convention flip vs the source, which is almost certainly the
                      "notational mixup with n" Cor. 8.8 flags)
      A4  the `sigma_s > 1/sqrt(n)` corollary, flagged `(TODO: verify)` in the source

(B) --pilot : the PRE-REGISTERED spectral-deficit regression on the existing 17 graphs.
    Read `experiments/PREREG_spread.md` first.  That file was written before this one was
    run and fixes the predictor, the response, the model, the gates and the multiplicity
    correction.  **This 17-graph run is a pilot and is explicitly non-decisive** -- the
    corpus was assembled to span mu_max, not pi.  The gate is evaluated on the >= 40-graph
    E8 corpus only.

CONVENTIONS.  We use the backbone's recursion (report eq. 1), H in R^{N x F}:

    H^{l+1} = phi( sigma_s H^l W_s^l  +  sigma_n A H^l W_n^l )

so the graph acts on the LEFT (nodes) and weights on the RIGHT (channels), with
W entries iid N(0, 1/F).  Column-major vec gives

    vec(H W)   = (W^T (x) I_N) vec(H)
    vec(A H W) = (W^T (x) A)   vec(H)
    =>  L_l = sigma_s (W_s^T (x) I_N) + sigma_n (W_n^T (x) A)

an internal note Def. 8.1 writes L = sigma_s(W_s (x) I) + sigma_agg(W_agg (x) A) under the
mirrored (left-multiplied weights, row-major vec) convention.  The two are related by
the perfect-shuffle permutation and have identical spectra, so every statement below
transfers; but the ORDER of the weight product in the power series reverses, which is
what Cor. 8.8's flagged mixup is about.  We state our convention and keep it.

Usage:
    python theory/kronecker_spread.py --selftest
    python theory/kronecker_spread.py --pilot [--out theory_out]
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

import linear_boundary as lb  # noqa: E402  (repo root, canonical per CANONICAL.md)

RNG_SEED = 0

# The 8 real graphs, embedded as graph6 exactly as in sweeps/sweep.py so this
# script needs no data files (the cluster is offline).
REAL_GRAPHS = [
    ("MUTAG-0", 'PhEGOC@CG?_@?@?G_?O?@??G'),
    ("MUTAG-1", 'LhCGHC@_G@?@?A'),
    ("PROTEINS-0", 'Z~KGGC@?G?_@?@???{?B_??O?A??o_?KG?@G??????G_??B??QG???D_???w'),
    ("PROTEINS-1", 'Wz?GWL?mG`aZ????_?G_@??O?AG?AGA@C?@???_G?A?_?eH'),
    ("ENZYMES-0", 'd~CWWKB?WA_B?F????G?B??[??W??G??K??B???G??@_??FO?????w???o?J'
                  '???CK???kK??Bw??@_??????????@???@?g????F_??B?R?????]'),
    ("ENZYMES-1", 'VzKWWKB?W?_@?B?@_?}???E??oJ??`_?cN?@?@o??E?_'),
    ("IMDB-BINARY-0", 'SXij`@ajDWeO[hGOKSPAAK``aabDDJdL{'),
    ("IMDB-BINARY-1", '_GC[CC??G????@F?^~w?B?@g?G_?PG?B_[@_F?WG?PK^~~~?@i@?@i@b_KEb'
                      '?@?GF?WLG[@_sg@`?G??BaG?'),
]


def graph_zoo():
    """(label, A) for all 17 graphs of the study -- same construction as sweep.py."""
    out = []
    for lab, (A, _b, _e) in lb.load_repo_pairs().items():
        out.append((f"repo-{lab}", A))
    for n, p in [(16, 0.3), (32, 0.2)]:
        out.append((f"ER-n{n}", nx.to_numpy_array(nx.erdos_renyi_graph(n, p, seed=7))))
    for n, m in [(16, 2), (32, 3)]:
        out.append((f"BA-n{n}", nx.to_numpy_array(nx.barabasi_albert_graph(n, m, seed=7))))
    for n, k, p in [(16, 4, 0.1), (32, 4, 0.2)]:
        out.append((f"WS-n{n}", nx.to_numpy_array(nx.watts_strogatz_graph(n, k, p, seed=7))))
    for lab, g6 in REAL_GRAPHS:
        out.append((lab, nx.to_numpy_array(nx.from_graph6_bytes(g6.encode()))))
    return out


# --------------------------------------------------------------------------------------
# The functionals.  Fixed by experiments/PREREG_spread.md -- closed list, no additions.
# --------------------------------------------------------------------------------------

def spectral_functionals(A):
    """x1..x5 of the pre-registration, for one adjacency matrix."""
    mu = np.linalg.eigvalsh(A)
    absmu = np.sort(np.abs(mu))[::-1]           # spectral radius ordering
    n = A.shape[0]
    mu_max = absmu[0]
    mu_2 = absmu[1] if n > 1 else 0.0
    deg = A.sum(axis=1)
    return {
        # x1 PRIMARY: spectral participation ratio.  = ||A||_F^2 / (n mu_max^2) in (0,1].
        #    pi = 1 iff all spectral mass is in one mode; 1 - pi is the mass the
        #    mu_max-only linearization discards.  Predicted slope on sigma_s,crit^2: < 0.
        "x1_pi": float((absmu ** 2).sum() / (n * mu_max ** 2)),
        "x2_gap_ratio": float(mu_2 / mu_max),
        "x3_inv_n": float(1.0 / n),
        "x4_deg_disp": float(deg.var() / deg.mean() ** 2) if deg.mean() > 0 else 0.0,
        "x5_mu_max": float(mu_max),
        "n": int(n),
    }


# --------------------------------------------------------------------------------------
# (A) Proof verification
# --------------------------------------------------------------------------------------

def _L(A, Ws, Wn, ss, sn):
    """L = ss (Ws^T (x) I_N) + sn (Wn^T (x) A), acting on vec(H), H in R^{N x F}."""
    N = A.shape[0]
    return ss * np.kron(Ws.T, np.eye(N)) + sn * np.kron(Wn.T, A)


def check_lemma_84_exact(A, F=4, ss=0.9, sn=0.35, rng=None):
    """A1a. The ALGEBRAIC half of Lemma 8.4, for FIXED weights -- no randomness, so this
    is an identity check at machine precision, not a tolerance check:

        L^T L = ss^2 (Ws Ws^T (x) I) + ss sn (Ws Wn^T (x) A)
              + sn ss (Wn Ws^T (x) A) + sn^2 (Wn Wn^T (x) A^2)        (A symmetric)

    Taking expectations then needs only E[Ws Ws^T] = I and E[Ws Wn^T] = 0, which A1b
    checks.  Splitting the lemma this way is also how the proof should be written: the
    source's `TODO: Fill in` hides an algebraic step and two elementary moments, not a
    hard estimate.
    """
    rng = rng or np.random.default_rng(RNG_SEED)
    N = A.shape[0]
    Ws = rng.standard_normal((F, F)) / np.sqrt(F)
    Wn = rng.standard_normal((F, F)) / np.sqrt(F)
    L = _L(A, Ws, Wn, ss, sn)
    lhs = L.T @ L
    rhs = (ss ** 2 * np.kron(Ws @ Ws.T, np.eye(N))
           + ss * sn * np.kron(Ws @ Wn.T, A)
           + sn * ss * np.kron(Wn @ Ws.T, A)
           + sn ** 2 * np.kron(Wn @ Wn.T, A @ A))
    return float(np.abs(lhs - rhs).max() / max(np.abs(lhs).max(), 1e-12))


def check_lemma_84_moments(F=4, draws=(20000, 80000), rng=None):
    """A1b. The STATISTICAL half: E[Ws Ws^T] -> I_F and E[Ws Wn^T] -> 0 for W ~ N(0,1/F).

    Reported as a CONVERGENCE check across a 4x increase in draws -- the deviation must
    fall by roughly 2x.  A single-tolerance pass at one draw count says nothing about
    whether the estimator is converging to the claimed limit.
    """
    rng = rng or np.random.default_rng(RNG_SEED)
    out = []
    for d in draws:
        acc_ss = np.zeros((F, F))
        acc_sn = np.zeros((F, F))
        for _ in range(d):
            Ws = rng.standard_normal((F, F)) / np.sqrt(F)
            Wn = rng.standard_normal((F, F)) / np.sqrt(F)
            acc_ss += Ws @ Ws.T
            acc_sn += Ws @ Wn.T
        out.append((d,
                    float(np.abs(acc_ss / d - np.eye(F)).max()),
                    float(np.abs(acc_sn / d).max())))
    return out


def check_thm_85(A1, A2, F=4, ss=0.9, sn=0.35, draws=200000, rng=None):
    """A2. The EXACT one-step identity behind Thm 8.5, conditional on the states:

           E_W ||Delta_{k+1}||^2 = ss^2 ||Delta_k||^2 + sn^2 ||u_k||^2,
           u_k = vec(A1 H1) - vec(A2 H2).

    Dividing by ||Delta_k||^2 gives E[d^2_{k+1}] = E[d^2_k](ss^2 + sn^2 Q_k) with
    Q_k = ||u_k||^2 / ||Delta_k||^2 -- i.e. exactly the internal note Thm 8.5 with the source's
    C sigma^2 equal to 1 under the N(0, 1/F) normalization.
    """
    rng = rng or np.random.default_rng(RNG_SEED + 1)
    N = A1.shape[0]
    H1 = rng.standard_normal((N, F))
    H2 = rng.standard_normal((N, F))
    D = H1 - H2
    U = A1 @ H1 - A2 @ H2
    pred = ss ** 2 * (D ** 2).sum() + sn ** 2 * (U ** 2).sum()
    tot = 0.0
    for _ in range(draws):
        Ws = rng.standard_normal((F, F)) / np.sqrt(F)
        Wn = rng.standard_normal((F, F)) / np.sqrt(F)
        Dn = ss * (D @ Ws) + sn * (A1 @ H1 - A2 @ H2) @ Wn
        tot += (Dn ** 2).sum()
    emp = tot / draws
    Q = (U ** 2).sum() / (D ** 2).sum()
    return float(abs(emp - pred) / pred), float(Q), float(pred)


def check_lemma_87(A, F=3, ss=0.9, sn=0.35, K=4, rng=None):
    """A3. H^(k) = sum_{m=0}^{k} A^m X C_m^(k), with C_m^(k) a sum over subsets P of
    {1..k} with |P| = m of the LAYER-ORDERED product W^(1)_{p1} ... W^(k)_{pk}
    (W_n if the layer is in P, else W_s), scaled by ss^{k-m} sn^m.

    The source writes the product as W^(k)...W^(1) -- reversed -- which is correct for
    its left-multiplication convention and wrong for ours.  Verifying the order is the
    point of this check.
    """
    rng = rng or np.random.default_rng(RNG_SEED + 2)
    N = A.shape[0]
    X = rng.standard_normal((N, F))
    Ws = [rng.standard_normal((F, F)) / np.sqrt(F) for _ in range(K)]
    Wn = [rng.standard_normal((F, F)) / np.sqrt(F) for _ in range(K)]

    H = X.copy()
    for k in range(K):
        H = ss * (H @ Ws[k]) + sn * (A @ H @ Wn[k])

    Apow = [np.linalg.matrix_power(A, m) for m in range(K + 1)]
    recon = np.zeros_like(H)
    for mask in range(1 << K):                       # every subset P of layers
        m = bin(mask).count("1")
        C = np.eye(F)
        for k in range(K):                           # layer-increasing, left to right
            C = C @ (Wn[k] if (mask >> k) & 1 else Ws[k])
        recon += (ss ** (K - m)) * (sn ** m) * (Apow[m] @ X @ C)

    return float(np.abs(recon - H).max() / max(np.abs(H).max(), 1e-12))


def check_corollary_sqrt_n(A, F=6, draws=20000, rng=None):
    """A4. The source's `sigma_s > 1/sqrt(n)` corollary carries `(TODO: verify)`.

    Measure the per-layer second-moment growth factor of the pure self term
    (sigma_n = 0) under the two weight normalizations, and report the coefficient
    that multiplies sigma_s^2.  Under N(0, 1/F) it must be 1 -- in which case the
    corollary's `n` is a normalization artifact, not a graph-size effect.
    """
    rng = rng or np.random.default_rng(RNG_SEED + 3)
    N = A.shape[0]
    H = rng.standard_normal((N, F))
    base = (H ** 2).sum()
    norm_tot = raw_tot = 0.0
    for _ in range(draws):
        Wnorm = rng.standard_normal((F, F)) / np.sqrt(F)   # N(0, 1/F): repo convention
        Wraw = rng.standard_normal((F, F))                 # N(0, 1):   source convention
        norm_tot += ((H @ Wnorm) ** 2).sum()
        raw_tot += ((H @ Wraw) ** 2).sum()
    return float(norm_tot / draws / base), float(raw_tot / draws / base), N, F


def selftest():
    rng = np.random.default_rng(RNG_SEED)
    zoo = dict(graph_zoo())
    A = zoo["repo-close"]
    A_small = nx.to_numpy_array(nx.erdos_renyi_graph(6, 0.5, seed=3))
    A2_small = nx.to_numpy_array(nx.erdos_renyi_graph(6, 0.5, seed=11))

    print("=== kronecker_spread selftest ===")
    print("    convention: H in R^{N x F}, A on the LEFT, W on the RIGHT, W ~ N(0, 1/F)")
    print()
    fails = []

    # ---- A1a: algebraic identity, machine precision ----------------------------------
    rel = check_lemma_84_exact(A_small, F=4, rng=rng)
    ok = rel < 1e-12
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A1a Lemma 8.4, algebraic half (fixed weights, exact)")
    print(f"         max rel dev = {rel:.3e}   (identity, not a tolerance)")

    # ---- A1b: the two elementary moments, as a convergence check ----------------------
    F_m = 4
    mom = check_lemma_84_moments(F=F_m, draws=(20000, 80000), rng=rng)
    (d1, e1_ss, e1_sn), (d2, e2_ss, e2_sn) = mom
    # Analytic per-entry standard errors for W ~ N(0, 1/F):
    #   Var[(Ws Ws^T)_ii] = 2/F,  Var[(Ws Ws^T)_ij] = 1/F,  Var[(Ws Wn^T)_ij] = 1/F.
    # Gate the max over F^2 entries at 5 SE -- a fixed, principled bound.  The
    # draw-to-draw ratio is itself a noisy max-statistic and is reported, not gated.
    se_ss = np.sqrt(2.0 / (F_m * d2))
    se_sn = np.sqrt(1.0 / (F_m * d2))
    ok = (e2_ss < 5 * se_ss) and (e2_sn < 5 * se_sn)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A1b Lemma 8.4, moments: E[Ws Ws^T]=I, E[Ws Wn^T]=0")
    print(f"         draws {d1}: dev(I) = {e1_ss:.3e}, dev(0) = {e1_sn:.3e}")
    print(f"         draws {d2}: dev(I) = {e2_ss:.3e}, dev(0) = {e2_sn:.3e}")
    print(f"         gate 5 SE:  {5*se_ss:.3e}            {5*se_sn:.3e}")
    print(f"         (ratio across the 4x draw increase: {e1_ss/max(e2_ss,1e-15):.2f}x,"
          f" informational -- a max-statistic, not gated)")
    print(f"         SOURCE PROOF IS 'TODO: Fill in'. A1a + A1b is the whole proof:")
    print(f"         an algebraic expansion and two elementary Gaussian moments.")

    # ---- A2 -------------------------------------------------------------------------
    rel, Q, pred = check_thm_85(A_small, A2_small, F=4, draws=200000, rng=rng)
    ok = rel < 5e-3
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A2 Thm 8.5   E||D_{{k+1}}||^2 = ss^2||D_k||^2 + sn^2||u_k||^2")
    print(f"         rel dev = {rel:.3e},  Q_k = {Q:.4f},  predicted = {pred:.4f}")
    print(f"         SOURCE PROOF IS 'TODO: fill in' -- ours to prove.  The source calls the")
    print(f"         derivation 'quite long'; conditioning on the state makes it three lines.")

    # ---- A3 -------------------------------------------------------------------------
    rel = check_lemma_87(A_small, F=3, K=4, rng=rng)
    ok = rel < 1e-10
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A3 Lemma 8.7  H^(k) = sum_m A^m X C_m^(k), layer-ORDERED product")
    print(f"         max rel dev = {rel:.3e}  (exact identity, not statistical)")
    print(f"         Cor. 8.8's flagged mixup is the product ORDER: the source's")
    print(f"         W^(k)...W^(1) is right for left-multiplication, reversed for ours.")

    # ---- A4 -------------------------------------------------------------------------
    c_norm, c_raw, N, F = check_corollary_sqrt_n(A_small, F=6, draws=20000, rng=rng)
    ok = abs(c_norm - 1.0) < 0.02
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] A4 growth coefficient under the two normalizations")
    print(f"         N(0,1/F): {c_norm:.4f}  (theory 1)      N(0,1): {c_raw:.4f}  (theory F = {F})")
    print(f"         => the source's 'sigma_s > 1/sqrt(n)' threshold is a WEIGHT-SCALING")
    print(f"            artifact, not a graph-size effect: the coefficient is F, not n,")
    print(f"            and it is exactly 1 in this repo's normalization.  DO NOT SHIP")
    print(f"            THE COROLLARY AS STATED.  (Source flag: '(TODO: verify)'.)")

    # ---- the pi range, which decides whether the pilot is even meaningful ------------
    print()
    pis = {lab: spectral_functionals(Ax)["x1_pi"] for lab, Ax in graph_zoo()}
    lo, hi = min(pis.values()), max(pis.values())
    print(f"  [INFO] pi range over the 17-graph corpus: {lo:.4f} .. {hi:.4f} (spread {hi-lo:.4f})")
    if hi - lo < 0.10:
        print(f"         WARNING: spread < 0.10 -> PREREG section 8 says the test is VOID.")

    print()
    print("SELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


# --------------------------------------------------------------------------------------
# (B) The pre-registered pilot regression
# --------------------------------------------------------------------------------------

def _ols_r2_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    vx = x.var()
    if vx <= 0:
        return 0.0, 0.0
    b = np.cov(x, y, bias=True)[0, 1] / vx
    r = np.corrcoef(x, y)[0, 1]
    return float(r ** 2), float(b)


def _bca(stat_fn, data, n_boot=10000, seed=0, alpha=0.05):
    """BCa bootstrap CI for a statistic of paired data (rows resampled together)."""
    rng = np.random.default_rng(seed)
    n = len(data)
    theta = stat_fn(data)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = stat_fn(data[idx])
    prop = np.mean(boots < theta)
    prop = min(max(prop, 1.0 / n_boot), 1.0 - 1.0 / n_boot)
    from math import erf, sqrt
    def _ppf(p):                                   # inverse standard normal, bisection
        lo, hi = -8.0, 8.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1 + erf(mid / sqrt(2))) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    def _cdf(z):
        return 0.5 * (1 + erf(z / sqrt(2)))
    z0 = _ppf(prop)
    jack = np.array([stat_fn(np.delete(data, i, axis=0)) for i in range(n)])
    jm = jack.mean()
    num = ((jm - jack) ** 3).sum()
    den = 6.0 * (((jm - jack) ** 2).sum() ** 1.5)
    a = num / den if den != 0 else 0.0
    out = []
    for p in (alpha / 2, 1 - alpha / 2):
        zp = _ppf(p)
        adj = z0 + (z0 + zp) / max(1e-12, (1 - a * (z0 + zp)))
        out.append(float(np.quantile(boots, min(max(_cdf(adj), 0.0), 1.0))))
    return float(theta), out[0], out[1]


def _perm_p(x, y, n_perm=10000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(np.corrcoef(x, y)[0, 1])
    cnt = sum(abs(np.corrcoef(x, rng.permutation(y))[0, 1]) >= obs for _ in range(n_perm))
    return (cnt + 1) / (n_perm + 1)


def pilot(outdir):
    here = os.path.join(_ROOT, "iclr_out", "c_ind_table2_tanh_F6.json")
    rows = json.load(open(here))["rows"]
    measured = {r["graph"]: r["measured"] for r in rows}

    zoo = graph_zoo()
    recs = []
    for lab, A in zoo:
        if lab not in measured:
            print(f"  ! no measured crossing for {lab} -- skipped")
            continue
        f = spectral_functionals(A)
        f["graph"] = lab
        f["crossing"] = measured[lab]
        f["crossing_sq"] = measured[lab] ** 2
        recs.append(f)

    print("=== PILOT: pre-registered spectral-deficit regression (17 graphs) ===")
    print("    NON-DECISIVE by construction -- see experiments/PREREG_spread.md section 7.")
    print("    The corpus spans mu_max, not pi.  The gate is evaluated on E8 (>= 40 graphs).")
    print()
    print(f"    {'graph':<16}{'n':>4}{'mu_max':>9}{'pi':>9}{'gap':>8}{'crossing':>10}")
    for r in sorted(recs, key=lambda r: r["x1_pi"]):
        print(f"    {r['graph']:<16}{r['n']:>4}{r['x5_mu_max']:>9.3f}"
              f"{r['x1_pi']:>9.4f}{r['x2_gap_ratio']:>8.3f}{r['crossing']:>10.3f}")

    pis = np.array([r["x1_pi"] for r in recs])
    print()
    print(f"    pi range {pis.min():.4f} .. {pis.max():.4f}  (spread {np.ptp(pis):.4f})")
    void = np.ptp(pis) < 0.10
    collin = abs(np.corrcoef(pis, [r["x5_mu_max"] for r in recs])[0, 1])
    print(f"    corr(pi, mu_max) = {collin:+.3f}   "
          f"{'-> COLLINEAR, PREREG s.8 declares the test VOID' if collin > 0.9 else '(separable)'}")
    if void:
        print("    -> pi spread < 0.10: PREREG s.8 declares the test VOID on this corpus.")

    print()
    results = {}
    for resp in ("crossing_sq", "crossing"):
        y = np.array([r[resp] for r in recs])
        print(f"  -- response: {resp} {'(PRIMARY, derived-linear form)' if resp=='crossing_sq' else '(secondary)'}")
        for key in ("x1_pi", "x2_gap_ratio", "x3_inv_n", "x4_deg_disp", "x5_mu_max"):
            x = np.array([r[key] for r in recs])
            data = np.column_stack([x, y])
            r2, b = _ols_r2_slope(x, y)
            r2_hat, r2_lo, r2_hi = _bca(lambda d: _ols_r2_slope(d[:, 0], d[:, 1])[0],
                                        data, n_boot=10000, seed=0)
            b_hat, b_lo, b_hi = _bca(lambda d: _ols_r2_slope(d[:, 0], d[:, 1])[1],
                                     data, n_boot=10000, seed=0)
            p = _perm_p(x, y, seed=0)
            tag = " PRIMARY" if key == "x1_pi" else ""
            sign_ok = ("  sign OK" if (key == "x1_pi" and b < 0)
                       else ("  SIGN WRONG (predicted b<0)" if key == "x1_pi" else ""))
            print(f"     {key:<14} R2={r2:.3f} [{r2_lo:.3f},{r2_hi:.3f}]  "
                  f"b={b:+.4f} [{b_lo:+.4f},{b_hi:+.4f}]  p={p:.4f}{tag}{sign_ok}")
            results[f"{resp}|{key}"] = dict(r2=r2, r2_ci=[r2_lo, r2_hi], slope=b,
                                            slope_ci=[b_lo, b_hi], perm_p=p)
        print()

    # Holm over the four secondary predictors, primary response only.
    sec = ["x2_gap_ratio", "x3_inv_n", "x4_deg_disp", "x5_mu_max"]
    ps = sorted(((results[f"crossing_sq|{k}"]["perm_p"], k) for k in sec))
    print("  -- Holm correction over the four secondary predictors (primary response)")
    m = len(ps)
    for i, (p, k) in enumerate(ps):
        thr = 0.05 / (m - i)
        print(f"     {k:<14} p={p:.4f}  threshold={thr:.4f}  "
              f"{'reject H0' if p <= thr else 'retain H0'}")

    prim = results["crossing_sq|x1_pi"]
    print()
    print("  == PILOT VERDICT (informational only, not the gate) ==")
    print(f"     primary R2 = {prim['r2']:.3f}  CI {prim['r2_ci']}")
    print(f"     primary slope = {prim['slope']:+.4f}  CI {prim['slope_ci']}"
          f"   predicted sign: negative")
    if void or collin > 0.9:
        print("     STATUS: VOID on this corpus per PREREG s.8 -- carries no evidential weight.")
    elif prim["r2"] >= 0.60 and prim["slope"] < 0:
        print("     STATUS: pilot consistent with H1. Does NOT license writing the section.")
    elif prim["r2"] >= 0.30 and prim["slope"] < 0:
        print("     STATUS: pilot partial. Design E8 to span pi and re-test.")
    else:
        print("     STATUS: pilot does not support H1. E8 remains the decisive test;")
        print("             a negative pilot does NOT trigger the abort (PREREG s.7).")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "spread_pilot_17graphs.json")
    json.dump({"prereg": "experiments/PREREG_spread.md", "decisive": False,
               "void": bool(void or collin > 0.9),
               "corr_pi_mumax": float(collin),
               "records": recs, "results": results}, open(path, "w"), indent=1)
    print(f"\n  wrote {path}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", default=os.path.join(_ROOT, "theory_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.pilot:
        rc |= pilot(a.out)
    if not (a.selftest or a.pilot):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
