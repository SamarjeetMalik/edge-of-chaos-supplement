#!/usr/bin/env python3
"""
C_ind: the order/chaos boundary linearized at the fixed point the recursion
REACHES, not at the origin.

WHY. C_lin (linear_boundary.py, Prop. 1) linearizes (1) at H = 0, which is a
fixed point only when phi is odd AND sigma_b = 0. Table 1 of the report shows
the orbit sits at the origin to machine precision for sigma_s <= 1 and departs
immediately above -- i.e. the hypothesis fails exactly where the boundary is.
Measured crossings land 41-93% outside the RAW conic C_lin (mean 75%), or
26-72% (mean 56%) outside the finite-width-corrected boundary 0.9729, which is
the baseline the paper quotes throughout. Always say which.

CONSTRUCTION. Take the leading eigendirection of the (symmetric) operator A,
eigenvalue mu_max, and write

    g  =  sigma_s^2 + mu_max^2 sigma_n^2          (the only way the graph enters)

The pre-activation variance q_Z obeys the mean-field self-consistency

    q_Z  =  g * E[ phi(sqrt(q_Z) xi)^2 ]  +  sigma_b^2 ,      xi ~ N(0,1)   (*)

and the annealed tangent growth rate at that fixed point is g * E[phi'(Z)^2].
So the boundary is

    C_ind :   g * E[ phi'(Z)^2 ]  =  1 ,    Z ~ N(0, q_Z*) solving (*)

At sigma_b = 0 and g <= 1 the only root of (*) is q_Z = 0, where E[phi'^2] = 1
and C_ind collapses onto C_lin.

REFUTED HYPOTHESIS, kept as the record of what this module was built to test.
This docstring used to continue: "Above g = 1 the nontrivial root opens, phi'
damps, and C_ind moves outward. That direction is the one Prop. 2 requires."
THAT IS FALSE, and it is the finding. The nontrivial root does open, but the
gain never returns to 1: by the Gaussian Poincare inequality, oddness makes
E[phi(Z)^2] a variance, so E[phi(Z)^2] <= q * E[phi'(Z)^2], and substituting
the fixed point q = g E[phi(Z)^2] gives g E[phi'(Z)^2] >= 1 for every g > 1,
strictly unless phi is affine. So C_ind == C_lin at sigma_b = 0 -- mean field
predicts NO displacement, and C_ind does not move outward at all. See the paper's
Prop. 3 and its proof; lines 141-144 below already said this and contradicted
the paragraph above them until 2026-08-17.

TWO THINGS THIS BUYS. (i) sigma_b > 0 is admissible: (*) is unchanged, whereas
C_lin does not exist there at all (no origin fixed point). (ii) the operator
enters only through mu_max, so the random-walk case (mu_max = 1 exactly) is
predicted separately.

SCOPE. This is mean-field: F -> infinity, single leading mode. The measurements
it is compared against are at F = 6 on graphs of n = 8-37, so a finite-width
correction is expected and is applied explicitly (--fw), reusing the
independently measured law 1 + 0.5632/F from boundary_extensions.py.

Usage:
    python induced_boundary.py --selftest        # invariants, no data needed
    python induced_boundary.py --table2          # predict the 17 published crossings
    python induced_boundary.py --table2 --out iclr_out
"""
import argparse
import json
import os
import sys

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf as _erf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# Quadrature for E[f(sqrt(q) xi)], xi ~ N(0,1).
#
# CHANGED 2026-08-17 from Gauss-Hermite(201) to a SPLIT Gauss-Legendre rule, and
# the reason is a real error that shipped:
#
#   softsign has phi'(x) = 1/(1+|x|)^2, so phi'^2 has a KINK at x = 0. Gauss-
#   Hermite converges fast only for smooth integrands, and on this one it was
#   wrong by 3.1% at q=0.5, 5.6% at q=1 and 14.9% at q=3.
#
# The old --selftest could not see it: it compared 201 nodes against 81 nodes OF
# THE SAME RULE, and both converge to the same wrong answer. A convergence check
# between two members of one broken family is not a correctness check. Check 9
# now validates against an independent adaptive integrator, on softsign.
#
# Splitting at the origin puts the kink on an interval boundary, where Gauss-
# Legendre is exact to its usual order. Nodes are precomputed in standardised
# units so this stays as fast as the rule it replaces -- gauss() is called inside
# root-finding loops and cannot afford adaptive quadrature.
_QN = 240                       # per half-interval
_Q_T = 40.0                     # +/- 40 sigma; the tail beyond is < 1e-300


def _build_nodes(n=_QN, T=_Q_T):
    xl, wl = np.polynomial.legendre.leggauss(n)
    lo_x = 0.5 * (xl - 1.0) * T                       # map [-1,1] -> [-T, 0]
    hi_x = 0.5 * (xl + 1.0) * T                       # map [-1,1] -> [ 0, T]
    jac = 0.5 * T
    x = np.concatenate([lo_x, hi_x])
    w = np.concatenate([wl, wl]) * jac
    w = w * np.exp(-0.5 * x ** 2) / np.sqrt(2.0 * np.pi)
    return x, w / w.sum()


_QX, _QW = _build_nodes()

# The finite-width law measured independently in boundary_extensions.py.
# Reported in the report as an empirical interpolation, NOT an asymptotic
# expansion -- do not upgrade this claim.
FW_A = 0.5632   # superseded 2026-09-14 by the exact law in finite_width.py; kept for provenance
import finite_width as FWL  # exact finite-width law (Theorem 1)


# ============================================================================
# activations: odd, C^1, phi'(0) = 1, sup|phi'| = 1  (Prop. 1-2 hypotheses)
# ============================================================================
def _sublinear(x):
    return x * (1.0 + x * x) ** -0.25


def _d_sublinear(x):
    x2 = x * x
    return (1.0 + x2) ** -0.25 - 0.5 * x2 * (1.0 + x2) ** -1.25


ACTIVATIONS = {
    # name:      (phi,                          phi')
    "tanh": (np.tanh, lambda x: 1.0 - np.tanh(x) ** 2),
    "erf": (lambda x: _erf(np.sqrt(np.pi) * x / 2.0),
            lambda x: np.exp(-np.pi * x * x / 4.0)),
    "arctan": (np.arctan, lambda x: 1.0 / (1.0 + x * x)),
    "softsign": (lambda x: x / (1.0 + np.abs(x)),
                 lambda x: 1.0 / (1.0 + np.abs(x)) ** 2),
    "sublinear": (_sublinear, _d_sublinear),
    "identity": (lambda x: x, lambda x: np.ones_like(x)),
}


def gauss(f, q):
    """E[f(Z)], Z ~ N(0, q).  q >= 0; q = 0 collapses to f(0)."""
    if q <= 0.0:
        return float(f(np.zeros(1))[0]) if hasattr(f(np.zeros(1)), "__len__") \
            else float(f(0.0))
    return float(np.dot(_QW, f(np.sqrt(q) * _QX)))


# ============================================================================
# the self-consistency (*) and the boundary
# ============================================================================
def fixed_point_qz(g, phi, sigma_b=0.0, qz_max=1e4):
    """Largest root of  q = g E[phi(sqrt(q) xi)^2] + sigma_b^2.

    At sigma_b = 0 the trivial root q = 0 always exists; we return the
    nontrivial one when it opens (g > 1 for phi'(0) = 1), else 0.
    """
    def resid(q):
        return g * gauss(lambda z: phi(z) ** 2, q) + sigma_b ** 2 - q

    if sigma_b == 0.0:
        # resid(0) = 0 exactly. Probe just above to see if the branch opened.
        eps = 1e-9
        if resid(eps) <= 0.0:
            return 0.0
    hi = max(1.0, 4.0 * (g + sigma_b ** 2))
    while resid(hi) > 0.0 and hi < qz_max:
        hi *= 2.0
    if hi >= qz_max:
        return float("nan")
    lo = 1e-12 if sigma_b == 0.0 else 0.0
    if resid(lo) < 0.0:
        return 0.0
    return float(brentq(resid, lo, hi, xtol=1e-14, rtol=1e-13))


def tangent_gain(g, phi, dphi, sigma_b=0.0):
    """g * E[phi'(Z)^2] at the induced fixed point. Boundary is gain == 1."""
    qz = fixed_point_qz(g, phi, sigma_b)
    if not np.isfinite(qz):
        return float("nan"), float("nan")
    return g * gauss(lambda z: dphi(z) ** 2, qz), qz


def g_critical(phi, dphi, sigma_b=0.0, g_hi=200.0, n_scan=400):
    """Solve g * E[phi'(Z)^2] = 1 for g, in EITHER crossing direction.

    At sigma_b = 0 the gain rises monotonically from exactly 1 at g = 1 and
    never returns -- C_ind degenerates onto C_lin (see module docstring and
    --selftest). At sigma_b > 0 the gain starts below 1 and crosses upward.
    Scanning both ways avoids assuming which regime we are in.
    """
    def f(g):
        return tangent_gain(g, phi, dphi, sigma_b)[0] - 1.0

    lo = 1.0 + 1e-9 if sigma_b == 0.0 else 1e-6
    gs = np.linspace(lo, g_hi, n_scan)
    prev_g, prev_f = gs[0], f(gs[0])
    for g in gs[1:]:
        cur = f(g)
        if np.isfinite(prev_f) and np.isfinite(cur) and prev_f * cur < 0.0:
            return float(brentq(f, prev_g, g, xtol=1e-12, rtol=1e-12))
        prev_g, prev_f = g, cur
    return float("nan")              # no sign change in [lo, g_hi]


def gain_is_degenerate(phi, dphi, sigma_b=0.0, g_hi=50.0, n=200):
    """True when g*E[phi'^2] >= 1 for all g >= 1 -- i.e. C_ind == C_lin.

    This is the zero-bias case, and it is a RESULT, not a failure: mean field
    predicts no displacement at sigma_b = 0.
    """
    gs = np.linspace(1.0, g_hi, n)
    vals = [tangent_gain(g, phi, dphi, sigma_b)[0] for g in gs]
    vals = [v for v in vals if np.isfinite(v)]
    return bool(vals) and min(vals) >= 1.0 - 1e-9


def sigma_s_on_ray(g, ray_frac=0.5):
    """Graph-active ray sigma_n = ray_frac / mu_max  =>  mu^2 sigma_n^2 = frac^2.

    So g = sigma_s^2 + ray_frac^2 and the prediction is graph-INDEPENDENT --
    by design of the ray (report eq. 3). Returns nan below the ray floor.
    """
    v = g - ray_frac ** 2
    return float(np.sqrt(v)) if v > 0 else float("nan")


def sigma_s_on_ray_fw(g, F, ray_frac=0.5, apply_fw=True):
    """Finite-width-corrected ray crossing for a conic of critical gain g.

    SETTLED 2026-08-29. The finite-width law corrects the conic RADIUS, not the
    ray crossing. boundary_extensions.py:tanh_boundary calls it the "RHS gain
    sigma_crit(F)^2 with sigma_crit = 1 + a/F", so the conic is

        sigma_s^2 + mu^2 sigma_n^2  =  g * sigma_crit(F)^2

    and on the graph-active ray (mu^2 sigma_n^2 = ray_frac^2) the crossing is
    sqrt(g * sigma_crit^2 - ray_frac^2).  At g = 1, F = 6 that is 0.9729.

    This module previously used C_LIN_RAY * sigma_crit = 0.8660 * 1.0939 =
    0.9473, which scales the CROSSING instead -- a different operation, because
    the ray height mu*sigma_n = ray_frac is fixed by the measurement and is not
    dilated with the conic. Every other consumer already used the radius form
    (r1_convergence.py:88, analyze_by_size.py:43, paper/make_figures_revision
    .py:55, and sweeps/make_final_figures.py, corrected 2026-08-17), so
    this file was the last holdout and the paper carried both conventions.
    """
    fw2 = FWL.g_lin(F) if apply_fw else 1.0
    v = g * fw2 - ray_frac ** 2
    return float(np.sqrt(v)) if v > 0 else float("nan")


# ============================================================================
# the 17 published measurements (report Table 2; F = 6, L = 160, S = 32)
# ============================================================================
TABLE2 = [
    # name,            n,  mu_max, tanh crossing, linear control
    ("MUTAG-1",        13,  2.387, 1.386, 0.961),
    ("MUTAG-0",        17,  2.457, 1.223, 0.974),
    ("repo-far",        8,  3.290, 1.560, 0.974),
    ("PROTEINS-0",     27,  3.604, 1.672, 0.974),
    ("repo-middle",     8,  3.873, 1.610, 0.974),
    ("WS-n16",         16,  4.148, 1.560, 0.961),
    ("WS-n32",         32,  4.311, 1.423, 0.986),
    ("repo-close",      8,  4.478, 1.635, 0.974),
    ("PROTEINS-1",     24,  4.524, 1.435, 0.974),
    ("BA-n16",         16,  4.585, 1.498, 0.961),
    ("ENZYMES-1",      23,  4.761, 1.635, 0.986),
    ("ENZYMES-0",      37,  4.953, 1.485, 0.974),
    ("ER-n16",         16,  5.635, 1.523, 0.961),
    ("BA-n32",         32,  7.468, 1.335, 0.986),
    ("ER-n32",         32,  7.993, 1.410, 0.986),
    ("IMDB-BINARY-0",  20,  9.103, 1.672, 0.961),
    ("IMDB-BINARY-1",  32, 11.466, 1.660, 0.986),
]
C_LIN_RAY = 0.8660254037844386          # sqrt(1 - 1/4)


def predict_table2(F=6, apply_fw=True, sigma_b=0.0, act="tanh"):
    phi, dphi = ACTIVATIONS[act]
    gc = g_critical(phi, dphi, sigma_b)
    degenerate = not np.isfinite(gc) and gain_is_degenerate(phi, dphi, sigma_b)
    if degenerate:
        # Mean field predicts NO displacement: C_ind collapses onto C_lin.
        gc, s_ind = 1.0, C_LIN_RAY
    else:
        s_ind = sigma_s_on_ray(gc)
    fw = math.sqrt(FWL.g_lin(F)) if apply_fw else 1.0
    # Radius-scaled, not crossing-scaled -- see sigma_s_on_ray_fw. gc is 1.0 in
    # the degenerate branch, so C_ind_fw and C_lin_fw stay identical there and
    # the R1 "0.000e+00" result is preserved by construction.
    s_ind_fw = sigma_s_on_ray_fw(gc, F, apply_fw=apply_fw)
    s_lin_fw = sigma_s_on_ray_fw(1.0, F, apply_fw=apply_fw)

    rows = []
    for name, n, mu, meas, lin_ctl in TABLE2:
        rows.append({
            "graph": name, "n": n, "mu_max": mu, "measured": meas,
            "linear_control": lin_ctl,
            "C_lin": C_LIN_RAY, "C_lin_fw": s_lin_fw,
            "C_ind": s_ind, "C_ind_fw": s_ind_fw,
            # BUG FIXED 2026-08-17. These two columns used to be
            #     err_C_lin = (meas - C_LIN_RAY) / meas      <- RAW baseline
            #     err_C_ind = (meas - s_ind_fw)  / meas      <- FW-CORRECTED baseline
            # i.e. the same predicted value measured against two different
            # baselines, which manufactured a spurious "C_ind beats C_lin by 5.3
            # points" out of nothing but the 1 + 0.5632/F factor. (The figures
            # then were 37.8% vs 43.1%, on the crossing-scaled fw baseline this
            # module used until 2026-08-29; on the settled radius-scaled one the
            # fw column is 36.1%.)
            # When sigma_b = 0 the mean field is degenerate and C_ind IS C_lin
            # bit-for-bit, so any difference between these columns is an artifact
            # by construction. Both baselines are now reported for both objects.
            "err_C_lin_raw": (meas - C_LIN_RAY) / meas,
            "err_C_ind_raw": (meas - s_ind) / meas,
            "err_C_lin_fw": (meas - s_lin_fw) / meas,
            "err_C_ind_fw": (meas - s_ind_fw) / meas,
        })
    return {"activation": act, "F": F, "sigma_b": sigma_b,
            "g_crit": gc, "C_ind_ray": s_ind, "fw_factor": fw,
            "C_ind_ray_fw": s_ind_fw, "C_lin_ray_fw": s_lin_fw,
            "mean_field_degenerate": bool(degenerate), "rows": rows}


def report_table2(res):
    print(f"\n=== C_ind vs the 17 published crossings "
          f"(phi={res['activation']}, F={res['F']}, sigma_b={res['sigma_b']}) ===")
    print(f"g_crit = {res['g_crit']:.6f}   ->  C_ind (ray) = {res['C_ind_ray']:.4f}"
          f"   -> radius x {res['fw_factor']:.4f} = {res['C_ind_ray_fw']:.4f}")
    print(f"C_lin (ray) = {C_LIN_RAY:.4f}   -> finite-width (radius-scaled) "
          f"= {res['C_lin_ray_fw']:.4f}")
    print(f"\n{'':16s} {'':>7s} {'':>9s} {'--- raw baseline --':>21s} "
          f"{'-- fw-corrected --':>21s}")
    print(f"{'graph':16s} {'mu_max':>7s} {'measured':>9s} "
          f"{'C_lin':>10s} {'C_ind':>10s} {'C_lin':>10s} {'C_ind':>10s}")
    print("-" * 78)
    for r in res["rows"]:
        print(f"{r['graph']:16s} {r['mu_max']:7.3f} {r['measured']:9.3f} "
              f"{100*r['err_C_lin_raw']:9.1f}% {100*r['err_C_ind_raw']:9.1f}% "
              f"{100*r['err_C_lin_fw']:9.1f}% {100*r['err_C_ind_fw']:9.1f}%")

    el = np.abs([r["err_C_lin_raw"] for r in res["rows"]])
    ei = np.abs([r["err_C_ind_raw"] for r in res["rows"]])
    elf = np.abs([r["err_C_lin_fw"] for r in res["rows"]])
    eif = np.abs([r["err_C_ind_fw"] for r in res["rows"]])
    meas = np.array([r["measured"] for r in res["rows"]])
    print("-" * 78)
    print(f"{'median |err|':16s} {'':>7s} {'':>9s} "
          f"{100*np.median(el):9.1f}% {100*np.median(ei):9.1f}% "
          f"{100*np.median(elf):9.1f}% {100*np.median(eif):9.1f}%")
    print(f"{'max |err|':16s} {'':>7s} {'':>9s} "
          f"{100*el.max():9.1f}% {100*ei.max():9.1f}% "
          f"{100*elf.max():9.1f}% {100*eif.max():9.1f}%")
    same = max(np.abs(el - ei).max(), np.abs(elf - eif).max())
    print(f"\nC_lin vs C_ind, like-for-like baseline: max |difference| = {same:.3e}")
    if res.get("mean_field_degenerate"):
        print("  -> ZERO by construction: at sigma_b = 0 the mean field is degenerate,")
        print("     so C_ind IS C_lin. Any nonzero gap here would be a bug (there was")
        print("     one until 2026-08-17: the two columns used different baselines).")
    print(f"\nmeasured spread: {meas.min():.3f}-{meas.max():.3f} "
          f"(mean {meas.mean():.3f}, sd {meas.std(ddof=1):.3f})")
    print("NOTE: on this ray BOTH C_lin and C_ind are graph-independent by "
          "construction\n      (report eq. 3), so neither can explain the "
          "per-graph spread. See --selftest.")

    # Gate on the finite-width-corrected baseline, which is the one the paper
    # quotes throughout (CLAIM_LEDGER L1). It is also the FRIENDLIER of the two
    # (36.1% vs 43.1%), so failing on it is the stronger statement. Before 2026-08-17 this line
    # read np.median(ei) with ei on the fw baseline and the C_lin column on the
    # raw one, which is what produced the spurious 5.3-point "improvement".
    gate = np.median(eif)
    verdict = ("PASS (<=10%)" if gate <= 0.10 else
               "PARTIAL (10-25%: 'reduces the error, does not close it')"
               if gate <= 0.25 else "FAIL (>25%)")
    print(f"\nACCEPTANCE GATE (plan W2): median |err| = {100*gate:.1f}%  ->  {verdict}")
    if res.get("mean_field_degenerate"):
        print("\n*** MEAN FIELD IS DEGENERATE AT sigma_b = 0 ***")
        print("    g*E[phi'^2] rises monotonically from exactly 1 at g = 1 and never")
        print("    returns, so C_ind collapses onto C_lin for EVERY odd activation.")
        print("    This reproduces the classical zero-bias edge of chaos at sigma_w = 1")
        print("    (Poole et al. 2016), and it is a RESULT, not a solver failure:")
        print("    the measured displacement (41-93% over the raw conic, 26-72% [superseded: 45-91% once converged, App. J]")
        print("    over the finite-width-corrected boundary) is NOT a mean-field")
        print("    effect.")
        print("    It must be finite-width and/or quenched. Run --sigma-b > 0, where")
        print("    C_ind exists and C_lin does not.")
    return gate


# ============================================================================
# selftest
# ============================================================================
def selftest():
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    print("=== induced_boundary selftest ===")

    # 1. quadrature: E[Z^2] = q, E[Z^4] = 3q^2
    for q in (0.3, 1.0, 7.5):
        m2 = gauss(lambda z: z ** 2, q)
        m4 = gauss(lambda z: z ** 4, q)
        chk(f"gauss moments q={q}", abs(m2 - q) < 1e-10 and abs(m4 - 3 * q * q) < 1e-8,
            f"(m2={m2:.6g}, m4={m4:.6g})")

    # 2. every activation has phi(0)=0, phi'(0)=1, sup|phi'|<=1
    for name, (phi, dphi) in ACTIVATIONS.items():
        x = np.linspace(-40, 40, 20001)
        chk(f"{name}: phi(0)=0, phi'(0)=1, sup|phi'|<=1",
            abs(float(phi(np.zeros(1))[0] if np.ndim(phi(np.zeros(1))) else phi(0.0))) < 1e-12
            and abs(float(np.atleast_1d(dphi(np.zeros(1)))[0]) - 1.0) < 1e-9
            and np.max(np.abs(dphi(x))) <= 1.0 + 1e-9)

    # 3. identity: no damping, so C_ind must equal C_lin exactly (boundary g = 1).
    #
    # REWRITTEN 2026-08-29. This check used to read
    #     gi = g_critical(phi, dphi)
    #     chk("identity: g_crit == 1", np.isnan(gi) or abs(gi - 1.0) < 1e-4)
    # and it was VACUOUS. g_critical returns nan for the identity, so the
    # np.isnan disjunct satisfied it unconditionally -- and it satisfies it for
    # tanh, erf and softsign too, i.e. for exactly the damping activations the
    # identity is supposed to be distinguished from. A check that passes for
    # every input tests nothing. This is the same failure the quadrature note
    # above describes: an instrument validated only against itself.
    #
    # WHY the nan. The identity is the Poincare EQUALITY case -- which is why
    # |phi'| <= phi'(0) = 1 is load-bearing rather than decorative -- and it is
    # also why the fixed point cannot be found numerically here: resid(q) =
    # (g-1)q vanishes identically at g = 1, so the ~3e-14 relative quadrature
    # error in E[Z^2] IS the whole signal and the branch-open probe misfires.
    # For g > 1 the nan is mathematically correct: q = g q has no finite
    # nontrivial root. So the nan is expected; it is simply not evidence.
    #
    # Test the invariant with an instrument that can see it. For the identity
    # E[phi'^2] = 1 exactly at every q, hence the induced gain is exactly g,
    # hence the boundary is exactly g = 1, i.e. C_ind == C_lin.
    phi, dphi = ACTIVATIONS["identity"]

    d_id = max(abs(gauss(lambda z: dphi(z) ** 2, q) - 1.0)
               for q in (0.0, 1e-9, 0.3, 1.0, 7.5, 100.0))
    chk("identity: E[phi'^2] == 1 at every q (no damping)", d_id < 1e-12,
        f"(max |E[phi'^2] - 1| = {d_id:.3e})")

    d_gain = max(abs(g * gauss(lambda z: dphi(z) ** 2, q) - g)
                 for g in (1.0, 1.05, 2.0, 10.0) for q in (0.0, 1.0, 7.5))
    chk("identity: induced gain == g, so the boundary is g == 1 (C_ind == C_lin)",
        d_gain < 1e-12, f"(max |gain - g| = {d_gain:.3e})")

    # The discriminating power the old check lacked: a damping activation must
    # come out strictly below the identity, or the two are not being told apart.
    e_tanh = gauss(lambda z: ACTIVATIONS["tanh"][1](z) ** 2, 1.0)
    chk("identity vs tanh: tanh damps at q=1, identity does not",
        e_tanh < 1.0 - 1e-3,
        f"(E[tanh'^2]={e_tanh:.6f} < 1.0 = E[identity'^2])")

    # Recorded as an expectation, not accepted as a pass.
    gi = g_critical(phi, dphi)
    chk("identity: g_critical is nan (its root sits at the excluded endpoint g=1)",
        np.isnan(gi), f"(g_crit={gi})")

    # 4. below g=1 at sigma_b=0 the only fixed point is the origin
    for g in (0.2, 0.5, 0.95):
        qz = fixed_point_qz(g, np.tanh)
        chk(f"tanh: q*=0 for g={g} (ordered side)", qz == 0.0, f"(q*={qz:.3g})")

    # 5. above g=1 the branch opens and gain starts above 1
    gain, qz = tangent_gain(1.05, np.tanh, ACTIVATIONS["tanh"][1])
    chk("tanh: branch opens for g=1.05", qz > 0 and gain > 1.0,
        f"(q*={qz:.4g}, gain={gain:.4f})")

    # 6. KEY RESULT: at sigma_b = 0 mean field predicts NO displacement.
    #    The gain rises monotonically from 1 and never returns, so C_ind
    #    degenerates onto C_lin. This reproduces the classical zero-bias
    #    tanh edge of chaos at sigma_w = 1 (Poole et al. 2016) and it means
    #    the measured displacement (41-93% raw, 26-72% fw-corrected) is NOT a
    #    mean-field effect.
    for act in ("tanh", "erf", "arctan", "softsign", "sublinear"):
        chk(f"{act}: C_ind == C_lin at sigma_b=0 (mean field sees no displacement)",
            gain_is_degenerate(*ACTIVATIONS[act], sigma_b=0.0))

    # 7. sigma_b > 0: C_lin does not exist (no origin fixed point); C_ind does.
    for sb in (0.1, 0.3, 0.6):
        gcb = g_critical(*ACTIVATIONS["tanh"], sigma_b=sb)
        chk(f"tanh: C_ind defined at sigma_b={sb} where C_lin is not",
            np.isfinite(gcb) and gcb > 1.0, f"(g_crit={gcb:.4f})")

    # 8. and it must move outward with bias (more bias -> more damping)
    gcs = [g_critical(*ACTIVATIONS["tanh"], sigma_b=sb) for sb in (0.1, 0.3, 0.6)]
    chk("tanh: g_crit increases with sigma_b", all(np.diff(gcs) > 0),
        f"({[round(x, 4) for x in gcs]})")

    # 9. quadrature CORRECTNESS, against an independent adaptive integrator.
    #    The old version compared 201 vs 81 nodes of the same Gauss-Hermite rule,
    #    which cannot detect a systematic error -- both converge to the same wrong
    #    answer, and on softsign that answer was 14.9% off at q = 3. Test the
    #    activation that actually breaks, not the easy one.
    from scipy.integrate import quad as _quad
    worst_q = 0.0
    for _name in ("softsign", "tanh", "sublinear"):
        _, _dp = ACTIVATIONS[_name]
        for _q in (0.5, 1.0, 3.0):
            ours = gauss(lambda z: _dp(z) ** 2, _q)
            def _integrand(t, _q=_q, _dp=_dp):
                return (_dp(np.array([t]))[0] ** 2
                        * np.exp(-t * t / (2 * _q))
                        / (np.sqrt(_q) * np.sqrt(2 * np.pi)))
            ref = (_quad(_integrand, -40 * np.sqrt(_q), 0.0, limit=400)[0]
                   + _quad(_integrand, 0.0, 40 * np.sqrt(_q), limit=400)[0])
            worst_q = max(worst_q, abs(ours - ref) / ref)
    chk("quadrature correct vs adaptive reference (incl. softsign's kink)",
        worst_q < 1e-6, f"(worst rel err={worst_q:.2e})")

    print(f"\nSELFTEST: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table2", action="store_true",
                    help="predict the 17 published crossings")
    ap.add_argument("--act", default="tanh", choices=list(ACTIVATIONS))
    ap.add_argument("--F", type=int, default=6)
    ap.add_argument("--sigma-b", type=float, default=0.0)
    ap.add_argument("--no-fw", action="store_true",
                    help="skip the 1+0.5632/F finite-width correction")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    if a.table2:
        res = predict_table2(F=a.F, apply_fw=not a.no_fw,
                             sigma_b=a.sigma_b, act=a.act)
        gate = report_table2(res)
        res["gate_median_abs_err"] = gate
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            p = os.path.join(a.out, f"c_ind_table2_{a.act}_F{a.F}.json")
            with open(p, "w") as f:
                json.dump(res, f, indent=2)
            print(f"\nwrote {p}")
        return 0

    # default: the activation sweep, against report Table 5
    print(f"\n=== C_ind by activation (sigma_b={a.sigma_b}, ray sigma_n=1/(2mu)) ===")
    print(f"{'phi':11s} {'g_crit':>9s} {'sigma_s(C_ind)':>15s} {'q* at crit':>11s} "
          f"{'E[phi_2]':>9s}")
    for name, (phi, dphi) in ACTIVATIONS.items():
        gc = g_critical(phi, dphi, a.sigma_b)
        if not np.isfinite(gc):
            print(f"{name:11s} {'--':>9s} {'no crossing':>15s}")
            continue
        qz = fixed_point_qz(gc, phi, a.sigma_b)
        e2 = gauss(lambda z: dphi(z) ** 2, qz)
        print(f"{name:11s} {gc:9.4f} {sigma_s_on_ray(gc):15.4f} {qz:11.4f} {e2:9.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
