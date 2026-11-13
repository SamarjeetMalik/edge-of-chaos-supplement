#!/usr/bin/env python3
"""
W4 -- separate E[phi'(Z)^2] from CV[phi'(Z)].

Report section 7.1 reports both statistics ordering chi* perfectly over five activations
and states that it cannot separate them.  This builds the two synthetic families that do.

    phi(x)  = sum_k a_k b_k tanh(x / b_k),   a_k >= 0, sum a_k = 1, b_k > 0
    phi'(x) = sum_k a_k sech^2(x / b_k)

odd, C^1, phi'(0) = 1, sup|phi'| = 1 -- so Propositions 1 and 2 apply unchanged and these
are admissible members of the same class as the five already tested.

    Family I   matched E[phi'^2] (+-0.5%),  CV spread >= 0.15
    Family II  matched CV        (+-2%),    E[phi'^2] spread >= 0.05

Pre-registration: experiments/PREREG_identifiability.md, written first.  The search below
reads NO chi* measurement -- it imports the mean-field solver from induced_boundary.py and
nothing else.  Design targets are mean-field; the achieved decorrelation MUST be
re-reported at F = 6 from the measured state law before anything is claimed (PREREG s.3).

Usage:
    python experiments/identifiability.py --selftest
    python experiments/identifiability.py --design [--out w4_out]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from induced_boundary import gauss, fixed_point_qz  # noqa: E402

# Operating point of report Table 5: sigma_s = 1.5, sigma_n = 1/(2 mu_max)
#   => g = sigma_s^2 + mu_max^2 sigma_n^2 = 2.25 + 0.25
G_OP = 2.5

# Tolerances and required spreads -- fixed by PREREG_identifiability.md s.4.
TOL_E_REL = 0.005      # Family I: E[phi'^2] matched to +-0.5%
TOL_CV_REL = 0.02      # Family II: CV matched to +-2%
MIN_CV_SPREAD = 0.15   # Family I
MIN_E_SPREAD = 0.05    # Family II
MIN_MEMBERS = 5
VOID_CORR = 0.7        # PREREG V2


def make_phi(a, b):
    """phi, phi' for the mixture with weights a (summing to 1) and scales b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)

    def phi(x):
        x = np.asarray(x, float)
        return np.sum(a[:, None] * b[:, None] * np.tanh(x[None, :] / b[:, None]), axis=0)

    def dphi(x):
        # sech^2(u) = 1 - tanh^2(u): stable as |u| -> inf, where cosh(u)^2 overflows.
        x = np.asarray(x, float)
        return np.sum(a[:, None] * (1.0 - np.tanh(x[None, :] / b[:, None]) ** 2), axis=0)

    return phi, dphi


def stats(a, b, g=G_OP):
    """(q*, E[phi'^2], CV[phi'], mean|Z|) under the mean-field induced law."""
    phi, dphi = make_phi(a, b)
    q = fixed_point_qz(g, phi)
    if not np.isfinite(q) or q <= 0:
        return None
    m1 = gauss(dphi, q)
    m2 = gauss(lambda z: dphi(z) ** 2, q)
    if m1 <= 0:
        return None
    var = max(m2 - m1 ** 2, 0.0)
    return dict(q=float(q), E=float(m2), CV=float(np.sqrt(var) / m1),
                mean_absZ=float(gauss(np.abs, q)))


SCALES2 = [0.05, 0.08, 0.12, 0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.2, 3.5, 6.0, 12.0, 30.0, 80.0]
SCALES3 = [0.05, 0.12, 0.3, 0.7, 1.5, 3.5, 12.0, 80.0]


def candidates():
    """Two-, three- and four-component mixtures over a wide scale grid.

    The scale range spans 0.05..80 -- from activations that saturate almost immediately
    to ones that are effectively linear over the whole state range.  No chi* is read.
    """
    out = []
    for b1, b2 in itertools.combinations(SCALES2, 2):
        for a1 in np.arange(0.05, 1.0, 0.05):
            s = stats([a1, 1.0 - a1], [b1, b2])
            if s:
                out.append(dict(a=[float(a1), float(1 - a1)], b=[b1, b2], **s))
    for b1, b2, b3 in itertools.combinations(SCALES3, 3):
        for a1 in np.arange(0.1, 0.95, 0.1):
            for a2 in np.arange(0.05, 1.0 - a1, 0.1):
                a = [float(a1), float(a2), float(1 - a1 - a2)]
                s = stats(a, [b1, b2, b3])
                if s:
                    out.append(dict(a=a, b=[b1, b2, b3], **s))
    for bs in itertools.combinations([0.05, 0.3, 1.5, 12.0, 80.0], 4):
        for a1 in (0.15, 0.3, 0.45):
            for a2 in (0.15, 0.3):
                for a3 in (0.15, 0.3):
                    a4 = 1.0 - a1 - a2 - a3
                    if a4 < 0.05:
                        continue
                    a = [a1, a2, a3, float(a4)]
                    s = stats(a, list(bs))
                    if s:
                        out.append(dict(a=a, b=list(bs), **s))
    return out


def reach(outdir):
    """Feasibility probe: what E-spread is attainable at ANY matched-CV band?

    This asks whether PREREG s.4's `E spread >= 0.05` is achievable in principle, or
    whether it was set above the reachable range.  It reads no chi*.
    """
    cands = candidates()
    Es = np.array([c["E"] for c in cands])
    CVs = np.array([c["CV"] for c in cands])
    print("=== W4 feasibility probe (reads no chi*) ===")
    print(f"    {len(cands)} mixtures, scales {min(SCALES2)}..{max(SCALES2)}, up to 4 components")
    print(f"    reachable E[phi'^2] {Es.min():.4f}..{Es.max():.4f}  "
          f"(total span {np.ptp(Es):.4f})")
    print(f"    reachable CV        {CVs.min():.4f}..{CVs.max():.4f}")
    print()
    print(f"    best E-spread inside a +-{100*TOL_CV_REL:.0f}% CV band, scanned over all bands:")
    best = (0.0, None)
    for centre in sorted(CVs):
        band = Es[(CVs >= centre * (1 - TOL_CV_REL)) & (CVs <= centre * (1 + TOL_CV_REL))]
        if len(band) >= MIN_MEMBERS and np.ptp(band) > best[0]:
            best = (float(np.ptp(band)), float(centre))
    print(f"      max achievable = {best[0]:.4f} at CV ~ {best[1]:.4f}"
          f"   (PREREG s.4 requires >= {MIN_E_SPREAD})")
    feasible = best[0] >= MIN_E_SPREAD
    print(f"      => Family II target is {'FEASIBLE' if feasible else 'INFEASIBLE'}"
          f" on this class")
    if not feasible:
        print()
        print("    WHY. At a fixed operating point g the induced law is self-consistent:")
        print("    q* = g E[phi(sqrt(q*) xi)^2].  A more saturating phi shrinks q*, which")
        print("    pushes the state back toward the origin where phi' ~ 1, and a flatter phi")
        print("    grows q*, which pushes it out to where phi' is small.  The fixed point")
        print("    ABSORBS the difference, pinning E[phi'^2] into a narrow band.  For")
        print("    reference the five natural activations span only 0.0419 in mean field")
        print("    and 0.0299 as measured -- both below the 0.05 the pre-registration asked")
        print("    for.  The threshold was set without a reachability check.")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "identifiability_reach.json")
    json.dump(dict(n_candidates=len(cands),
                   E_range=[float(Es.min()), float(Es.max())],
                   CV_range=[float(CVs.min()), float(CVs.max())],
                   best_E_spread_at_matched_CV=best[0], at_CV=best[1],
                   required=MIN_E_SPREAD, feasible=bool(feasible)),
              open(path, "w"), indent=1)
    print(f"\n  wrote {path}")
    return 0


def pick_matched(cands, key_match, key_spread, tol_rel, n=MIN_MEMBERS):
    """Best band in `key_match` (within tol) that maximises the range of `key_spread`."""
    best = None
    vals = sorted(c[key_match] for c in cands)
    for centre in vals:
        lo, hi = centre * (1 - tol_rel), centre * (1 + tol_rel)
        band = [c for c in cands if lo <= c[key_match] <= hi]
        if len(band) < n:
            continue
        band.sort(key=lambda c: c[key_spread])
        # even coverage across the spread axis
        idx = np.linspace(0, len(band) - 1, n).round().astype(int)
        sel = [band[i] for i in idx]
        rng = sel[-1][key_spread] - sel[0][key_spread]
        if best is None or rng > best[0]:
            best = (rng, centre, sel)
    return best


def design(outdir):
    print("=== W4 identifiability: constructing the two families ===")
    print(f"    operating point g = {G_OP} (sigma_s = 1.5, sigma_n = 1/(2 mu_max))")
    print("    design law: mean-field induced Z ~ N(0, q*), q* = g E[phi(sqrt(q*) xi)^2]")
    cands = candidates()
    print(f"    candidate mixtures evaluated: {len(cands)}")
    Es = np.array([c["E"] for c in cands])
    CVs = np.array([c["CV"] for c in cands])
    print(f"    reachable E[phi'^2] {Es.min():.4f}..{Es.max():.4f}   "
          f"CV {CVs.min():.4f}..{CVs.max():.4f}")
    print(f"    corr(E, CV) over the whole candidate pool = "
          f"{np.corrcoef(Es, CVs)[0,1]:+.3f}  (the confound, unbroken)")

    fails = []
    fam = {}

    print(f"\n  -- Family I: E[phi'^2] matched to +-{100*TOL_E_REL:.1f}%, CV spread")
    bestI = pick_matched(cands, "E", "CV", TOL_E_REL)
    if bestI is None:
        print("     NO BAND FOUND -> VOID under PREREG V1")
        fails.append(True)
    else:
        rng, centre, sel = bestI
        ok = rng >= MIN_CV_SPREAD
        fails.append(not ok)
        print(f"     E centred at {centre:.4f}; achieved CV spread {rng:.4f} "
              f"(required >= {MIN_CV_SPREAD})  {'OK' if ok else 'FAIL -> VOID (V1)'}")
        print(f"     {'#':>2}{'E':>9}{'CV':>9}{'q*':>9}{'mean|Z|':>9}  weights/scales")
        for i, c in enumerate(sel):
            print(f"     {i:>2}{c['E']:>9.4f}{c['CV']:>9.4f}{c['q']:>9.4f}"
                  f"{c['mean_absZ']:>9.4f}  a={np.round(c['a'],3).tolist()} "
                  f"b={c['b']}")
        fam["I"] = dict(matched="E", centre=centre, spread=rng, members=sel)

    print(f"\n  -- Family II: CV matched to +-{100*TOL_CV_REL:.0f}%, E[phi'^2] spread")
    bestII = pick_matched(cands, "CV", "E", TOL_CV_REL)
    if bestII is None:
        print("     NO BAND FOUND -> VOID under PREREG V1")
        fails.append(True)
    else:
        rng, centre, sel = bestII
        ok = rng >= MIN_E_SPREAD
        fails.append(not ok)
        print(f"     CV centred at {centre:.4f}; achieved E spread {rng:.4f} "
              f"(required >= {MIN_E_SPREAD})  {'OK' if ok else 'FAIL -> VOID (V1)'}")
        print(f"     {'#':>2}{'E':>9}{'CV':>9}{'q*':>9}{'mean|Z|':>9}  weights/scales")
        for i, c in enumerate(sel):
            print(f"     {i:>2}{c['E']:>9.4f}{c['CV']:>9.4f}{c['q']:>9.4f}"
                  f"{c['mean_absZ']:>9.4f}  a={np.round(c['a'],3).tolist()} "
                  f"b={c['b']}")
        fam["II"] = dict(matched="CV", centre=centre, spread=rng, members=sel)

    # PREREG V2: the union must actually be decorrelated.
    print(f"\n  -- PREREG V2: decorrelation over the union of both families")
    if len(fam) == 2:
        allm = fam["I"]["members"] + fam["II"]["members"]
        e = np.array([c["E"] for c in allm])
        cv = np.array([c["CV"] for c in allm])
        corr = float(np.corrcoef(e, cv)[0, 1])
        ok = abs(corr) <= VOID_CORR
        fails.append(not ok)
        print(f"     corr(E, CV) over {len(allm)} constructed activations = {corr:+.3f}"
              f"   (void if |corr| > {VOID_CORR})  {'OK' if ok else 'VOID (V2)'}")
        print(f"     for reference, the five natural activations of Table 5 sit at"
              f" corr = +0.983")
    else:
        corr = float("nan")
        print("     skipped -- a family is missing")

    print()
    if any(fails):
        print("  == DESIGN VERDICT: VOID or INCOMPLETE. Do not proceed to measurement. ==")
    else:
        print("  == DESIGN VERDICT: both families constructed and decorrelated. ==")
        print("     NEXT, and required before any claim (PREREG s.3):")
        print("       1. re-measure E[phi'^2] and CV at F = 6 from the MEASURED state law")
        print("          -- mean field is biased there (E low ~0.045, CV high ~0.06)")
        print("       2. re-check the V1/V2 gates on those F = 6 values")
        print("       3. measure chi* with 8 seed-groups + bootstrap CIs (E10 on the cluster)")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "identifiability_design.json")
    json.dump(dict(prereg="experiments/PREREG_identifiability.md",
                   g=G_OP, design_law="mean-field induced",
                   caveat="design targets are mean-field; verify at F=6 before claiming",
                   union_corr_E_CV=corr, void=bool(any(fails)),
                   families=fam), open(path, "w"), indent=1)
    print(f"\n  wrote {path}")
    return 1 if any(fails) else 0


def selftest():
    print("=== identifiability selftest ===")
    fails = []

    # The admissibility conditions Props 1-2 require.
    for a, b in [([1.0], [1.0]), ([0.3, 0.7], [0.2, 5.0]), ([0.2, 0.3, 0.5], [0.15, 1.0, 8.0])]:
        phi, dphi = make_phi(a, b)
        x = np.linspace(-40, 40, 4001)
        d0 = float(dphi(np.array([0.0]))[0])
        p0 = float(phi(np.array([0.0]))[0])
        odd = float(np.abs(phi(x) + phi(-x)).max())
        sup = float(np.abs(dphi(x)).max())
        ok = abs(d0 - 1) < 1e-12 and abs(p0) < 1e-15 and odd < 1e-12 and sup <= 1 + 1e-12
        fails.append(not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] a={a} b={b}: phi(0)={p0:.1e}, "
              f"phi'(0)={d0:.12f}, odd dev={odd:.1e}, sup|phi'|={sup:.12f}")

    # Single-component b=1 must reproduce plain tanh exactly.
    phi, dphi = make_phi([1.0], [1.0])
    x = np.linspace(-5, 5, 501)
    ok = float(np.abs(phi(x) - np.tanh(x)).max()) < 1e-14
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] a=[1], b=[1] reproduces tanh exactly")

    # And its mean-field stats must match the tanh row computed independently.
    s = stats([1.0], [1.0])
    ok = abs(s["E"] - 0.4692) < 5e-4 and abs(s["CV"] - 0.5085) < 5e-4
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] tanh mean-field stats: E={s['E']:.4f} "
          f"(exp 0.4692), CV={s['CV']:.4f} (exp 0.5085)")

    # The confound we are trying to break must actually be present in the naturals.
    from induced_boundary import ACTIVATIONS
    E, C = [], []
    for name, (p, dp) in ACTIVATIONS.items():
        if name == "identity":
            continue
        q = fixed_point_qz(G_OP, p)
        m1 = gauss(dp, q)
        m2 = gauss(lambda z: dp(z) ** 2, q)
        E.append(m2)
        C.append(np.sqrt(max(m2 - m1 ** 2, 0)) / m1)
    corr = float(np.corrcoef(E, C)[0, 1])
    ok = corr > 0.9
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] the five natural activations ARE confounded: "
          f"corr(E, CV) = {corr:+.3f}")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--design", action="store_true")
    ap.add_argument("--reach", action="store_true",
                    help="feasibility probe for the PREREG s.4 spread targets")
    ap.add_argument("--out", default=os.path.join(_ROOT, "w4_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.reach:
        rc |= reach(a.out)
    if a.design:
        rc |= design(a.out)
    if not (a.selftest or a.design or a.reach):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
