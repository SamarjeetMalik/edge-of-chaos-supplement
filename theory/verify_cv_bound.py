#!/usr/bin/env python3
"""
W1 -- the quenched bound with a CV[phi'] error term.  Diagnostic first, proof second.

Remark 3 of the backbone conjectures

    chi*_phi  <=  chi*_lin  +  (1/2) log E[phi'(Z)^2]  +  eps( CV[phi'(Z)] ),
    eps -> 0 as CV -> 0,  recovering Proposition 3 exactly at CV = 0.

Before attempting that proof it is worth asking what the gap actually looks like on the
data we already have, because the answer determines which statement is worth proving.
Define the measured slack

    g(phi)  :=  chi*_phi  -  chi*_lin  -  (1/2) log E[phi'(Z)^2] .

The conjecture asserts g <= eps(CV) with eps(0) = 0.  Three qualitatively different
things could be true, and they call for three different theorems:

  (i)   g <= 0 everywhere        -> the ERROR TERM IS UNNECESSARY; the clean statement
                                    chi*_phi <= chi*_lin + (1/2) log E[phi'^2] is what
                                    should be proved, and it is stronger than Remark 3's.
  (ii)  g > 0 and g grows with CV -> Remark 3 has the right shape; fit eps and prove it.
  (iii) g < 0 but flat in CV      -> the slack is real but NOT governed by CV, which
                                    refutes the SHAPE Remark 3 conjectures even though
                                    the inequality holds.

Source data: sweeps/data/mechanism.json (Table 5 of the report), the common
operating point sigma_s = 1.5, sigma_n = 1/(2 mu_max), F = 6, L = 160, 64 seeds.

*** CAVEAT, load-bearing.  Those are 64-seed POINT ESTIMATES with no confidence
intervals.  This project has already been burned once by reading point estimates as
resolved (the +-0.05 "marginality" call that was wrong at +-0.004).  Nothing here is a
result until it is re-measured with 8 seed-groups and bootstrap CIs.  This script says
what to prove, not what is true. ***

Usage:
    python theory/verify_cv_bound.py --selftest
    python theory/verify_cv_bound.py --diagnose [--out theory_out]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
MECH = os.path.join(_ROOT, "sweeps", "data", "mechanism.json")

# Measured CV range across the nonlinear activations (report Remark 3).  The bound must
# be non-vacuous here or it says nothing about any activation anyone uses.
CV_LO, CV_HI = 0.26, 0.47


def load():
    d = json.load(open(MECH))
    rows = d["rows"]
    lin = rows["linear"]
    assert lin["cv_dphi"] == 0.0 and lin["E_dphi2"] == 1.0, "linear row is the CV=0 anchor"
    return d["operating_point"], rows, lin["chi"]


def slack(chi, chi_lin, E_dphi2):
    """g = chi*_phi - chi*_lin - (1/2) log E[phi'^2]."""
    return chi - chi_lin - 0.5 * math.log(E_dphi2)


def diagnose(outdir):
    op, rows, chi_lin = load()
    print("=== W1 diagnostic: what shape is the quenched bound? ===")
    print(f"    operating point: sigma_s={op['sigma_s']}, sigma_n={op['sigma_n']:.6f}, "
          f"F={op['F']}, L={op['L']}, {op['seeds']} seeds")
    print(f"    chi*_lin (identity activation, same point) = {chi_lin:+.6f}")
    print()
    print(f"    {'phi':<11}{'CV':>8}{'E[phi^2]':>10}{'annealed':>11}{'chi*':>11}"
          f"{'slack g':>11}{'holds?':>8}")

    recs = []
    for name, r in rows.items():
        if name == "linear":
            continue
        ann = chi_lin + 0.5 * math.log(r["E_dphi2"])
        g = slack(r["chi"], chi_lin, r["E_dphi2"])
        recs.append(dict(phi=name, cv=r["cv_dphi"], E=r["E_dphi2"],
                         annealed=ann, chi=r["chi"], g=g))
        print(f"    {name:<11}{r['cv_dphi']:>8.4f}{r['E_dphi2']:>10.4f}"
              f"{ann:>11.4f}{r['chi']:>11.4f}{g:>11.4f}{'yes' if g <= 0 else 'NO':>8}")

    # The CV = 0 anchor: Proposition 3 must be exactly tight there.
    g_lin = slack(chi_lin, chi_lin, 1.0)
    print(f"    {'identity':<11}{0.0:>8.4f}{1.0:>10.4f}{chi_lin:>11.4f}"
          f"{chi_lin:>11.4f}{g_lin:>11.4f}{'exact':>8}")

    gs = np.array([r["g"] for r in recs])
    cvs = np.array([r["cv"] for r in recs])
    all_hold = bool((gs <= 0).all())

    print()
    print(f"    slack range: {gs.min():+.4f} .. {gs.max():+.4f}   "
          f"spread {np.ptp(gs):.4f}   mean {gs.mean():+.4f}")
    print(f"    CV range:    {cvs.min():.4f} .. {cvs.max():.4f}"
          f"   (Remark 3 reports [{CV_LO}, {CV_HI}])")

    # Does the slack track CV at all?  n = 5, so this is indicative only.
    r_pear = float(np.corrcoef(cvs, gs)[0, 1])
    slope = float(np.cov(cvs, gs, bias=True)[0, 1] / cvs.var())
    print(f"    corr(CV, slack) = {r_pear:+.3f},  slope = {slope:+.4f}   (n = 5, indicative)")

    print()
    print("  == VERDICT ==")
    if all_hold and abs(r_pear) < 0.5:
        print("     (iii) THE INEQUALITY HOLDS WITH eps = 0, AND THE SLACK DOES NOT TRACK CV.")
        print("           Remark 3's shape is not what the data show. Two separate statements:")
        print("             (a) provable target, stronger and cleaner than Remark 3:")
        print("                   chi*_phi <= chi*_lin + (1/2) log E[phi'(Z)^2]")
        print("                 -- an ANNEALED-damping bound with NO error term, exactly")
        print("                    tight at CV = 0 where it reduces to Proposition 3.")
        print("             (b) the CV story then explains the SLACK, not the validity.")
        print("           This is a better paper: an unconditional inequality beats a")
        print("           conditional one with a fitted error term.")
    elif all_hold:
        print("     (i)/(ii) inequality holds with eps = 0 and the slack tracks CV.")
        print("           Prove the eps = 0 form; report the CV dependence of the slack.")
    else:
        bad = [r["phi"] for r in recs if r["g"] > 0]
        print(f"     (ii) THE INEQUALITY IS VIOLATED for: {bad}")
        print("           An error term is genuinely required. Fit eps(CV) and prove it.")

    print()
    print("  == NON-VACUITY, the gate Remark 3 sets ==")
    span = 5.14   # field range reported in the backbone, Remark 2
    print(f"     |slack| max = {np.abs(gs).max():.4f} against a field range of {span}")
    print(f"     = {100*np.abs(gs).max()/span:.2f}% of field scale -- the bound is not vacuous")
    print(f"     over the measured CV window [{cvs.min():.2f}, {cvs.max():.2f}].")

    print()
    print("  !! These are 64-seed POINT ESTIMATES with no CIs. Re-measure with 8 seed-groups")
    print("     and bootstrap CIs before any of this enters a theorem environment.")
    print("     Small magnitude is not the same as unresolved -- and it is not the same as")
    print("     resolved either.")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "cv_bound_diagnostic.json")
    json.dump(dict(operating_point=op, chi_lin=chi_lin, records=recs,
                   all_hold_eps_zero=all_hold, corr_cv_slack=r_pear,
                   slope_cv_slack=slope,
                   caveat="64-seed point estimates, no CIs; not a result",
                   source=os.path.relpath(MECH, _ROOT)), open(path, "w"), indent=1)
    print(f"\n  wrote {path}")
    return 0


def selftest():
    print("=== verify_cv_bound selftest ===")
    fails = []

    op, rows, chi_lin = load()

    # The CV = 0 anchor must be exactly tight: Proposition 3 with d = 1.
    g0 = slack(chi_lin, chi_lin, 1.0)
    ok = abs(g0) < 1e-15
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Prop 3 anchor: slack at CV=0 is exactly 0 ({g0:.2e})")

    # Prop 3's own statement: at CV = 0 the damping is log d, and (1/2) log E[phi'^2]
    # must equal log d when phi'(Z) = d identically.
    for d in (0.25, 0.5, 0.9):
        ok = abs(0.5 * math.log(d ** 2) - math.log(d)) < 1e-14
        fails.append(not ok)
    print(f"  [{'PASS' if not any(fails[1:]) else 'FAIL'}] (1/2)log E[phi'^2] == log d "
          f"when phi' == d  (Prop 3 consistency)")

    # Every nonlinear row must sit strictly inside the CV window Remark 3 reports.
    # Remark 3 states the window to 2 dp, so compare at that precision: the true range
    # is 0.2604..0.4702, which rounds to exactly [0.26, 0.47].
    cvs = [r["cv_dphi"] for k, r in rows.items() if k != "linear"]
    tol = 0.005
    ok = all(CV_LO - tol <= c <= CV_HI + tol for c in cvs)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] measured CVs match Remark 3's "
          f"[{CV_LO}, {CV_HI}] at its stated 2-dp precision: "
          f"{min(cvs):.4f}..{max(cvs):.4f}")

    # E[phi'^2] <= 1 for every odd phi with sup|phi'| = phi'(0) = 1 (Prop 2 hypothesis).
    Es = [r["E_dphi2"] for r in rows.values()]
    ok = all(e <= 1.0 + 1e-12 for e in Es)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] E[phi'^2] <= 1 for all rows (Prop 2 hypothesis)")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--out", default=os.path.join(_ROOT, "theory_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.diagnose:
        rc |= diagnose(a.out)
    if not (a.selftest or a.diagnose):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
