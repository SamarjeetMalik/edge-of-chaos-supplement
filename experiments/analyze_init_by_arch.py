#!/usr/bin/env python3
r"""R17: does the initialization null hold inside AND outside the theory's scope?

Proposition 1 assumes a SYMMETRIC propagation operator. Of the three architectures
in the 4512-run grid:

    gin   = I + A                        symmetric
    gcn   = D^-1/2 (A+I) D^-1/2          symmetric
    sage  = I + D^-1 A                   NOT symmetric

so a third of the grid sits outside the hypothesis of the theory whose
prescription it tests. The paper has never said so. Splitting the null by
architecture turns that from an undisclosed gap into a measurement: if the null
holds on both sides, the result is robust to the scope mismatch; if `sage`
differs, the symmetry hypothesis reaches into training too.

Method is the paper's own, so the numbers are comparable: outcome = accuracy
minus the dataset's majority-class rate, contrasts paired within matched
(dataset, arch, depth) cells, 10,000-resample bootstrap over cells.

Usage:  python experiments/analyze_init_by_arch.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

SYMMETRIC = {"gin": True, "gcn": True, "sage": False}
OPERATOR = {"gin": "I + A", "gcn": "D^-1/2 (A+I) D^-1/2", "sage": "I + D^-1 A"}
ARMS = ["c_lin", "measured", "dezoort_hanin", "residual", "epping"]


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else np.nan, np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    merge = os.path.join(_ROOT, "e11_merge")
    rows, seen = [], set()
    for f in sorted(os.listdir(merge)):
        if not f.endswith(".jsonl"):
            continue
        for line in open(os.path.join(merge, f)):
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["dataset"], r["arch"], r["L"], r["arm"], r["seed"])
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)

    by = defaultdict(list)
    for r in rows:
        if np.isfinite(r.get("acc", np.nan)):
            by[(r["dataset"], r["arch"], r["L"], r["arm"])].append(r["acc"])
    cm = {k: float(np.mean(v)) for k, v in by.items()}
    archs = sorted({k[1] for k in cm})
    print(f"{len(rows)} runs, architectures {archs}")
    for a in archs:
        print(f"  {a:<6} {OPERATOR[a]:<24} "
              f"{'symmetric' if SYMMETRIC[a] else 'NOT symmetric'}")

    def contrast(arm, ref, archs_keep):
        d = [cm[(ds, ar, L, arm)] - cm[(ds, ar, L, ref)]
             for (ds, ar, L, a2) in cm
             if a2 == arm and ar in archs_keep and (ds, ar, L, ref) in cm]
        return boot(d), len(d)

    sym = {a for a in archs if SYMMETRIC[a]}
    asym = {a for a in archs if not SYMMETRIC[a]}

    print("\n=== THE W7 QUESTION, split by whether the operator is symmetric ===")
    print("    measured - c_lin: does the corrected boundary beat the uncorrected one?")
    print(f"  {'subset':<28}{'cells':>7}{'mean diff':>12}{'95% CI':>24}  verdict")
    for label, keep in (("all three architectures", set(archs)),
                        ("symmetric only (gin, gcn)", sym),
                        ("NON-symmetric only (sage)", asym)):
        (m, lo, hi), n = contrast("measured", "c_lin", keep)
        v = "RESOLVED" if (lo > 0 or hi < 0) else "not distinguishable"
        print(f"  {label:<28}{n:>7}{m:>+12.4f}   [{lo:+.4f}, {hi:+.4f}]  {v}")

    print("\n=== every arm vs Kaiming, by symmetry of the operator ===")
    print(f"  {'arm':<16}{'symmetric (gin,gcn)':>30}{'non-symmetric (sage)':>30}")
    for arm in ARMS:
        (m1, l1, h1), n1 = contrast(arm, "kaiming", sym)
        (m2, l2, h2), n2 = contrast(arm, "kaiming", asym)
        s1 = f"{m1:+.4f} [{l1:+.4f},{h1:+.4f}]" if np.isfinite(m1) else "--"
        s2 = f"{m2:+.4f} [{l2:+.4f},{h2:+.4f}]" if np.isfinite(m2) else "--"
        star1 = "*" if np.isfinite(l1) and (l1 > 0 or h1 < 0) else " "
        star2 = "*" if np.isfinite(l2) and (l2 > 0 or h2 < 0) else " "
        print(f"  {arm:<16}{s1:>29}{star1}{s2:>29}{star2}")
    print("  (* = interval excludes zero)")

    print("\n=== does the null itself differ across the scope boundary? ===")
    (ms, ls, hs), ns = contrast("measured", "c_lin", sym)
    (ma, la, ha), na = contrast("measured", "c_lin", asym)
    overlap = not (hs < la or ha < ls)
    print(f"  symmetric      {ms:+.4f} [{ls:+.4f}, {hs:+.4f}]  n={ns}")
    print(f"  non-symmetric  {ma:+.4f} [{la:+.4f}, {ha:+.4f}]  n={na}")
    print(f"  intervals {'OVERLAP' if overlap else 'are DISJOINT'}")
    print()
    if overlap:
        print("  => The null is the same on both sides of the theory's scope boundary.")
        print("     The scope mismatch does not drive the result; it is a robustness")
        print("     statement, and the paper should say so rather than leave it unsaid.")
    else:
        print("  => The null DIFFERS across the scope boundary. That is evidence the")
        print("     symmetry hypothesis reaches into training, and must be reported as")
        print("     a finding rather than a caveat.")

    out = os.path.join(_ROOT, "e11_merge", "by_arch_symmetry.json")
    json.dump(dict(symmetric=sorted(sym), non_symmetric=sorted(asym),
                   measured_minus_clin_symmetric=[ms, ls, hs, ns],
                   measured_minus_clin_nonsymmetric=[ma, la, ha, na],
                   intervals_overlap=bool(overlap)), open(out, "w"), indent=1)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
