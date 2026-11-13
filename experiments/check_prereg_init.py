#!/usr/bin/env python3
r"""Evaluate PREREG_init.md's void conditions against the executed grid.

The pre-registration fixes three void conditions and names RESULT_init.md as the
destination. That file was never written, so V1 and V2 were never evaluated on the
data. This script evaluates them, and checks the one other thing the prereg implies
but nobody checked: whether the standalone primary run agrees with the full grid on
the cell they share.

V1: "If the majority-class floor is not reproduced on a dataset (i.e. the default-init
    baseline trains above it at L = 8 with 150 epochs), that dataset's primary cell is
    void and must be re-sited at a greater depth, with the re-siting reported."
V2: "If any arm's initialization scale produces NaN/Inf activations, that arm is
    reported as numerically infeasible at that depth, not as a null."

Bootstrap matches e11_init.py's: 10,000 resamples over the values in the cell.

Usage:  python experiments/check_prereg_init.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIMARY = ("MUTAG", "gin", 8)          # e11_init.PRIMARY
N_BOOT = 10000


def ci(vals, seed=0):
    v = np.asarray(vals, float)
    if v.size < 2:
        return float(v.mean()) if v.size else np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(N_BOOT, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load(merge):
    rows = []
    for f in sorted(os.listdir(merge)):
        if f.endswith(".jsonl"):
            for line in open(os.path.join(merge, f)):
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main():
    rows = load(os.path.join(_ROOT, "e11_merge"))
    keys = {(r["dataset"], r["arch"], r["L"], r["arm"], r["seed"]) for r in rows}
    print(f"{len(rows)} rows, {len(keys)} unique (dataset, arch, L, arm, seed) keys, "
          f"{len(rows) - len(keys)} collisions")

    # ---- V2 -------------------------------------------------------------
    infeasible = [r for r in rows if r.get("infeasible")]
    print(f"\nV2  numerically infeasible rows: {len(infeasible)} of {len(rows)}"
          f"  -> {'SATISFIED' if not infeasible else 'FIRED'}")

    # ---- V1 -------------------------------------------------------------
    # "the default-init baseline trains above [the floor] at L = 8"
    base = defaultdict(list)
    for r in rows:
        if r["arm"] == "kaiming" and r["L"] == 8 and np.isfinite(r.get("acc", np.nan)):
            base[(r["dataset"], r["arch"])].append(r["acc"] - r["floor"])
    print(f"\nV1  default init at L=8, outcome = acc - majority-class floor")
    print(f"    {'dataset':<14}{'arch':<6}{'n':>4}{'mean':>9}{'95% CI':>22}  above floor?")
    fired = []
    for k in sorted(base):
        m, lo, hi = ci(base[k])
        above = lo > 0
        if above:
            fired.append(k)
        star = " <-- PRIMARY CELL" if (k[0], k[1], 8) == PRIMARY else ""
        print(f"    {k[0]:<14}{k[1]:<6}{len(base[k]):>4}{m:>+9.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]  {'YES' if above else 'no'}{star}")
    print(f"\n    V1 fires on {len(fired)} of {len(base)} (dataset, arch) cells"
          f"  -> {'FIRED' if fired else 'SATISFIED'}")
    prim_fired = (PRIMARY[0], PRIMARY[1]) in fired
    print(f"    the pre-registered primary cell {PRIMARY} "
          f"{'IS' if prim_fired else 'is NOT'} among them")

    # ---- primary run vs grid, on the cell they share ---------------------
    p = os.path.join(_ROOT, "e11_out", "e11_primary.json")
    print("\nprimary run vs full grid, on the cell they share")
    if not os.path.exists(p):
        print("    e11_out/e11_primary.json absent -- skipping")
    else:
        prim = json.load(open(p))
        # rows carry an `accs` array aligned to the top-level `seeds` list, not
        # per-seed records. Reading it as per-seed records silently yields an
        # empty join, which looks like agreement.
        pseeds = prim["seeds"]
        pmap = {}
        for r in prim["rows"]:
            for s, a in zip(pseeds, r["accs"]):
                pmap[(r["arm"], s)] = float(a)
        print(f"    primary: {len(prim['rows'])} arms x {len(pseeds)} seeds, "
              f"floor {prim['floor']:.6f}")
        gmap = {(r["arm"], r["seed"]): float(r["acc"]) for r in rows
                if (r["dataset"], r["arch"], r["L"]) == PRIMARY}
        shared = sorted(set(pmap) & set(gmap))
        diff = [k for k in shared if abs(pmap[k] - gmap[k]) > 1e-9]
        print(f"    {len(shared)} shared (arm, seed) pairs, {len(diff)} differ")
        for k in diff[:5]:
            print(f"      {k[0]:<16} seed {k[1]:<4} primary {pmap[k]:.6f}  "
                  f"grid {gmap[k]:.6f}")
        if diff:
            print(f"    (showing {min(5, len(diff))} of {len(diff)}); "
                  f"e11_primary.json mtime "
                  f"{__import__('datetime').date.fromtimestamp(os.path.getmtime(p))}")
        # The disagreement decides V1: the two sources give different answers
        # for the same pre-registered cell.
        pk = [pmap[k] - prim["floor"] for k in pmap if k[0] == "kaiming"]
        gk = [gmap[k] - 0.6648936170212766 for k in gmap if k[0] == "kaiming"]
        for lab, v in (("primary run", pk), ("full grid ", gk)):
            m, lo, hi = ci(v)
            print(f"    V1 on {lab}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
                  f"-> {'FIRES' if lo > 0 else 'does not fire'}")

    # ---- the secondary diagnostics the prereg fixed ----------------------
    sig = {tuple(sorted(r.keys())) for r in rows}
    print(f"\nrecorded field signatures: {len(sig)}")
    for s in sig:
        print("   ", s)
    for want in ("effective_rank", "dirichlet_energy"):
        present = any(want in r for r in rows)
        print(f"    {want:<18} {'present' if present else 'NEVER RECORDED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
