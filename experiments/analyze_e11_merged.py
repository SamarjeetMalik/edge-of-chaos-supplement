#!/usr/bin/env python3
r"""W7 / E11 grid with the Epping arm merged in.

The five original arms are NOT re-run; the 3840 existing results merge with the
672 new Epping cells on (dataset, arch, L, arm, seed).

An earlier version of this docstring justified that by calling the existing
results "deterministic" because run_cell seeds per cell (torch.manual_seed(seed);
np.random.seed(seed)). THAT CLAIM IS FALSE and is retracted here: e11_out/
e11_primary.json is an earlier run of the pre-registered primary cell, and 14 of
the 40 (arm, seed) pairs it shares with the grid have different accuracies
(kaiming seed 21: 0.335106 there against 0.664894 here). Per-cell seeding fixes
the initial weights, not the arithmetic downstream of them. See RESULT_init.md.

What actually licenses the merge, and is checkable:
  - both shards ran the same _job worker path with torch.set_num_threads(1)
    (e11_init.py:320), so neither is a different code path;
  - the union is 4512 rows carrying 4512 distinct (dataset, arch, L, arm, seed)
    keys -- ZERO collisions, so no cell is silently overwritten by the other
    shard and no reported mean averages two different runs of one cell.
The second point is the one that matters, and check_prereg_init.py re-asserts it.

DENOMINATORS DIFFER AND ARE REPORTED SEPARATELY. Epping covers 7 of 8 datasets
(84 of 96 cells): eq. (20) diagonalises an N^2 x N^2 operator, and DD has no
graph with N <= 20. Any comparison involving epping is therefore computed on the
COMMON cells only -- comparing an 84-cell mean against a 96-cell mean would be a
different-population comparison dressed up as a difference.

Method, unchanged from the original analysis:
  * outcome = accuracy - majority-class floor
  * an arm ESCAPES a cell iff the 95% bootstrap CI on (acc - floor) excludes 0
  * arm-vs-arm is PAIRED across matched (dataset, arch, L) cells, bootstrapped
    over cells, 10,000 resamples at a fixed RNG.

Usage:  python experiments/analyze_e11_merged.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
MERGE = os.path.join(_ROOT, "e11_merge")
ARMS = ["kaiming", "c_lin", "measured", "dezoort_hanin", "residual", "epping"]


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan"),
                float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load():
    rows, seen = [], set()
    for f in sorted(os.listdir(MERGE)):
        if not f.endswith(".jsonl"):
            continue
        n = 0
        for line in open(os.path.join(MERGE, f)):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["dataset"], r["arch"], r["L"], r["arm"], r["seed"])
            if key in seen:                      # never double-count a cell
                continue
            seen.add(key)
            rows.append(r)
            n += 1
        print(f"  {f:<24} {n:>5} rows")
    return rows


def main():
    print("=== merging E11 shards ===")
    rows = load()
    print(f"  {'TOTAL':<24} {len(rows):>5} rows")

    floors = {}
    for f in sorted(os.listdir(MERGE)):
        # Only shards have summaries. Without this filter a non-shard file such as
        # by_arch_symmetry.json maps to itself and is read as a summary (KeyError).
        if not f.endswith(".jsonl"):
            continue
        p = os.path.join(MERGE, f.replace(".jsonl", "_summary.json"))
        if os.path.exists(p):
            floors.update({k: v["floor"] for k, v in
                           json.load(open(p))["meta"].items()})
    if not floors:                                # fall back to the recorded field
        for r in rows:
            if "floor" in r:
                floors[r["dataset"]] = r["floor"]

    # per (cell, arm): mean accuracy over seeds, and the escape test
    by, by_seed = defaultdict(list), defaultdict(list)
    for r in rows:
        if np.isfinite(r.get("acc", float("nan"))):
            by[(r["dataset"], r["arch"], r["L"], r["arm"])].append(r["acc"])
            by_seed[(r["dataset"], r["arch"], r["L"], r["arm"])].append((r["seed"], r["acc"]))

    print("\n=== coverage ===")
    print(f"  {'arm':<16}{'cells':>7}{'seeds/cell':>12}")
    for a in ARMS:
        sub = {k: v for k, v in by.items() if k[3] == a}
        if sub:
            ns = [len(v) for v in sub.values()]
            print(f"  {a:<16}{len(sub):>7}{np.mean(ns):>12.1f}")
    ds_by_arm = {a: {k[0] for k in by if k[3] == a} for a in ARMS}
    missing = ds_by_arm["kaiming"] - ds_by_arm.get("epping", set())
    if missing:
        print(f"  epping missing datasets: {', '.join(sorted(missing))} "
              f"(eq. 20 needs N <= 20)")

    cellmean = {k: float(np.mean(v)) for k, v in by.items()}

    print("\n=== paired vs Kaiming (each arm on the cells it shares with kaiming) ===")
    print(f"  {'arm':<16}{'cells':>7}{'mean diff':>12}{'95% CI':>26}")
    for a in ARMS[1:]:
        d = [cellmean[(ds, ar, L, a)] - cellmean[(ds, ar, L, "kaiming")]
             for (ds, ar, L, arm) in cellmean if arm == a
             and (ds, ar, L, "kaiming") in cellmean]
        if not d:
            continue
        m, lo, hi = boot(d)
        star = "  resolved" if (lo > 0 or hi < 0) else ""
        print(f"  {a:<16}{len(d):>7}{m:>+12.4f}   [{lo:+.4f}, {hi:+.4f}]{star}")

    print("\n=== THE W7 QUESTION: does the corrected boundary beat the uncorrected? ===")
    for a, b in (("measured", "c_lin"), ("measured", "dezoort_hanin"),
                 ("measured", "epping"), ("epping", "c_lin")):
        d = [cellmean[(ds, ar, L, a)] - cellmean[(ds, ar, L, b)]
             for (ds, ar, L, arm) in cellmean if arm == a
             and (ds, ar, L, b) in cellmean]
        if not d:
            continue
        m, lo, hi = boot(d)
        verdict = "RESOLVED" if (lo > 0 or hi < 0) else "not distinguishable"
        print(f"  {a:<14} - {b:<14} {len(d):>4} cells  {m:>+8.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]  {verdict}")

    # The panel above puts each arm on its OWN denominator, which makes the arms
    # non-comparable to each other: epping's +0.0084 is over 84 cells while
    # measured's +0.0114 is over 96. Restricting every arm to epping's 84 cells
    # is what makes "which arm is best" a fair question -- and it is what
    # reconciles measured-vs-kaiming being larger while measured-minus-epping is
    # negative.
    common = {(ds, ar, L) for (ds, ar, L, a) in cellmean if a == "epping"}
    print(f"\n=== same panel, ALL arms restricted to epping's {len(common)} cells ===")
    print(f"  {'arm':<16}{'cells':>7}{'mean diff':>12}{'95% CI':>26}")
    for a in ARMS[1:]:
        # sorted(): `common` is a set, its order follows the interpreter's hash seed,
        # and the bootstrap resamples cells by position, so without the sort the
        # interval ends moved in the fourth decimal between invocations
        # (fixed 2026-11-11; no verdict changed over 20 hash seeds).
        d = [cellmean[(ds, ar, L, a)] - cellmean[(ds, ar, L, "kaiming")]
             for (ds, ar, L) in sorted(common)
             if (ds, ar, L, a) in cellmean and (ds, ar, L, "kaiming") in cellmean]
        if not d:
            continue
        m, lo, hi = boot(d)
        star = "  resolved" if (lo > 0 or hi < 0) else ""
        print(f"  {a:<16}{len(d):>7}{m:>+12.4f}   [{lo:+.4f}, {hi:+.4f}]{star}")

    print("\n=== escape counts (CI on acc - floor excludes 0) ===")
    print(f"  {'arm':<16}{'cells':>7}{'escaping':>10}{'mean escape':>14}")
    esc_by_arm, esc = {}, {}
    for a in ARMS:
        sub = {k: v for k, v in by.items() if k[3] == a}
        if not sub:
            continue
        n_esc, means = 0, []
        for k, v in sub.items():
            e = np.array(v) - floors.get(k[0], 0.0)
            m, lo, hi = boot(e)
            means.append(m)
            esc[k] = bool(lo > 0)
            if lo > 0:
                n_esc += 1
        esc_by_arm[a] = n_esc
        print(f"  {a:<16}{len(sub):>7}{n_esc:>10}{np.mean(means):>14.4f}")

    # POST HOC (added 2026-11-11, after every result above was known; not registered).
    # A cell can separate the arms only if some arm escapes the floor and some arm does
    # not. The other cells add zeros to every paired contrast, so the all-cell contrasts
    # are diluted. Restricting to the informative cells selects cells on the outcome:
    # read the intervals as descriptive.
    def informative(esc_map):
        out = set()
        for c in {k[:3] for k in esc_map}:
            v = [esc_map[c + (a,)] for a in ARMS if c + (a,) in esc_map]
            if len(v) >= 2 and any(v) and not all(v):
                out.add(c)
        return out

    def panel(info):
        for a, b in (("measured", "c_lin"), ("measured", "dezoort_hanin"),
                     ("measured", "epping"), ("epping", "c_lin"), ("c_lin", "kaiming"),
                     ("measured", "kaiming"), ("dezoort_hanin", "kaiming"),
                     ("residual", "kaiming"), ("epping", "kaiming")):
            d = [cellmean[(ds, ar, L, arm)] - cellmean[(ds, ar, L, b)]
                 for (ds, ar, L, arm) in cellmean if arm == a
                 and (ds, ar, L) in info and (ds, ar, L, b) in cellmean]
            m, lo, hi = boot(d)
            star = "  excludes 0" if (lo > 0 or hi < 0) else ""
            print(f"  {a:<14} - {b:<14} {len(d):>4} cells  {m:>+8.4f}  "
                  f"[{lo:+.4f}, {hi:+.4f}]{star}")

    info = informative(esc)
    n_cells = len({k[:3] for k in esc})
    print(f"\n=== POST HOC: the {len(info)} informative cells of {n_cells} "
          f"({n_cells - len(info)} cannot separate the arms) ===")
    panel(info)

    # The escape test bootstraps 8 seeds by position, so a borderline cell can change
    # side with the order of its rows. Same rows, seeds sorted within each cell:
    esc_sorted = {}
    for k, sv in by_seed.items():
        e = np.array([acc for _, acc in sorted(sv)]) - floors.get(k[0], 0.0)
        esc_sorted[k] = bool(boot(e)[1] > 0)
    info_sorted = informative(esc_sorted)
    print(f"\n=== POST HOC, sensitivity: seeds sorted within each cell -> "
          f"{len(info_sorted)} informative cells ===")
    print("  cells that change side:",
          sorted(info ^ info_sorted) if info != info_sorted else "none")
    panel(info_sorted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
