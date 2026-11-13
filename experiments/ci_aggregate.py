#!/usr/bin/env python3
"""
ci_aggregate.py -- aggregate the across-seed tracking CIs from ci_w*.jsonl.

Reads the worker jsonl files (seed x dataset x arch -> {rhos}), and for each
(dataset, arch) reports the spectral |rho| as mean +/- 95% bootstrap CI over the
8 seeds. Prints a table for Table 3 (GIN) and Table 4 (spectral x arch).

    python ci_aggregate.py [dir]   # dir holding ci_w*.jsonl (default: cwd)
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def boot_ci(vals, n=10000, ci=95, seed=0):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    b = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    lo, hi = np.percentile(b, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(v.mean()), (float(lo), float(hi))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    rows = []
    for f in glob.glob(os.path.join(d, "ci_w*.jsonl")):
        for ln in open(f):
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    print(f"{len(rows)} runs")
    # spectral |rho| grouped by (dataset, arch)
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["arch"])].append(abs(r["rhos"]["spectral"]))
    DS = ["MUTAG", "PROTEINS", "NCI1", "ENZYMES", "PTC_MR", "IMDB-MULTI", "IMDB-BINARY"]
    print("\n=== spectral |rho| mean [95% CI] (n seeds) ===")
    print(f"{'dataset':12s} {'GIN':>22} {'GCN':>22} {'SAGE':>22}")
    for ds in DS:
        cells = []
        for a in ("gin", "gcn", "sage"):
            v = g.get((ds, a), [])
            m, (lo, hi) = boot_ci(v)
            cells.append(f"{m:.3f} [{lo:.2f},{hi:.2f}] ({len(v)})")
        print(f"{ds:12s} " + " ".join(f"{c:>22}" for c in cells))
    # also all four distances for GIN (Table 3)
    print("\n=== GIN, all distances, mean [95% CI] ===")
    gg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arch"] == "gin":
            for k, val in r["rhos"].items():
                gg[r["dataset"]][k].append(abs(val))
    for ds in DS:
        parts = []
        for k in ("spectral", "heat", "WL", "effres"):
            v = gg[ds].get(k, [])
            m, (lo, hi) = boot_ci(v)
            parts.append(f"{k}={m:.3f}[{lo:.2f},{hi:.2f}]")
        print(f"  {ds:12s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
