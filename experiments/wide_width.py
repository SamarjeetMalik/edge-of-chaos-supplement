#!/usr/bin/env python3
"""Does the displacement persist at larger widths?

Reads e1_out/e1_width.json (L = 160, S = 8) and measures displacement over the finite-width-corrected ray boundary
sqrt((1 + 0.5632/F)^2 - 1/4). For each width F in {48, 128, 256} and activation it reports the mean displacement
with a 10,000-resample bootstrap CI over graphs, on all 24 graphs and on the 10 TU benchmark graphs, and counts the
graphs whose own seed-group CI on the crossing lies entirely above the boundary.

Usage:  python experiments/wide_width.py   -> iclr_out/wide_width.json
"""
import json, math, os, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TU = re.compile(r"^(DD|ENZYMES|IMDB|PROTEINS|MUTAG|NCI|PTC)")


import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import finite_width as FWL  # noqa: E402


def fw(F):
    return FWL.ray_boundary(F)   # exact finite-width linear boundary (Theorem 1)


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    d = json.load(open(os.path.join(ROOT, "e1_out", "e1_width.json")))
    graphs = sorted({r["graph"] for r in d["rows"]})
    subsets = {"all": graphs, "tu": [g for g in graphs if TU.match(g)]}
    out = {"source": "e1_out/e1_width.json", "L": d["L"], "S": d["S"], "subsets": subsets, "cells": []}
    for F in (48, 128, 256):
        for a in d["acts"]:
            rows = [r for r in d["rows"] if r["act"] == a and r["F"] == F and r["crossing"] == r["crossing"]]
            cell = dict(F=F, act=a, n_resolved=len(rows),
                        graphs_ci_above=sum(1 for r in rows if r["lo"] / fw(F) > 1))
            for name, sub in subsets.items():
                v = [100 * (r["crossing"] / fw(F) - 1) for r in rows if r["graph"] in sub]
                m, lo, hi = boot(v)
                cell[name] = dict(n=len(v), mean_pct=m, lo=lo, hi=hi, min_pct=min(v))
            out["cells"].append(cell)
            print(f"F={F:3d} {a:9s} all {cell['all']['mean_pct']:+5.1f} [{cell['all']['lo']:+.1f},{cell['all']['hi']:+.1f}]"
                  f"  TU {cell['tu']['mean_pct']:+5.1f} [{cell['tu']['lo']:+.1f},{cell['tu']['hi']:+.1f}]"
                  f"  per-graph CI above boundary {cell['graphs_ci_above']}/{cell['n_resolved']}"
                  f"  min {cell['all']['min_pct']:+.1f}")
    p = os.path.join(ROOT, "iclr_out", "wide_width.json")
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
