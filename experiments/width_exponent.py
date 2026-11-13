#!/usr/bin/env python3
"""Empirical width exponent of the displacement (review fix, 2026-09-13).

The paper said the displacement "decays like 1/F". Fit log(mean displacement) against
log F over the widths at which every graph resolves (F >= 16), against the
finite-width-corrected ray boundary sqrt((1 + 0.5632/F)^2 - 1/4). CI: 10,000 bootstrap
resamples over graphs (whole graphs resampled, all widths kept together), fixed RNG.

Usage:  python experiments/width_exponent.py   -> iclr_out/width_exponent.json
"""
import json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FMIN, NBOOT, SEED = 16, 10000, 0


import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import finite_width as FWL  # noqa: E402


def fw(F):
    return FWL.ray_boundary(F)   # exact finite-width linear boundary (Theorem 1)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0])


def main():
    d = json.load(open(os.path.join(ROOT, "e1_out", "e1_width.json")))
    widths = [F for F in d["widths"] if F >= FMIN]
    out = {"source": "e1_out/e1_width.json", "F_min": FMIN, "widths": widths,
           "L": d["L"], "S": d["S"], "n_boot": NBOOT, "acts": {}}
    rng = np.random.default_rng(SEED)
    for a in d["acts"]:
        graphs = sorted({r["graph"] for r in d["rows"] if r["act"] == a})
        D = np.full((len(graphs), len(widths)), np.nan)
        for r in d["rows"]:
            if r["act"] == a and r["F"] in widths and np.isfinite(r["crossing"]):
                D[graphs.index(r["graph"]), widths.index(r["F"])] = r["crossing"] / fw(r["F"]) - 1
        assert np.isfinite(D).all(), f"{a}: a graph fails to resolve at F >= {FMIN}"
        lx = np.log(widths)
        point = slope(lx, np.log(D.mean(axis=0)))
        idx = rng.integers(0, len(graphs), size=(NBOOT, len(graphs)))
        boots = np.array([slope(lx, np.log(D[i].mean(axis=0))) for i in idx])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out["acts"][a] = dict(n_graphs=len(graphs), exponent=point, lo=float(lo), hi=float(hi),
                              mean_displacement_pct=[float(100 * m) for m in D.mean(axis=0)])
        print(f"{a:10s} n={len(graphs)} exponent {point:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              + " ".join(f"F{F}:{100*m:.1f}%" for F, m in zip(widths, D.mean(axis=0))))
    ex = [v["exponent"] for v in out["acts"].values()]
    out["exponent_range"] = [min(ex), max(ex)]
    p = os.path.join(ROOT, "iclr_out", "width_exponent.json")
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
