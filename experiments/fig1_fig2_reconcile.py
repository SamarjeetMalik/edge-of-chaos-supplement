#!/usr/bin/env python3
"""Why Figure 1's first crossings fall outside Figure 2's transition bands (review 2026-09-13).

Both use L=160, F=6, S=32, seeds range(32). Three facts, each checked here:
  1. The 1-D ray sweep is reproduced exactly by sweeps/verify.growth_field.
  2. growth_field draws the initial tangent v ~ N(0, I) of shape (n_cells, n, F) BEFORE
     the layer weights, so the weight stream depends on the grid size: a 240-point ray and
     a 200x200 field see different weight draws for the same seed.
  3. Across the transition the mean field is within ~2 standard errors of zero, so first
     sign changes are unstable (a 0.3% shift in sigma_n alone adds sign changes), while the
     significance band is the stable statistic.

Usage:  python experiments/fig1_fig2_reconcile.py   -> iclr_out/fig1_fig2_reconcile.json
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "sweeps"), os.path.join(ROOT, "log_paper")):
    sys.path.insert(0, p)
os.chdir(os.path.join(ROOT, "sweeps"))
import sweep as fs                              # noqa: E402
from verify import growth_field, crossings      # noqa: E402

GRAPHS = ["MUTAG-1", "repo-middle", "BA-n16", "IMDB-BINARY-1"]


def mean_curve(A, ss, sn):
    return np.mean([growth_field(A, ss, np.array([sn]), 160, 6, sd)[:, 0]
                    for sd in range(32)], axis=0)


def main():
    zoo = dict(fs.graph_zoo())
    g1 = {r["graph"]: r for r in json.load(open("data/sweep3.json"))["G1"]["rows"]}
    ss240 = np.linspace(0.02, 3.0, 240)
    out = {}
    for name in GRAPHS:
        A = zoo[name]
        mu = float(np.max(np.abs(np.linalg.eigvalsh(A))))
        z = np.load(os.path.join(ROOT, "e2_out", f"field2d_{name}.npz"))
        ss2, sn2, g2, se2 = z["ss"], z["sn"], z["g"], z["se"]
        j = int(np.argmin(np.abs(sn2 - 0.5 / mu)))
        col, sec = g2[:, j], se2[:, j]
        neg, pos = np.where(col < -sec)[0], np.where(col > sec)[0]
        band = [float(ss2[neg[-1]]), float(ss2[pos[0]])]
        ray = mean_curve(A, ss240, 0.5 / mu)
        off = mean_curve(A, ss240, float(sn2[j]))
        first = g1[name]["tanh_crossings"][0]
        win = (ss2 > 1.2) & (ss2 < 1.9)
        out[name] = dict(
            fig1_crossings=g1[name]["tanh_crossings"],
            reproduced_exactly=crossings(ss240, ray) == g1[name]["tanh_crossings"],
            crossings_at_2d_column_sigma_n=crossings(ss240, off),
            sigma_n_offset_pct=100 * (float(sn2[j]) * mu / 0.5 - 1),
            fig2_band=band,
            fig1_first_outside_band_by=float(max(band[0] - first, first - band[1], 0.0)),
            median_abs_chi_over_se_1p2_1p9=float(np.median(np.abs(col[win]) / sec[win])))
        print(name, out[name])
    p = os.path.join(ROOT, "iclr_out", "fig1_fig2_reconcile.json")
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
