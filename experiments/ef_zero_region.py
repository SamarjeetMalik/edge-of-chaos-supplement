#!/usr/bin/env python3
"""Post hoc (not registered): the zero region of each pooled field of the E-f audit.

Written for the revision, after the E-f results were known, in answer to a request to report the uncertainty of a flat
field as a region and not as one crossing. It reads the stored fields theory_out/ef_audit_<graph>.npz (32 groups x 4
realizations x gains) and runs no network.

For every graph it reports, on the registered grid of gains:
  * the pooled field (mean over the 32 group means) and its standard error over groups;
  * the zero region: the grid gains at which |pooled field| <= 2 standard errors;
  * every sign change of the pooled field.
Gains are given as the displacement over C_lin(F) in percent, as in the paper.

The band is pointwise, one gain at a time. It is not a simultaneous band and not a confidence set for a root. Its ends are
resolved to one grid step (0.36% or 0.38%).

Usage: python experiments/ef_zero_region.py        (writes theory_out/ef_zero_region.json and prints a table)
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS = ["Q4", "C16", "rr4-n16", "C15", "NCI1-g2", "NCI1-g1", "PTC_MR-g1", "MUTAG-g2"]
BIPARTITE = {"Q4", "C16", "NCI1-g2", "PTC_MR-g1"}


def region(name):
    d = np.load(os.path.join(ROOT, "theory_out", f"ef_audit_{name}.npz"))
    grp = d["fields"].mean(1)                                   # (32 groups, gains)
    disp = 100 * (d["ss"] / float(d["base"]) - 1)
    m = grp.mean(0); se = grp.std(0, ddof=1) / np.sqrt(grp.shape[0])
    inside = np.abs(m) <= 2 * se
    idx = np.flatnonzero(inside)
    flips = [[float(disp[i]), float(disp[i + 1])] for i in range(len(m) - 1) if m[i] * m[i + 1] < 0]
    return {"graph": name, "bipartite": name in BIPARTITE, "groups": int(grp.shape[0]),
            "grid_step_pct": float(disp[1] - disp[0]),
            "zero_region_pct": [float(disp[idx[0]]), float(disp[idx[-1]])] if idx.size else None,
            "zero_region_points": int(idx.size),
            "zero_region_contiguous": bool(idx.size and idx[-1] - idx[0] + 1 == idx.size),
            "pooled_sign_changes_between_pct": flips,
            "disp_pct": [float(x) for x in disp], "pooled_field": [float(x) for x in m], "se": [float(x) for x in se]}


def main():
    rows = [region(g) for g in GRAPHS]
    json.dump({"note": "post hoc, not registered; pointwise 2 s.e. band", "rows": rows},
              open(os.path.join(ROOT, "theory_out", "ef_zero_region.json"), "w"), indent=1)
    print(f"{'graph':11s} {'bip':3s} {'zero region (%)':17s} {'pts':3s} {'contig':6s} sign changes of the pooled field (%)")
    for r in rows:
        z = r["zero_region_pct"]
        print(f"{r['graph']:11s} {'yes' if r['bipartite'] else 'no':3s} "
              f"{(f'{z[0]:.2f} to {z[1]:.2f}' if z else 'none'):17s} {r['zero_region_points']:<3d} "
              f"{str(r['zero_region_contiguous']):6s} "
              + "; ".join(f"{a:.2f}-{b:.2f}" for a, b in r["pooled_sign_changes_between_pct"]))


if __name__ == "__main__":
    main()
