#!/usr/bin/env python3
"""Re-score the sigma_b > 0 crossings against C_ind on the SETTLED finite-width convention.

e2_out/e2_sigma_b.json (2026-08-15) stores predictions as sigma_s * (1 + 0.5632/F), the
ray-crossing convention retired on 2026-08-29 when e2_sigma_b.py switched to the shared
induced_boundary.sigma_s_on_ray_fw (conic radius). The runner was fixed but its output was
never regenerated, so the paper's 27.4% came from the retired convention (review finding
2026-09-13). The measured crossings do not depend on the convention; only the prediction
does, so this re-scores the stored crossings without re-running the sweep.

Usage:  python experiments/sigma_b_reanalyze.py   -> iclr_out/sigma_b_conic_radius.json
"""
import json, math, os, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from induced_boundary import sigma_s_on_ray_fw  # noqa: E402


def main():
    d = json.load(open(os.path.join(ROOT, "e2_out", "e2_sigma_b.json")))
    F = d["F"]
    preds = {}
    for k, p in d["predictions"].items():
        sb = float(k)
        g = p["g_crit"]
        if sb == 0.0:
            g = 1.0  # Proposition 3: C_ind = C_lin at sigma_b = 0
        preds[sb] = dict(g_crit=g, sigma_s_fw=sigma_s_on_ray_fw(g, F),
                         sigma_s_fw_retired=p["sigma_s_fw"])
    cells = []
    for r in d["rows"]:
        if r["sigma_b"] == 0.0 or not math.isfinite(r["crossing"]):
            continue
        pr = preds[r["sigma_b"]]["sigma_s_fw"]
        cells.append(dict(graph=r["graph"], sigma_b=r["sigma_b"], crossing=r["crossing"],
                          pred=pr, rel_err_pct=100 * abs(r["crossing"] - pr) / r["crossing"],
                          under=r["crossing"] > pr))
    e = [c["rel_err_pct"] for c in cells]
    out = dict(source="e2_out/e2_sigma_b.json", F=F, n_cells=len(cells),
               median_rel_err_pct=st.median(e), min_rel_err_pct=min(e),
               max_rel_err_pct=max(e), all_under_predicted=all(c["under"] for c in cells),
               predictions={str(k): v for k, v in preds.items()}, cells=cells)
    p = os.path.join(ROOT, "iclr_out", "sigma_b_conic_radius.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"n={len(cells)} median {out['median_rel_err_pct']:.1f}% "
          f"range {out['min_rel_err_pct']:.1f}-{out['max_rel_err_pct']:.1f}%  "
          f"all under-predicted: {out['all_under_predicted']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
