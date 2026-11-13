#!/usr/bin/env python3
"""Evaluate the pre-registered decision rule of experiments/bias_scaling.py (2026-09-14, review round 5).

Rule (docstring of bias_scaling.py, fixed before its run): at sigma_b = 0.3 the fitted exponent is near -1
with a 95% CI excluding -1/2; the mechanism is falsified if that CI contains -1/2 and excludes -1.
The original run stored only point exponents, so the CI was never computed; the deterministic re-run
stores per-group crossings. Bootstrap: resample the 8 seed groups independently at each F (groups at
different F use different weights), recompute each F's mean displacement, refit log-log over F >= 48
(the fit range used in the original script) and, as a sensitivity check, over all F.
Usage: python experiments/bias_exponent_ci.py -> iclr_out/bias_exponent_ci.json
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    d = json.load(open(os.path.join(ROOT, "iclr_out", "bias_scaling.json")))
    rng = np.random.default_rng(0); out = {}
    for sb in (0.3, 0.0):
        rows = sorted([r for r in d["rows"] if r["sigma_b"] == sb], key=lambda r: r["F"])
        for label, Fmin in (("F>=48", 48), ("all F", 16)):
            rr = [r for r in rows if r["F"] >= Fmin]
            Fs = np.log([r["F"] for r in rr])
            groups = [100 * (np.array(r["crossing_groups"]) / r["sigma_ind"] - 1) for r in rr]
            point = np.polyfit(Fs, np.log([g[np.isfinite(g)].mean() for g in groups]), 1)[0]
            bs, bad = [], 0
            for _ in range(10000):
                m = [g[np.isfinite(g)][rng.integers(0, np.isfinite(g).sum(), np.isfinite(g).sum())].mean() for g in groups]
                if min(m) <= 0:
                    bad += 1; continue
                bs.append(np.polyfit(Fs, np.log(m), 1)[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            key = f"sb{sb}_{label}"
            out[key] = dict(point=float(point), lo=float(lo), hi=float(hi), dropped_nonpositive=bad,
                            excludes_half=bool(hi < -0.5 or lo > -0.5), contains_one=bool(lo <= -1 <= hi))
            print(f"sigma_b={sb} {label:6s}: exponent {point:+.3f} [{lo:+.3f}, {hi:+.3f}]  excludes -1/2: {out[key]['excludes_half']}"
                  f"  contains -1: {out[key]['contains_one']}  (dropped {bad} resamples with a non-positive mean)")
    r = out["sb0.3_F>=48"]
    out["rule"] = ("CONFIRMED" if r["excludes_half"] and not (r["lo"] <= -0.5 <= r["hi"]) else
                   "FALSIFIED" if (r["lo"] <= -0.5 <= r["hi"]) and not r["contains_one"] else "INCONCLUSIVE")
    print("pre-registered rule:", out["rule"])
    p = os.path.join(ROOT, "iclr_out", "bias_exponent_ci.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
