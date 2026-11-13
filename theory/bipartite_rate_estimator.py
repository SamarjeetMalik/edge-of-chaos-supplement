#!/usr/bin/env python3
"""Does the paper's estimator resolve the bipartite RATE? (2026-09-17, diagnostic.)

The pre-registered rate test (experiments/bipartite_rate.py) measured slope -0.51 [-0.91, -0.09] for the
bipartite arm across F = 256-1024, where the exact chain's true crossing C_q decays with slope -1
(1.67 / 0.92 / 0.42 %). That test was within-protocol, so grid coupling cancels in the slope and cannot
explain the gap. Two candidates remain: the branch is pre-asymptotic at these widths, or the paper's
finite-L, grid-based estimator cannot resolve a displacement that is falling towards its own grid step.

This runs the CHAIN through the paper's estimator (two blocks, shared grid draws, same grid and depth)
at the same three widths. If its slope is also ~-0.5 while its own C_q decays at -1, the estimator is
what flattens the measurement, and the paper should say the rate is unresolved rather than absent. If
it reproduces -1, the measurement genuinely disagrees with the chain.

DIAGNOSTIC, written after the verdict. The verdict stands as recorded either way.
Usage: python theory/bipartite_rate_estimator.py [--groups 8]
"""
import argparse, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "theory"))
from bipartite_estimator import field_two_block, first_cross, boot, SEEDS  # noqa: E402
import finite_width as FWL  # noqa: E402

CQ = {256: 1.67, 512: 0.92, 1024: 0.42}          # chain's true bipartite crossing, computed earlier

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--S", type=int, default=4); a = ap.parse_args()
    out = {"groups": a.groups, "S": a.S, "cells": {}, "Cq_true": CQ}
    means = {}
    for F in (256, 512, 1024):
        base = FWL.ray_boundary(F); ss = np.linspace(0.98 * base, 1.22 * base, 48)
        per = [first_cross(ss, np.mean([field_two_block(ss, F, 2560, b * 7919 + r, bipartite=True, crn=True)
                                        for r in range(a.S)], axis=0)) for b in SEEDS[:a.groups]]
        d = 100 * (np.array(per) / base - 1); m, lo, hi = boot(d)
        out["cells"][F] = dict(disp_pct=m, lo=lo, hi=hi, groups=int(np.isfinite(per).sum()))
        means[F] = m
        print(f"chain through paper estimator, bipartite, F={F:5d}: {m:5.2f}% [{lo:.2f}, {hi:.2f}]"
              f"   (chain true C_q {CQ[F]}%)", flush=True)
    Fs = np.array(sorted(means))
    s_est = np.polyfit(np.log(Fs), np.log([means[F] for F in Fs]), 1)[0]
    s_true = np.polyfit(np.log(Fs), np.log([CQ[F] for F in Fs]), 1)[0]
    out["slope_estimator"] = float(s_est); out["slope_true_Cq"] = float(s_true)
    print(f"\nslope through the estimator: {s_est:+.2f}    slope of the chain's own C_q: {s_true:+.2f}")
    print(f"measured on the network (pre-registered): -0.51 [-0.91, -0.09]")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "bipartite_rate_estimator.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
