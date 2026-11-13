#!/usr/bin/env python3
"""MLP control for the width sweep (2026-09-14, review round 4).

Question: is the finite-width displacement a graph effect, or does a width-F MLP with
the same gain show it too? A single node with A = [[2]] on the graph-active ray
(sigma_n = 1/(2*2)) is an MLP with gain g = sigma_s^2 + 1/4, i.e. the same gain family as
every graph on the ray. For a d-regular graph with node-uniform input the forward pass is
exactly this MLP (Proposition in paper), so this also stands for all regular graphs.

Protocol copied from experiments/e1_width.py so the numbers are comparable:
grid sigma_s = linspace(0.3, 3.0, 100), L = 160, 8 seed groups x S = 8, first sign change
of each group's averaged curve, bootstrap over groups; displacement over the finite-width
boundary, reported against BOTH the interpolation 1+0.5632/F and the exact digamma law.

Usage: python experiments/mlp_control.py  -> iclr_out/mlp_control.json
"""
import json, math, os, sys
import numpy as np
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "sweeps"), os.path.join(ROOT, "log_paper"), os.path.join(ROOT, "experiments")):
    sys.path.insert(0, p)
from e1_width import growth_field_act, crossings, boot, SEEDS  # noqa: E402

WIDTHS = [4, 6, 16, 48, 128, 256]


def fw_fit(F):
    return math.sqrt((1 + 0.5632 / F) ** 2 - 0.25)


def fw_exact(F):
    return math.sqrt(math.exp(math.log(F / 2) - digamma(F / 2)) - 0.25)


def main():
    A = np.array([[2.0]]); sn = np.array([0.25]); ss = np.linspace(0.3, 3.0, 100)
    out = {"protocol": "e1_width: res=100 on [0.3,3], L=160, 8 groups x S=8", "rows": []}
    # 2026-11-11: this loop used to read ("tanh", "linear"). growth_field_act has never had a linear branch, so the script
    # raised ValueError after printing the tanh rows and never wrote its output file. The tanh rows are what the paper uses
    # (no crossing at F = 4, 6). The linear control for this protocol is in scaling_study.py. Only the tanh arm is run here.
    for act in ("tanh",):
        for F in WIDTHS:
            per = []
            for b in SEEDS:
                fld = np.mean([growth_field_act(A, ss, sn, 160, F, b * 7919 + r, act=act)[:, 0]
                               for r in range(8)], axis=0)
                c = crossings(ss, fld)
                per.append(c[0] if c else float("nan"))
            m, lo, hi = boot(per)
            row = dict(act=act, F=F, crossing=m, lo=lo, hi=hi, groups=int(np.isfinite(per).sum()),
                       disp_fit_pct=100 * (m / fw_fit(F) - 1), disp_exact_pct=100 * (m / fw_exact(F) - 1))
            out["rows"].append(row)
            print(f"{act:6s} F={F:4d} crossing {m:.4f} [{lo:.4f},{hi:.4f}] groups {row['groups']}/8  "
                  f"disp(fit) {row['disp_fit_pct']:+.1f}%  disp(exact) {row['disp_exact_pct']:+.1f}%", flush=True)
    p = os.path.join(ROOT, "iclr_out", "mlp_control.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)


if __name__ == "__main__":
    main()
