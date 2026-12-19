#!/usr/bin/env python3
"""Falsification test of the double-root mechanism (2026-09-14, pre-registered in this docstring).

Mechanism: at sigma_b = 0 the mean-field tangent gain G(g) touches 1 quadratically (Lemma), so
an O(1/F) finite-width correction moves the crossing by O(F^-1/2). At sigma_b > 0 the mean-field
root g_ind(sigma_b) is simple (G_b crosses 1 with non-zero slope), so the same O(1/F) correction
should move the crossing by O(F^-1).
Prediction (fixed before running): on the MLP at sigma_b = 0.3 the relative displacement of the
measured crossing from the mean-field crossing sigma_ind decays with a fitted exponent near -1
(95% CI excluding -1/2), while at sigma_b = 0 it is near -1/2. If the sigma_b = 0.3 CI contains
-1/2 and excludes -1, the mechanism is falsified.
Same estimator and grid logic as scaling_study.py; baseline is sigma_ind(sigma_b) from mean field
(no finite-width correction), and the predicted finite-width shift solves
1/2 log G_b(g) + gamma_F = 0.

Usage: python experiments/bias_scaling.py -> iclr_out/bias_scaling.json
(Updated 2026-09-14: the output also stores per-group crossings so the pre-registered CI rule
can be evaluated by experiments/bias_exponent_ci.py; the measurement itself is unchanged and
deterministic in the seeds, and run 1 is kept as iclr_out/bias_scaling_run1.json.)
"""
import json, math, os, sys
import numpy as np
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "sweeps"), os.path.join(ROOT, "log_paper"), os.path.join(ROOT, "experiments"), os.path.join(ROOT, "theory")):
    sys.path.insert(0, p)
from e1_width import growth_field_act, SEEDS  # noqa: E402
import finite_width as FWL  # noqa: E402

X, W = np.polynomial.hermite_e.hermegauss(301); W = W / W.sum()

def Gb(g, sb):
    Phi = lambda q: float((W * np.tanh(math.sqrt(q) * X) ** 2).sum())
    hi = 1.0 + sb ** 2
    while g * Phi(hi) + sb ** 2 > hi:
        hi *= 2
    q = brentq(lambda q: g * Phi(q) + sb ** 2 - q, 1e-12, hi)
    return g * float((W * (1 / np.cosh(math.sqrt(q) * X)) ** 4).sum())

def interp(ss, y):
    s = np.sign(y); i = np.where(np.diff(s) != 0)[0]
    if i.size == 0:
        return float("nan")
    i = i[0]; return float(ss[i] - y[i] * (ss[i + 1] - ss[i]) / (y[i + 1] - y[i]))

def main():
    A = np.array([[2.0]]); sn = np.array([0.25])
    out = {"rows": []}
    for sb in (0.3, 0.0):
        g_ind = brentq(lambda g: Gb(g, sb) - 1, 1.0 + 1e-9, 30.0) if sb > 0 else 1.0
        s_ind = math.sqrt(g_ind - 0.25)
        for F in (16, 48, 128, 256, 512, 1024):
            gpred = brentq(lambda g: 0.5 * math.log(Gb(g, sb)) + FWL.gamma_F(F), g_ind + 1e-9 if sb > 0 else 1.0 + 1e-6, 40.0)
            ss = np.linspace(0.97 * s_ind, (1.9 if F <= 48 else 1.4) * s_ind, 64)
            per = []
            for b in SEEDS:
                fld = np.mean([growth_field_act(A, ss, sn, 160, F, b * 7919 + r, act="tanh", sb=sb)[:, 0] for r in range(8)], axis=0)
                per.append(interp(ss, fld))
            per = np.array(per); d = 100 * (per / s_ind - 1)
            m = float(np.nanmean(d)); rng = np.random.default_rng(0); dd = d[np.isfinite(d)]
            bs = [dd[rng.integers(0, dd.size, dd.size)].mean() for _ in range(10000)]
            row = dict(sigma_b=sb, F=F, sigma_ind=s_ind, g_ind=g_ind, disp_pct=m, lo=float(np.percentile(bs, 2.5)),
                       hi=float(np.percentile(bs, 97.5)), pred_pct=100 * (math.sqrt(gpred - 0.25) / s_ind - 1),
                       groups=int(np.isfinite(per).sum()), crossing_groups=per.tolist())
            out["rows"].append(row)
            print(f"sb={sb} F={F:5d} sigma_ind={s_ind:.4f} disp {m:+6.2f}% [{row['lo']:+.2f},{row['hi']:+.2f}]  predicted {row['pred_pct']:+6.2f}%", flush=True)
        rows = [r for r in out["rows"] if r["sigma_b"] == sb and r["F"] >= 48 and r["disp_pct"] > 0]
        lf = np.polyfit(np.log([r["F"] for r in rows]), np.log([r["disp_pct"] for r in rows]), 1)
        print(f"   sigma_b={sb}: fitted exponent (F>=48) {lf[0]:+.3f}", flush=True)
        out[f"exponent_sb{sb}"] = float(lf[0])
    p = os.path.join(ROOT, "iclr_out", "bias_scaling.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
