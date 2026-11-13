#!/usr/bin/env python3
"""Competing width laws for the displacement (2026-09-14, review round 4).

Data: e1_out/e1_width.json (24 graphs, L=160, S=8, F in {16,48,128,256}) on the exact
finite-width baseline; r1_out (L=640, S=128, F in {16,32,64,128,256}, 4 graphs).
Models for the mean displacement d(F):
  free power c F^-alpha (2 params); fixed c F^-1/2, c F^-1, c F^-1/3 (1 param);
  offset c F^-1/2 + d0 (2 params); log law c / log F (1 param);
  closure prediction from G(g) = g_lin(F) (0 params) and k x closure (1 param).
Residuals are weighted by bootstrap-over-graphs SE; the whole fit is repeated on each of
2,000 graph-bootstrap resamples to get CIs on parameters and on the weighted SSE.
Sensitivity: drop F=16; per activation; r1 corner.

Usage: python experiments/width_models.py -> iclr_out/width_models.json
"""
import json, math, os, sys
import numpy as np
from scipy.optimize import least_squares, brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "theory"))
import finite_width as FWL  # noqa: E402
import degenerate_crossing as dc  # noqa: E402

def closure(F, act="tanh"):
    t = FWL.g_lin(F)
    g = brentq(lambda g: dc.G(g, act) - t, 1.0 + 1e-6, 60.0)
    return 100 * (math.sqrt(g - 0.25) / FWL.ray_boundary(F) - 1)

MODELS = {
    "power_free": (2, lambda p, F, a: p[0] * F ** (-p[1]), [100, 0.5]),
    "F^-1/2":     (1, lambda p, F, a: p[0] * F ** -0.5, [100]),
    "F^-1":       (1, lambda p, F, a: p[0] / F, [300]),
    "F^-1/3":     (1, lambda p, F, a: p[0] * F ** (-1 / 3), [60]),
    "F^-1/2+d0":  (2, lambda p, F, a: p[0] * F ** -0.5 + p[1], [100, 0]),
    "1/logF":     (1, lambda p, F, a: p[0] / np.log(F), [30]),
    "closure":    (0, lambda p, F, a: a, []),
    "k*closure":  (1, lambda p, F, a: p[0] * a, [1.0]),
}

def fit(F, y, se, a):
    out = {}
    for name, (k, f, p0) in MODELS.items():
        if k == 0:
            r = (y - f(None, F, a)) / se; out[name] = dict(params=[], wsse=float((r ** 2).sum()), k=0)
            continue
        res = least_squares(lambda p: (y - f(p, F, a)) / se, p0)
        out[name] = dict(params=res.x.tolist(), wsse=float((res.fun ** 2).sum()), k=k)
    n = len(y)
    for v in out.values():
        v["aicc"] = v["wsse"] + 2 * v["k"] + (2 * v["k"] * (v["k"] + 1) / (n - v["k"] - 1) if n - v["k"] - 1 > 0 else float("inf"))
    return out

def matrix(act, widths):
    d = json.load(open(os.path.join(ROOT, "e1_out", "e1_width.json")))
    graphs = sorted({r["graph"] for r in d["rows"]})
    M = np.full((len(graphs), len(widths)), np.nan)
    for r in d["rows"]:
        if r["act"] == act and r["F"] in widths and r["crossing"] == r["crossing"]:
            M[graphs.index(r["graph"]), widths.index(r["F"])] = 100 * (r["crossing"] / FWL.ray_boundary(r["F"]) - 1)
    return M

def analyse(act, widths, tag, out):
    M = matrix(act, widths); F = np.array(widths, float)
    rng = np.random.default_rng(0)
    boots = np.array([M[rng.integers(0, M.shape[0], M.shape[0])].mean(0) for _ in range(2000)])
    y = M.mean(0); se = boots.std(0)
    a = np.array([closure(f, act) for f in widths])
    base = fit(F, y, se, a)
    alpha = [fit(F, b, se, a)["power_free"]["params"][1] for b in boots[:500]]
    print(f"\n[{tag}] {act} widths {widths}: means " + " ".join(f"{v:.1f}" for v in y)
          + "  closure " + " ".join(f"{v:.1f}" for v in a))
    for name, v in sorted(base.items(), key=lambda kv: kv[1]["aicc"]):
        print(f"   {name:10s} wSSE={v['wsse']:8.2f}  AICc={v['aicc']:8.2f}  params={[round(x,3) for x in v['params']]}")
    print(f"   free exponent bootstrap 95% CI: [{np.percentile(alpha,2.5):.3f}, {np.percentile(alpha,97.5):.3f}]")
    out[f"{tag}:{act}"] = dict(widths=widths, mean=y.tolist(), se=se.tolist(), closure=a.tolist(), fits=base,
                               alpha_ci=[float(np.percentile(alpha, 2.5)), float(np.percentile(alpha, 97.5))])

def main():
    out = {}
    for act in ("tanh", "erf", "arctan", "sublinear"):
        analyse(act, [16, 48, 128, 256], "e1", out)
    analyse("tanh", [48, 128, 256], "e1-drop16", out)
    r1 = json.load(open(os.path.join(ROOT, "r1_out", "r1_convergence.json")))
    for act in ("tanh", "erf"):
        Fs = [16, 32, 64, 128, 256]
        y = []
        for F in Fs:
            v = [r["crossing"] / FWL.ray_boundary(F) - 1 for r in r1["rows"] if r["act"] == act and r["F"] == F
                 and r["L"] == 640 and r["S"] == 128 and r["crossing"] == r["crossing"]]
            y.append(100 * np.mean(v))
        a = np.array([closure(f, act) for f in Fs])
        lf = np.polyfit(np.log(Fs), np.log(y), 1)
        print(f"\n[r1 L=640 S=128] {act}: " + " ".join(f"F{f}:{v:.1f}" for f, v in zip(Fs, y))
              + f"  exponent {lf[0]:.3f}   closure " + " ".join(f"{v:.1f}" for v in a)
              + f"   ratio measured/closure " + " ".join(f"{m/c:.2f}" for m, c in zip(y, a)))
        out[f"r1:{act}"] = dict(widths=Fs, mean=y, closure=a.tolist(), exponent=float(lf[0]))
    p = os.path.join(ROOT, "iclr_out", "width_models.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
