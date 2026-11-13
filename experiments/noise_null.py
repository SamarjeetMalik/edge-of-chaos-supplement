#!/usr/bin/env python3
"""Recompute the structureless noise null used in Appendix D (review fix 2026-09-13).

The paper quotes D = 1.744 for "a structureless null of independent per-cell draws". The
constant is hard-coded in the plotting scripts; this recomputes it with the reference
protocol (log_paper/bias_gated_fractality.measure, as used by convergence_check.py, independent=True: fresh weights per cell)
on the Appendix D graph and window: pair-close, F = 6, 96x96 grid, sigma_s in [0.02, 1.8],
sigma_n in [0, 1.6/mu_max].

Usage:  python experiments/noise_null.py [--L 160] [--seeds 8]   -> iclr_out/noise_null.json
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "log_paper"), os.path.join(ROOT, "sweeps")):
    sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=160)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--res", type=int, default=96)
    a = ap.parse_args()
    from bias_gated_fractality import measure
    import linear_boundary as lb
    A = lb.load_repo_pairs()["close"][0]
    mu = float(np.max(np.abs(np.linalg.eigvalsh(A))))
    ss = np.linspace(0.02, 1.8, a.res)
    sn = np.linspace(0.0, 1.6 / mu, a.res)
    t = time.time()
    m, lo, hi, Ds, r2s = measure(A, ss, sn, 0.0, a.L, 6, list(range(a.seeds)), independent=True)
    out = dict(graph="pair-close (repo-close)", mu_max=mu, F=6, L=a.L, res=a.res, seeds=a.seeds,
               D=float(m), lo=float(lo), hi=float(hi), per_seed=[float(x) for x in Ds],
               secs=time.time() - t)
    print(f"noise null D = {m:.3f} [{lo:.3f}, {hi:.3f}]  (L={a.L}, res={a.res}, {a.seeds} seeds, "
          f"{time.time()-t:.0f}s)")
    p = os.path.join(ROOT, "iclr_out", "noise_null.json")
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
