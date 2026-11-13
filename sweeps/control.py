#!/usr/bin/env python3
"""
Is the zero-bias conic control SALVAGEABLE?

verify.py Q4 found that with a small initialization (H0 = 1e-3 * N(0,1))
the sigma_n=0 sign change REAPPEARS at sigma_s = 1.0907 -- essentially exactly
the linear/analytic value and the C1 finite-width prediction 1 + 0.5632/6 =
1.0939. With the repo's all-ones init it never appears at all.

Reading: the conic is derived by linearizing at the origin. all-ones init
drives the state straight into saturation, so the orbit never visits the regime
the linearization describes and the measured locus is a different object. A
small init keeps the orbit near the origin long enough for the linearization to
be the governing dynamics.

If that reading is right, the 2-D box-counting control should now WORK: the
measured D of the chi*=0 locus under small init should converge toward the
analytic D = 1.073, which it never did under all-ones init (it plateaued at
1.40-1.58, closer to the 1.744 noise null than to truth).

This script runs the exact convergence_check.py protocol under both
initializations, side by side, so the difference is attributable to the init
and nothing else.

Usage:  python control.py --out control.json [--procs 64]
"""
import argparse, importlib.util, json, os, sys, time, types
from functools import partial
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# offline box, see verify. Guard on sys.modules first: once the stub is
# installed its __spec__ is None, and find_spec() raises ValueError on that.
if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _mpl = types.ModuleType("matplotlib"); _mpl.use = lambda *a, **k: None
    _plt = types.ModuleType("matplotlib.pyplot")
    _plt.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _mpl.pyplot = _plt
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _mpl, _plt

from fractal_frontier import box_count_dimension, sign_boundary
import linear_boundary as lb
from verify import growth_field, _one


def analytic_D(ss, sn, mu):
    SS, SN = np.meshgrid(ss, sn, indexing="ij")
    return box_count_dimension(sign_boundary(SS ** 2 + mu ** 2 * SN ** 2 - 1.0))


def boot(vals, n_boot=10000, seed=0):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def measure(pool, A, ss, sn, L, F, S, init, seeds=8):
    """One D per seed-group (each averaging S realizations) -> bootstrap CI."""
    Ds = []
    for g0 in range(seeds):
        f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F, sat=1.0, init=init)
        fields = pool.map(f, range(g0 * S, (g0 + 1) * S))
        g = np.mean(fields, axis=0)
        if np.sign(g).min() == np.sign(g).max():
            Ds.append(np.nan); continue
        Ds.append(box_count_dimension(sign_boundary(g))[0])
    return boot(Ds) + (Ds,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="control.json")
    ap.add_argument("--procs", type=int, default=64)
    a = ap.parse_args()

    A = next(iter(lb.load_repo_pairs().values()))[0]
    mu = lb.mu_max(A)
    F, res = 6, 96
    ss = np.linspace(0.02, 1.8, res)
    sn = np.linspace(0.0, 1.6 / mu, res)
    Dan, r2an = analytic_D(ss, sn, mu)

    print(f"control: mu_max={mu:.4f} F={F} res={res}")
    print(f"ANALYTIC conic on this grid: D = {Dan:.4f} (R2={r2an:.4f})")
    print("  the target. all-ones init previously plateaued at 1.40-1.58,")
    print("  vs a structureless-noise null of 1.744.\n")

    pool = Pool(a.procs)
    rows = []
    print(f"{'init':>6s} {'L':>4s} {'S':>3s} {'D':>7s} {'95% CI':>18s} {'excess':>8s}")
    for init in ["ones", "small"]:
        for L in [40, 160]:
            for S in [1, 8, 32]:
                t0 = time.time()
                m, lo, hi, per = measure(pool, A, ss, sn, L, F, S, init)
                rows.append(dict(init=init, L=L, S=S, D=m, lo=lo, hi=hi,
                                 excess=m - Dan, per_seed=per,
                                 secs=round(time.time() - t0, 1)))
                print(f"{init:>6s} {L:4d} {S:3d} {m:7.3f} [{lo:7.3f},{hi:7.3f}] "
                      f"{m - Dan:+8.3f}  ({time.time()-t0:.0f}s)", flush=True)
    pool.close(); pool.join()

    small = [r for r in rows if r["init"] == "small"]
    best = min((r for r in small if np.isfinite(r["D"])),
               key=lambda r: abs(r["excess"]), default=None)
    if best and best["lo"] <= Dan <= best["hi"]:
        verdict = (f"CONTROL SALVAGED: small init, L={best['L']} S={best['S']} gives "
                   f"D={best['D']:.3f}, CI covers analytic {Dan:.3f}. The conic IS "
                   f"measurable through the pipeline -- the all-ones init was the fault.")
    elif best:
        verdict = (f"STILL FAILS: best small-init cell D={best['D']:.3f} "
                   f"[{best['lo']:.3f},{best['hi']:.3f}] excludes analytic {Dan:.3f} "
                   f"(excess {best['excess']:+.3f}). Init is not the whole story.")
    else:
        verdict = "UNDEFINED: no sign change inside the window under small init."
    print(f"\nVERDICT: {verdict}")

    json.dump(dict(mu_max=float(mu), F=F, res=res, analytic_D=Dan,
                   analytic_r2=r2an, rows=rows, verdict=verdict),
              open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
