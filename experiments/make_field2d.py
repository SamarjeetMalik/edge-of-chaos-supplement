#!/usr/bin/env python3
r"""Compute the 2-D chi* field over (sigma_s, sigma_n) and cache it.

Nothing 2-D on this axis pair exists anywhere in the project: every field routine
returns the 2-D array and every caller reduces it to a ray before writing. This
computes one and saves it, so the figure can be iterated on for free.

SETTINGS MATCH THE PAPER'S OWN RAY SWEEP (sweeps/sweep3.run_ray):
ss = linspace(0.02, 3.0, res), sn = 0.5/mu_max, L = 160, F = 6, S = 32, seeds
range(S). Using a shorter ss range or a smaller S moves the first crossing --
measured directly: at smax=1.8, S=16 on repo-close the first crossing reads
1.7721 against the paper's 1.6347, because that graph has seven sign changes and
the earliest is not stable at low budget.

Default graph is BA-n16, which G1 records with a SINGLE crossing (1.4975), so the
figure shows an unambiguous boundary rather than the messiest available case.

Usage:  python experiments/make_field2d.py --out e2_out/field2d.npz --procs 16
"""
import argparse
import importlib.util
import os
import sys
import time
import types
from functools import partial
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "sweeps")):
    sys.path.insert(0, p)

# linear_boundary imports matplotlib at module level, which is absent from the
# the cluster venv -- and that venv belongs to another user, so it is not ours to modify.
# Same stub e1_width.py uses; nothing here draws anything.
if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _m = types.ModuleType("matplotlib"); _m.use = lambda *a, **k: None
    _p = types.ModuleType("matplotlib.pyplot")
    _p.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _m.pyplot = _p
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _m, _p

import linear_boundary as lb                                   # noqa: E402
from bias_gated_fractality import tangent_growth_grid          # noqa: E402
from sweep import graph_zoo                                # noqa: E402

RAY = 0.5
L, F, S, RES, SMAX = 160, 6, 32, 200, 3.0


def _one(sd, A, ss, sn):
    return tangent_growth_grid(A, ss, sn, 0.0, L, F, seed=sd)


def _lin(sd, A, ss, sn):
    return lb.quenched_growth_grid(A, ss, sn, L, F, n_seeds=1, seed0=sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="BA-n16")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--res", type=int, default=RES)
    ap.add_argument("--out", default=os.path.join(_ROOT, "e2_out", "field2d.npz"))
    a = ap.parse_args()

    zoo = dict(graph_zoo())
    if a.graph not in zoo:
        sys.exit("unknown graph %r; have %s" % (a.graph, sorted(zoo)[:8]))
    A = zoo[a.graph]
    mu = float(np.max(np.linalg.eigvalsh(A)))      # same convention as G1
    ss = np.linspace(0.02, SMAX, a.res)
    sn = np.linspace(0.0, 1.6 / mu, a.res)
    print("graph=%s n=%d mu_max=%.4f res=%d S=%d L=%d F=%d"
          % (a.graph, A.shape[0], mu, a.res, S, L, F), flush=True)

    t0 = time.time()
    with Pool(a.procs) as pool:
        fields = pool.map(partial(_one, A=A, ss=ss, sn=sn), range(S))
        g = np.mean(fields, axis=0)
        se = np.std(fields, axis=0, ddof=1) / np.sqrt(S)
        del fields
        lin = np.mean(pool.map(partial(_lin, A=A, ss=ss, sn=sn), range(S)), axis=0)
    print("computed in %.0fs" % (time.time() - t0), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, g=g, se=se, lin=lin, ss=ss, sn=sn, mu=mu,
                        graph=a.graph, L=L, F=F, S=S)
    # Report the ray crossing so it can be checked against G1 before plotting.
    j = int(np.argmin(np.abs(sn - RAY / mu)))
    col = g[:, j]
    cs = [float(0.5 * (ss[i] + ss[i + 1]))
          for i in np.where(np.diff(np.sign(col)) != 0)[0]]
    conic = float(np.sqrt(1.0 - RAY ** 2))
    print("ray sn=%.5f  crossings=%s" % (sn[j], [round(c, 4) for c in cs[:4]]))
    if cs:
        print("first crossing %.4f vs conic %.4f  (+%.1f%%)"
              % (cs[0], conic, 100 * (cs[0] / conic - 1)))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
