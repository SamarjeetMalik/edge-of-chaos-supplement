#!/usr/bin/env python3
"""
Resolve the four open questions in FINDING_conic_not_measurable.md, on the cluster.

Q0  FIDELITY   our reimplementation must reproduce
               bias_gated_fractality.tangent_growth_grid bit-for-bit for
               (tanh, all-ones init). Everything below is worthless if it does
               not, so it is an assert, not a print.
Q1  RAYS       is the order->chaos transition a crossover at ALL sigma_n, or
               only on the sigma_n=0 slice already checked locally?
Q2  WINDOW     the S=32 survivors hug the top edge at sigma_s=1.8. Widen the
               window; real feature or window artifact?
Q3  SATURATION phi_a(x) = a*tanh(x/a) interpolates tanh (a=1) -> linear
               (a=inf). If the crossover is a saturation effect, the sign
               change must reappear as a grows, and at a=inf it must land on
               the conic (up to the finite-width shift). This both tests the
               mechanism and calibrates the pipeline against a known answer.
Q4  INIT       H0=all-ones is inherited from the group repo and lies on the
               symmetric all-ones direction. Does a random init behave
               differently?

Runs on CPU (223 cores); the fields are small and embarrassingly parallel over
weight realizations, so we Pool over those.

Usage:  python verify.py --out results.json [--procs 64]
"""
import argparse, importlib.util, json, os, sys, time, types
from functools import partial
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# the cluster is offline and has no matplotlib; linear_boundary imports it at module
# scope purely for plotting helpers we never call here. Stub it so the real,
# validated linear_boundary / bias_gated_fractality import unmodified. Q0's
# fidelity check is only meaningful against the genuine reference, so vendoring
# our own copy of it instead is not an option.
if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _mpl = types.ModuleType("matplotlib")
    _mpl.use = lambda *a, **k: None
    _plt = types.ModuleType("matplotlib.pyplot")
    _plt.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _mpl.pyplot = _plt
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _mpl, _plt

from fractal_frontier import box_count_dimension, sign_boundary
import linear_boundary as lb
from bias_gated_fractality import tangent_growth_grid as REFERENCE


# =============================================================================
# faithful reimplementation of the validated field, with activation + init hooks
# =============================================================================
def growth_field(A, ss_grid, sn_grid, L, F, seed, sat=1.0, init="ones", sb=0.0):
    """Top tangent Lyapunov exponent over the (sigma_self, sigma_neighbour)
    grid, for phi_a(x) = a*tanh(x/a) with a=`sat` (sat=None => identity).

    Mirrors bias_gated_fractality.tangent_growth_grid exactly at
    (sat=1.0, init="ones", sb=0.0) -- asserted in Q0.
    """
    n = A.shape[0]
    SS, SN = np.meshgrid(ss_grid, sn_grid, indexing="ij")
    ss, sn = SS.ravel(), SN.ravel()
    nc = ss.size
    ss_ = (ss / np.sqrt(F)).reshape(nc, 1, 1)
    sn_ = (sn / np.sqrt(F)).reshape(nc, 1, 1)

    rng = np.random.default_rng(seed)
    if init == "ones":
        H = np.ones((nc, n, F))
    elif init == "randn":
        H = rng.standard_normal((nc, n, F))
    elif init == "small":
        H = 1e-3 * rng.standard_normal((nc, n, F))
    else:
        raise ValueError(init)
    v = rng.standard_normal((nc, n, F))
    v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)

    logs = np.zeros((L, nc))
    for _ in range(L):
        Ws = rng.standard_normal((F, F))
        Wn = rng.standard_normal((F, F))
        bs = rng.standard_normal((1, F))
        HW = np.einsum("bnf,fg->bng", H, Ws, optimize=True)
        AHW = np.einsum("bnf,fg->bng", np.einsum("mn,bnf->bmf", A, H,
                                                 optimize=True), Wn, optimize=True)
        Z = ss_ * HW + sn_ * AHW + sb * bs
        if sat is None:                       # identity: unbounded, linear
            H = Z
            Tp = np.ones_like(Z)
        elif sat == "sublinear":
            # phi(x) = x (1+x^2)^{-1/4}: odd, phi'(0)=1, UNBOUNDED (~|x|^{1/2})
            # but nonlinear, with phi' decaying polynomially rather than
            # exponentially. Separates "bounded" from "nonlinear" as the cause
            # of the lost sign change.
            u = 1.0 + Z ** 2
            H = Z * u ** -0.25
            Tp = u ** -1.25 * (1.0 + 0.5 * Z ** 2)
        else:
            H = sat * np.tanh(Z / sat)
            Tp = 1.0 - (H / sat) ** 2         # phi'(Z) = sech^2(Z/a)

        Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
        vW = np.einsum("bnf,fg->bng", v, Ws, optimize=True)
        AvW = np.einsum("bnf,fg->bng", Av, Wn, optimize=True)
        v = Tp * (ss_ * vW + sn_ * AvW)
        nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        logs[_] = np.log(nrm[:, 0, 0] + 1e-300)
        v /= (nrm + 1e-300)

    return logs[L // 2:].mean(axis=0).reshape(SS.shape)


def _one(seed, A, ss, sn, L, F, sat, init):
    return growth_field(A, ss, sn, L, F, seed, sat=sat, init=init)


def mean_field(pool, A, ss, sn, L, F, S, sat=1.0, init="ones"):
    """Mean growth field over S realizations, parallel over realizations."""
    f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F, sat=sat, init=init)
    return np.mean(pool.map(f, range(S)), axis=0)


def crossings(ss, g):
    """sigma_self values where the 1-D growth curve changes sign."""
    s = np.sign(g)
    idx = np.where(np.diff(s) != 0)[0]
    return [round(float(0.5 * (ss[i] + ss[i + 1])), 4) for i in idx]


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="verify_results.json")
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    A = next(iter(lb.load_repo_pairs().values()))[0]
    mu = lb.mu_max(A)
    F, L = 6, 160
    S = 8 if a.quick else 64
    res = 80 if a.quick else 200
    out = dict(mu_max=float(mu), F=F, L=L, S=S, res=res, quick=a.quick)
    print(f"verify: mu_max={mu:.4f} F={F} L={L} S={S} res={res} "
          f"procs={a.procs}", flush=True)

    # ---- Q0 fidelity -------------------------------------------------------
    ss_t = np.linspace(0.02, 1.8, 24)
    sn_t = np.linspace(0.0, 1.6 / mu, 24)
    ours = growth_field(A, ss_t, sn_t, 40, F, 3)
    ref = REFERENCE(A, ss_t, sn_t, 0.0, 40, F, 3)
    dev = float(np.abs(ours - ref).max())
    print(f"\nQ0 fidelity: max|ours - reference| = {dev:.3e}", flush=True)
    assert dev < 1e-12, f"reimplementation diverges from validated code ({dev})"
    out["q0_max_deviation"] = dev

    pool = Pool(a.procs)

    # ---- Q1 rays -----------------------------------------------------------
    print("\nQ1 rays: is it a crossover at all sigma_n?", flush=True)
    ss = np.linspace(0.02, 3.0, res)
    rays = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
    q1 = []
    for snv in rays:
        t0 = time.time()
        g = mean_field(pool, A, ss, np.array([snv]), L, F, S)[:, 0]
        pred = float(np.sqrt(1 - mu ** 2 * snv ** 2)) if mu * snv < 1 else None
        cr = crossings(ss, g)
        q1.append(dict(sigma_n=snv, conic_sigma_s=pred, crossings=cr,
                       chi_max=float(g.max()), chi_at_pred=(
                           float(np.interp(pred, ss, g)) if pred else None)))
        print(f"  sn={snv:.2f}  conic predicts ss={str(pred)[:6]:>6s}  "
              f"crossings={cr}  max chi*={g.max():+.4f}  ({time.time()-t0:.0f}s)",
              flush=True)
    out["q1_rays"] = q1

    # ---- Q2 widened window -------------------------------------------------
    print("\nQ2 window: widen past sigma_s=1.8", flush=True)
    ss_w = np.linspace(0.02, 6.0, res)
    sn_w = np.linspace(0.0, 0.6, res)
    gw = mean_field(pool, A, ss_w, sn_w, L, F, S)
    b = sign_boundary(gw)
    q2 = dict(ss_max=6.0, sn_max=0.6, px=int(b.sum()),
              frac_positive=float((gw > 0).mean()))
    if b.any():
        D, r2 = box_count_dimension(b)
        yy, xx = np.where(b)
        q2.update(D=float(D), r2=float(r2),
                  ss_range=[float(ss_w[yy.min()]), float(ss_w[yy.max()])],
                  sn_range=[float(sn_w[xx.min()]), float(sn_w[xx.max()])],
                  touches_top_edge=bool(yy.max() >= len(ss_w) - 2))
    print(f"  {q2}", flush=True)
    out["q2_window"] = q2

    # ---- Q3 saturation sweep ----------------------------------------------
    print("\nQ3 saturation: phi_a(x)=a*tanh(x/a), a=1 -> linear", flush=True)
    q3 = []
    for sat in [1.0, 2.0, 4.0, 8.0, "sublinear", None]:
        t0 = time.time()
        g = mean_field(pool, A, ss, np.array([0.0]), L, F, S, sat=sat)[:, 0]
        cr = crossings(ss, g)
        q3.append(dict(sat=("linear" if sat is None else sat), crossings=cr,
                       chi_max=float(g.max())))
        print(f"  a={str(sat):>6s}  crossings={cr}  max chi*={g.max():+.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    out["q3_saturation"] = q3
    out["q3_note"] = ("linear must cross at sigma_s=1 (conic at sn=0), shifted "
                      "up by the finite-width correction 1+1/(2F)=1.083 at F=6")

    # ---- Q4 initialization -------------------------------------------------
    print("\nQ4 init: does H0 matter?", flush=True)
    q4 = []
    for init in ["ones", "randn", "small"]:
        g = mean_field(pool, A, ss, np.array([0.0]), L, F, S, init=init)[:, 0]
        cr = crossings(ss, g)
        q4.append(dict(init=init, crossings=cr, chi_max=float(g.max())))
        print(f"  init={init:>6s}  crossings={cr}  max chi*={g.max():+.4f}",
              flush=True)
    out["q4_init"] = q4

    pool.close(); pool.join()
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
