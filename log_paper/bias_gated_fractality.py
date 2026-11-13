#!/usr/bin/env python3
"""
C3 (LoG headline): is the fractal frontier BIAS-GATED on graphs?

Claim under test. In the zero-bias two-weight MPNN
    H <- tanh(sigma_s H W_s + sigma_n A H W_n)
the fixed point is the ORIGIN, where tanh'(0)=1. The tangent (chi*) boundary
therefore coincides exactly with the linear boundary
sigma_s^2 + mu_max(A)^2 sigma_n^2 = 1 -- a smooth conic. Saturation only bounds
the amplitude ABOVE that boundary (bounded chaos), so the transition is a smooth
crossover and strict ridge extraction returns no stable ridge points.

Turning on a bias (sigma_b > 0) moves the fixed point OFF the origin. Now
E[tanh'(z*)^2] < 1 varies over the plane with the realized pre-activations, so
the zero-locus is no longer a conic and can in principle roughen.

PREDICTION: box dimension D of the chi*=0 locus is ~1 (smooth) at sigma_b=0 and
RISES with sigma_b. If it does not, the fractal frontier does not transfer to
graph propagation and the mechanism above is why.

Protocol (matches fractal_frontier.py, whose box-counter is validated by
--selftest against circle/Koch/noise BEFORE any network run):
  * SHARED standard-normal weights per layer, RESCALED per cell, so the growth
    field is a continuous deterministic function of (sigma_s, sigma_n) and its
    zero-locus is a genuine finite-width curve rather than sampling noise;
  * one independent weight realization per SEED -> one D per seed -> bootstrap
    CI across seeds. Overlapping CIs between sigma_b levels = not resolved;
  * a NOISE NULL (independent draws per cell) upper-bounds D at ~2.

Usage:
  python bias_gated_fractality.py --pilot            # local CPU sanity pass
  python bias_gated_fractality.py --full --gpu 2     # the cluster: paper resolution
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractal_frontier import box_count_dimension, sign_boundary  # validated counter
import linear_boundary as lb                                     # repo pairs, mu_max

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")       # cp1252 consoles: no Greek letters


# =============================================================================
# tangent (chi*) growth field on the (sigma_self, sigma_neighbor) plane
# =============================================================================
def tangent_growth_grid(A, ss_grid, sn_grid, sb, L, F, seed, independent=False,
                        S=1):
    """Top tangent Lyapunov exponent of the two-weight tanh MPNN with bias scale
    `sb`, over the (sigma_self, sigma_neighbor) grid. Returns (ni, nj) field;
    field > 0 chaotic, < 0 ordered, zero-locus = the boundary we box-count.

    Weights are drawn ONCE PER LAYER and shared across every cell, then scaled
    per cell by (sigma_s, sigma_n) -- the fractal-faithful path. `independent`
    draws fresh weights per cell instead (the noise null).

    `S` averages the growth FIELD over S independent weight realizations. This
    suppresses quenched realization variance without smoothing the boundary
    itself (each realization shares weights across cells, so each contributes a
    continuous field). S is the knob the convergence diagnostic sweeps: a
    boundary that is merely noisy flattens toward D=1 as S grows, a genuinely
    rough one does not.

    The bias enters the FORWARD pass only; it is absent from the tangent
    recursion. That is exactly the mechanism under test: the bias acts purely by
    moving the fixed point off the origin and thereby depressing tanh'(z*)^2.
    """
    if S > 1:
        return np.mean([tangent_growth_grid(A, ss_grid, sn_grid, sb, L, F,
                                            seed=seed * 1009 + r,
                                            independent=independent, S=1)
                        for r in range(S)], axis=0)
    n = A.shape[0]
    SS, SN = np.meshgrid(ss_grid, sn_grid, indexing="ij")
    ss, sn = SS.ravel(), SN.ravel()
    nc = ss.size
    ss_ = (ss / np.sqrt(F)).reshape(nc, 1, 1)
    sn_ = (sn / np.sqrt(F)).reshape(nc, 1, 1)

    rng = np.random.default_rng(seed)
    H = np.ones((nc, n, F))                            # repo all-one init
    v = rng.standard_normal((nc, n, F))
    v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)

    logs = np.zeros((L, nc))
    for ell in range(L):
        if independent:                                # noise null
            Ws = rng.standard_normal((nc, F, F))
            Wn = rng.standard_normal((nc, F, F))
            bs = rng.standard_normal((nc, 1, F))
            HW = np.einsum("bnf,bfg->bng", H, Ws, optimize=True)
            AHW = np.einsum("bnf,bfg->bng", np.einsum("mn,bnf->bmf", A, H,
                                                      optimize=True), Wn, optimize=True)
        else:                                          # shared weights, rescaled
            Ws = rng.standard_normal((F, F))
            Wn = rng.standard_normal((F, F))
            bs = rng.standard_normal((1, F))
            HW = np.einsum("bnf,fg->bng", H, Ws, optimize=True)
            AHW = np.einsum("bnf,fg->bng", np.einsum("mn,bnf->bmf", A, H,
                                                     optimize=True), Wn, optimize=True)
        Z = ss_ * HW + sn_ * AHW + sb * bs
        H = np.tanh(Z)
        Tp = 1.0 - H ** 2                              # tanh'(Z)

        Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
        if independent:
            vW = np.einsum("bnf,bfg->bng", v, Ws, optimize=True)
            AvW = np.einsum("bnf,bfg->bng", Av, Wn, optimize=True)
        else:
            vW = np.einsum("bnf,fg->bng", v, Ws, optimize=True)
            AvW = np.einsum("bnf,fg->bng", Av, Wn, optimize=True)
        v = Tp * (ss_ * vW + sn_ * AvW)
        nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        logs[ell] = np.log(nrm[:, 0, 0] + 1e-300)
        v /= (nrm + 1e-300)

    half = L // 2                                      # drop the transient
    return logs[half:].mean(axis=0).reshape(SS.shape)


# =============================================================================
# per-seed box dimension + bootstrap CI across seeds
# =============================================================================
def boot_ci(vals, n_boot=10000, seed=0):
    """Percentile bootstrap CI for the mean of `vals` (resampling seeds)."""
    v = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def measure(A, ss_grid, sn_grid, sb, L, F, seeds, independent=False, S=1):
    """One box dimension per seed -> (mean, lo, hi, per-seed D, per-seed R2)."""
    Ds, r2s = [], []
    for s in seeds:
        g = tangent_growth_grid(A, ss_grid, sn_grid, sb, L, F, seed=s,
                                independent=independent, S=S)
        if np.sign(g).min() == np.sign(g).max():
            # boundary not inside the window: D is undefined, not zero
            Ds.append(np.nan); r2s.append(np.nan); continue
        D, r2 = box_count_dimension(sign_boundary(g))
        Ds.append(D); r2s.append(r2)
    Ds = np.array(Ds, float)
    if np.isnan(Ds).all():
        return np.nan, np.nan, np.nan, Ds, np.array(r2s, float)
    m, lo, hi = boot_ci(Ds[~np.isnan(Ds)])
    return m, lo, hi, Ds, np.array(r2s, float)


def run(pilot, outdir, gpu=None):
    os.makedirs(outdir, exist_ok=True)
    if pilot:
        res, L, F, sb_vals, seeds = 96, 60, 6, [0.0, 0.1, 0.3, 0.6], list(range(4))
    else:
        res, L, F, sb_vals, seeds = 240, 160, 6, [0.0, 0.05, 0.1, 0.2, 0.4, 0.8], \
            list(range(8))

    pairs = lb.load_repo_pairs()
    label, (A, _Ab, _er) = next(iter(pairs.items()))   # repo pair, n=8
    mu = lb.mu_max(A)
    # window: the zero-bias ellipse sigma_s^2 + mu^2 sigma_n^2 = 1 must sit inside
    ss_grid = np.linspace(0.02, 1.8, res)
    sn_grid = np.linspace(0.0, 1.6 / mu, res)

    print(f"=== C3 bias-gated fractality ({'PILOT' if pilot else 'FULL'}) ===")
    print(f"graph={label}  n={A.shape[0]}  mu_max={mu:.3f}  "
          f"zero-bias sn_crit=1/mu={1/mu:.3f}")
    print(f"res={res} L={L} F={F} seeds={len(seeds)} sigma_b={sb_vals}")
    print(f"window: sigma_self[{ss_grid[0]:.2f},{ss_grid[-1]:.2f}] "
          f"sigma_neighbor[{sn_grid[0]:.2f},{sn_grid[-1]:.2f}]\n")

    print(f"{'sigma_b':>8s} {'D':>7s} {'95% CI':>18s} {'R2':>6s}  per-seed D")
    rows = []
    for sb in sb_vals:
        m, lo, hi, Ds, r2s = measure(A, ss_grid, sn_grid, sb, L, F, seeds)
        rows.append(dict(sigma_b=sb, D=m, lo=lo, hi=hi,
                         r2=float(np.nanmean(r2s)), per_seed=Ds.tolist()))
        print(f"{sb:8.2f} {m:7.3f} [{lo:7.3f},{hi:7.3f}] "
              f"{np.nanmean(r2s):6.3f}  {['%.3f' % x for x in Ds]}")

    mn, nlo, nhi, nDs, _ = measure(A, ss_grid, sn_grid, 0.0, L, F, seeds,
                                   independent=True)
    print(f"{'NULL':>8s} {mn:7.3f} [{nlo:7.3f},{nhi:7.3f}]        "
          f"  (independent per-cell draws; upper bound ~2)")

    # verdict: does D rise with sigma_b beyond seed noise?
    base, top = rows[0], rows[-1]
    if np.isnan(base["D"]) or np.isnan(top["D"]):
        verdict = "UNDEFINED (boundary left the window at some sigma_b)"
    elif top["lo"] > base["hi"]:
        verdict = (f"BIAS-GATED: D rises {base['D']:.3f} -> {top['D']:.3f} with "
                   f"non-overlapping 95% CIs")
    elif base["lo"] > top["hi"]:
        verdict = (f"INVERTED: D FALLS {base['D']:.3f} -> {top['D']:.3f} "
                   f"(bias smooths, does not roughen)")
    else:
        verdict = (f"NOT RESOLVED: CIs overlap ({base['D']:.3f} vs {top['D']:.3f}) "
                   f"-- report as unresolved, do not quote point estimates")
    print(f"\nVERDICT: {verdict}")

    out = dict(mode="pilot" if pilot else "full", graph=label, mu_max=mu,
               res=res, L=L, F=F, seeds=seeds, rows=rows,
               noise_null=dict(D=mn, lo=nlo, hi=nhi), verdict=verdict)
    p = os.path.join(outdir, f"c3_bias_{'pilot' if pilot else 'full'}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", p)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--out", default="c3_out")
    args = ap.parse_args()
    if not (args.pilot or args.full):
        ap.error("choose --pilot or --full")
    run(pilot=args.pilot, outdir=args.out, gpu=args.gpu)
