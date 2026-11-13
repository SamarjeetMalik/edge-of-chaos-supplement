#!/usr/bin/env python3
"""
Figure data for an earlier short version.

Two sweeps the cached JSONs do not contain:

  SPECKLE  boundary pixel count and connected-component count of the measured
           chi*=0 locus as S (weight realizations averaged into the field)
           grows, against the ANALYTIC conic's pixel/component count on the
           identical grid. If the excess in D were geometry, pixel and
           component counts would not fall toward the analytic values; they do.

  GATING   the level set restricted to cells whose growth rate is resolvable,
           |g| > z * SE(g), across widths F. If the boundary is real, gating
           should thin it; if the boundary sits inside its own noise floor,
           gating empties it. Width is the knob that should rescue it.

Both reuse the validated pipeline unchanged: tangent_growth_grid from
bias_gated_fractality (shared weights per layer, rescaled per cell) and
box_count_dimension / sign_boundary from fractal_frontier, whose counter is
calibrated by `fractal_frontier.py --selftest` against circle/Koch/noise.

Usage:
  python figure_data.py --smoke     # tiny, validates the path
  python figure_data.py --full      # the numbers that go in the paper
"""
import argparse, json, os, sys, time

import numpy as np
from scipy import ndimage

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "log_paper"))

from fractal_frontier import box_count_dimension, sign_boundary
import linear_boundary as lb
from bias_gated_fractality import tangent_growth_grid

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

_CONN8 = np.ones((3, 3), int)


def n_components(boundary):
    """Connected components of the boundary pixel set, both conventions.

    4-connectivity (scipy's default) is what log_paper/FINDINGS.md reports, so
    it is the one quoted in the paper; 8-connectivity is recorded alongside it
    because a level set traced by sign changes has genuine diagonal adjacency
    and 4-connectivity therefore over-fragments a real curve. The analytic conic
    is a single component under both, so the comparison is unaffected -- but the
    measured counts differ (e.g. 60 vs 44 at S=1) and the convention must be
    stated wherever a component count is."""
    return (int(ndimage.label(boundary)[1]),
            int(ndimage.label(boundary, structure=_CONN8)[1]))


def analytic_conic(ss_grid, sn_grid, mu):
    """The true zero-bias boundary sigma_s^2 + mu^2 sigma_n^2 = 1 as a sign
    field on the identical grid, through the identical boundary path."""
    SS, SN = np.meshgrid(ss_grid, sn_grid, indexing="ij")
    return SS ** 2 + mu ** 2 * SN ** 2 - 1.0


def gated_boundary(g_mean, g_se, z):
    """Sign-change boundary restricted to RESOLVED cells. A cell counts as
    ordered/chaotic only when |g| > z*SE; unresolved cells get sign 0 and can
    never contribute a boundary. z=0 recovers the ungated level set."""
    s = np.sign(g_mean)
    if z > 0:
        s = np.where(np.abs(g_mean) > z * g_se, s, 0.0)
    b = np.zeros(s.shape, bool)
    opp_v = s[:-1, :] * s[1:, :] < 0
    opp_h = s[:, :-1] * s[:, 1:] < 0
    b[:-1, :] |= opp_v
    b[1:, :] |= opp_v
    b[:, :-1] |= opp_h
    b[:, 1:] |= opp_h
    return b


def field_moments(A, ss_grid, sn_grid, L, F, seeds):
    """Mean growth field and its per-cell standard error over `seeds`.

    Accumulates running sums rather than materializing every field: peak memory
    is O(1) in the number of realizations, not O(S). At res=96 the per-layer
    working set is already a few MiB per field, and holding 32 of them was
    enough to exhaust this machine."""
    n, s1, s2 = 0, None, None
    for sd in seeds:
        g = tangent_growth_grid(A, ss_grid, sn_grid, 0.0, L, F, seed=sd)
        if s1 is None:
            s1, s2 = np.zeros_like(g), np.zeros_like(g)
        s1 += g
        s2 += g * g
        n += 1
    mean = s1 / n
    if n < 2:
        return mean, np.zeros_like(mean)
    var = np.maximum((s2 - n * mean * mean) / (n - 1), 0.0)
    return mean, np.sqrt(var / n)


def describe(boundary):
    if not boundary.any():
        return dict(D=float("nan"), r2=float("nan"), px=0, comps=0, comps8=0)
    D, r2 = box_count_dimension(boundary)
    c4, c8 = n_components(boundary)
    return dict(D=float(D), r2=float(r2), px=int(boundary.sum()),
                comps=c4, comps8=c8)


def run(smoke, outdir):
    os.makedirs(outdir, exist_ok=True)
    pairs = lb.load_repo_pairs()
    label, (A, _Ab, _er) = next(iter(pairs.items()))
    mu = lb.mu_max(A)

    if smoke:
        res_sp, L_sp, S_vals = 48, 40, [1, 4]
        res_gt, L_gt, F_vals, S_gt = 40, 30, [6, 16], 4
    else:
        res_sp, L_sp, S_vals = 96, 160, [1, 8, 32]
        res_gt, L_gt, F_vals, S_gt = 72, 60, [6, 16, 48], 6

    print(f"=== figure data ({'SMOKE' if smoke else 'FULL'}) ===")
    print(f"graph={label} n={A.shape[0]} mu_max={mu:.3f}\n")

    # ---------------- speckle: does the excess behave like geometry? --------
    ss = np.linspace(0.02, 1.8, res_sp)
    sn = np.linspace(0.0, 1.6 / mu, res_sp)
    an = describe(sign_boundary(analytic_conic(ss, sn, mu)))
    print(f"SPECKLE  res={res_sp} L={L_sp} F=6")
    print(f"  ANALYTIC conic: D={an['D']:.3f}  px={an['px']}  comps={an['comps']}")
    print(f"  {'S':>3s} {'D':>7s} {'px':>7s} {'comps':>6s}   (target: "
          f"px={an['px']}, comps={an['comps']})")

    speckle = []
    for S in S_vals:
        t0 = time.time()
        g, _se = field_moments(A, ss, sn, L_sp, 6, range(S))
        d = describe(sign_boundary(g))
        d.update(S=S, secs=round(time.time() - t0, 1))
        speckle.append(d)
        print(f"  {S:3d} {d['D']:7.3f} {d['px']:7d} {d['comps']:6d}   "
              f"({d['secs']}s)")

    # ---------------- gating: is the boundary resolvable at all? ------------
    ss_g = np.linspace(0.02, 1.8, res_gt)
    sn_g = np.linspace(0.0, 1.6 / mu, res_gt)
    print(f"\nGATING  res={res_gt} L={L_gt} S={S_gt} realizations")
    print(f"  {'F':>3s} {'z':>3s} {'D':>7s} {'px':>7s} {'comps':>6s}")

    gating = []
    for F in F_vals:
        t0 = time.time()
        gm, se = field_moments(A, ss_g, sn_g, L_gt, F, range(S_gt))
        secs = round(time.time() - t0, 1)
        for z in (0, 1):
            d = describe(gated_boundary(gm, se, z))
            d.update(F=F, z=z, secs=secs if z == 0 else 0.0)
            gating.append(d)
            print(f"  {F:3d} {z:3d} {d['D']:7.3f} {d['px']:7d} {d['comps']:6d}"
                  + (f"   ({secs}s)" if z == 0 else ""))

    # ---------------- verdicts ---------------------------------------------
    px_falls = speckle[-1]["px"] < speckle[0]["px"]
    comps_falls = speckle[-1]["comps"] < speckle[0]["comps"]
    v_speckle = ("SPECKLE: px {} -> {} and comps {} -> {} as S {} -> {}; "
                 "analytic px={} comps={}. {}").format(
        speckle[0]["px"], speckle[-1]["px"], speckle[0]["comps"],
        speckle[-1]["comps"], S_vals[0], S_vals[-1], an["px"], an["comps"],
        "Excess is realization variance, not geometry."
        if (px_falls and comps_falls) else "Excess does NOT behave like variance.")

    emptied = [g for g in gating if g["z"] == 1 and g["px"] < 0.2 *
               next(h["px"] for h in gating if h["z"] == 0 and h["F"] == g["F"])]
    v_gating = ("GATING: level set collapses at z=1 for F={} -- width does not "
                "rescue resolvability.".format([g["F"] for g in emptied])
                if len(emptied) == len(F_vals) else
                "GATING: level set survives z=1 at some widths; boundary is "
                "resolvable there.")
    print(f"\n{v_speckle}\n{v_gating}")

    out = dict(mode="smoke" if smoke else "full", graph=label, mu_max=float(mu),
               speckle=dict(res=res_sp, L=L_sp, F=6, analytic=an, rows=speckle),
               gating=dict(res=res_gt, L=L_gt, S=S_gt, rows=gating),
               verdict_speckle=v_speckle, verdict_gating=v_gating)
    p = os.path.join(outdir, f"figure_data_{'smoke' if smoke else 'full'}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", p)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    if not (a.smoke or a.full):
        ap.error("choose --smoke or --full")
    run(smoke=a.smoke, outdir=os.path.join(_HERE, a.out))
