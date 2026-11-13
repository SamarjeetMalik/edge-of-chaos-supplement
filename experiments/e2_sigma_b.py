#!/usr/bin/env python3
"""
E2 / W5 -- C_ind at sigma_b > 0, where C_lin does not exist.

The backbone's single largest self-declared limitation (s.12): "sigma_b = 0 throughout:
a nonzero bias removes the origin as a fixed point and Proposition 1 does not apply, so
nothing here speaks to that case."  C_ind never used the origin -- it solves for the fixed
point the recursion actually reaches -- so it is defined exactly where C_lin is not.

THE APPARENT TENSION, AND ITS RESOLUTION.
an internal note s.6 derives that the sigma_b term **cancels exactly** in the node-difference SDE
(eq. 25-26): the same bias b^(l) is added to every node, so it is common-mode and drops
out of any node difference.  C_ind says the crossing **moves** with sigma_b.  Both are
true, and they are not about the same channel:

  * ADDITIVE channel -- bias enters each node embedding identically, so it cancels in
    node differences and in the tangent recursion.  This is the internal note s.6's cancellation, and
    it is exact.
  * MULTIPLICATIVE channel -- bias inflates the state magnitude q*, which depresses
    phi'(Z), which is a multiplicative factor in the tangent map.  This is C_ind's route,
    and it survives.

The repository's own reference implementation already encodes this, and says so:
`log_paper/bias_gated_fractality.tangent_growth_grid` -- "The bias enters the FORWARD pass
only; it is absent from the tangent recursion. That is exactly the mechanism under test:
the bias acts purely by moving the fixed point off the origin and thereby depressing
tanh'(z*)^2."  So the internal note s.6 closes the additive route; C_ind uses the multiplicative one.
**No contradiction. Two channels, one closed, one open.**  H1-H3 below test it.

Predictions to beat (iclr_paper/FINDING_meanfield_sees_no_displacement.md, tanh):
    sigma_b   0      0.05     0.1      0.3      0.6
    C_ind   =C_lin  1.0050  1.0836   1.3029   1.5386

Usage:
    python experiments/e2_sigma_b.py --selftest
    python experiments/e2_sigma_b.py --smoke
    python experiments/e2_sigma_b.py --full --procs 72 --out e2_out
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import types
from functools import partial
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "sweeps"))
sys.path.insert(0, os.path.join(_ROOT, "log_paper"))
sys.path.insert(0, os.path.join(_ROOT, "theory"))

if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _m = types.ModuleType("matplotlib"); _m.use = lambda *a, **k: None
    _p = types.ModuleType("matplotlib.pyplot")
    _p.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _m.pyplot = _p
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _m, _p

from bias_gated_fractality import tangent_growth_grid as REFERENCE  # noqa: E402
from verify import growth_field  # noqa: E402
from kronecker_spread import graph_zoo  # noqa: E402
from induced_boundary import ACTIVATIONS, g_critical, sigma_s_on_ray, \
    sigma_s_on_ray_fw, fixed_point_qz, gauss  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
SIGMA_B = [0.0, 0.05, 0.1, 0.3, 0.6]
F_DEF, L_DEF, S_DEF, RES = 6, 160, 8, 120
C1_A = 0.5632                       # finite-width law, boundary_extensions.py.
#                                   UNUSED since 2026-08-29: kept for provenance
#                                   only. Do NOT reintroduce `s * (1 + C1_A/F)` --
#                                   that scales the crossing, not the conic radius.
#                                   Use induced_boundary.sigma_s_on_ray_fw.
MIN_FREE_GB = 5.0


def _one(seed, A, ss, sn, L, F, sb):
    return growth_field(A, ss, sn, L, F, seed, sat=1.0, init="ones", sb=sb)


def crossings(ss, g):
    idx = np.where(np.diff(np.sign(g)) != 0)[0]
    return [float(0.5 * (ss[i] + ss[i + 1])) for i in idx]


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan"),
                float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def c_ind_prediction(sb, act="tanh", F=F_DEF):
    """C_ind's predicted crossing on the graph-active ray, and with the width law."""
    phi, dphi = ACTIVATIONS[act]
    g = g_critical(phi, dphi, sigma_b=sb)
    s = sigma_s_on_ray(g)
    # SETTLED 2026-08-29. Was `s * fw`, which scales the ray CROSSING; the
    # finite-width law scales the conic RADIUS (CLAIM_LEDGER L5a), so the
    # crossing is sqrt(g*fw^2 - ray_frac^2). Shares one definition with
    # induced_boundary.sigma_s_on_ray_fw so the two cannot drift apart again.
    return g, s, sigma_s_on_ray_fw(g, F)


def q0(A, F):
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss = np.linspace(0.02, 1.8, 24)
    sn = np.linspace(0.0, 1.6 / mu, 24)
    dev = float(np.abs(growth_field(A, ss, sn, 40, F, 3)
                       - REFERENCE(A, ss, sn, 0.0, 40, F, 3)).max())
    assert dev == 0.0, f"not bit-identical to the validated reference ({dev:.3e})"
    return dev


def reconciliation(A, F, L, sbs):
    """H1-H3: bias acts through the STATE, not additively.

    H1  state magnitude mean|Z| RISES with sigma_b
    H2  E[phi'(Z)^2] FALLS with sigma_b        (the multiplicative channel)
    H3  the bias is common-mode across nodes, so it cancels EXACTLY in any node
        difference (the additive channel the internal note s.6 closes) -- checked directly on the
        forward pass, not asserted.
    """
    n = A.shape[0]
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss, sn = 1.5, 1.0 / (2.0 * mu)
    g = ss ** 2 + 0.25                      # gain on the graph-active ray
    phi, _ = ACTIVATIONS["tanh"]
    out = []
    for sb in sbs:
        # Averaged over SEEDS.  A single weight realization is far too noisy to
        # gate a monotonicity claim on -- an earlier version did exactly that and
        # H1/H2 flipped between two runs that differed only in L and sigma_b.
        aZ, d2 = [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            H = np.ones((n, F))
            absZ = dphi2 = 0.0
            cnt = 0
            for ell in range(L):
                Ws = rng.standard_normal((F, F)) / np.sqrt(F)
                Wn = rng.standard_normal((F, F)) / np.sqrt(F)
                b = rng.standard_normal((1, F))
                Z = ss * (H @ Ws) + sn * (A @ H @ Wn) + sb * b
                H = np.tanh(Z)
                if ell >= L // 2:
                    absZ += np.abs(Z).mean()
                    dphi2 += ((1.0 - H ** 2) ** 2).mean()
                    cnt += 1
            aZ.append(absZ / cnt)
            d2.append(dphi2 / cnt)
        # mean-field q*(sigma_b): strictly increasing in sigma_b by construction,
        # since q = g E[phi(sqrt(q) xi)^2] + sigma_b^2 adds sigma_b^2 to the RHS.
        qmf = fixed_point_qz(g, phi, sigma_b=sb)
        out.append(dict(sigma_b=sb,
                        mean_absZ=float(np.mean(aZ)),
                        mean_absZ_se=float(np.std(aZ, ddof=1) / np.sqrt(len(aZ))),
                        E_dphi2=float(np.mean(d2)),
                        E_dphi2_se=float(np.std(d2, ddof=1) / np.sqrt(len(d2))),
                        q_star_meanfield=float(qmf)))

    # H3: rerun the SAME weight stream at two bias scales and compare NODE DIFFERENCES
    # of the pre-activation. The bias term is 1_n (x) b, identical on every node, so
    # every node difference must be bias-independent to machine precision -- at the
    # first layer exactly, and thereafter only insofar as the map stays linear.
    def first_layer_node_diff(sb):
        rng = np.random.default_rng(11)
        H = np.ones((n, F))
        Ws = rng.standard_normal((F, F)) / np.sqrt(F)
        Wn = rng.standard_normal((F, F)) / np.sqrt(F)
        b = rng.standard_normal((1, F))
        Z = ss * (H @ Ws) + sn * (A @ H @ Wn) + sb * b
        return Z - Z.mean(axis=0, keepdims=True)     # node-difference component
    d0 = first_layer_node_diff(0.0)
    d6 = first_layer_node_diff(0.6)
    h3 = float(np.abs(d0 - d6).max())
    return out, h3


def run(bank, sbs, F, L, S, res, procs, outdir):
    os.makedirs(outdir, exist_ok=True)
    free = shutil.disk_usage(outdir).free / 2 ** 30
    print(f"du precheck: {free:.1f} GB free at {outdir}", flush=True)
    assert free >= MIN_FREE_GB, f"too full ({free:.1f} GB)"

    print(f"E2: {len(bank)} graphs x sigma_b {sbs}, F={F} L={L} S={S} res={res}",
          flush=True)
    print("    graph-active ray sigma_n = 1/(2 mu_max); NEVER sigma_n = 0 (trap P1)",
          flush=True)

    print("\n=== Q0 fidelity ===", flush=True)
    for lab, A in bank:
        print(f"  {lab:<16} max|ours - reference| = {q0(A, F):.3e}", flush=True)

    print("\n=== C_ind predictions (graph-independent on the ray) ===", flush=True)
    preds = {}
    for sb in sbs:
        g, s, sfw = c_ind_prediction(sb, "tanh", F)
        preds[sb] = dict(g_crit=g, sigma_s=s, sigma_s_fw=sfw)
        tag = "  (== C_lin, mean field degenerate)" if sb == 0.0 else ""
        print(f"  sigma_b={sb:<5} g_crit={g:>8.4f}  sigma_s={s:>7.4f}  "
              f"with width law {sfw:>7.4f}{tag}", flush=True)

    print("\n=== measured crossings, 8 seed-groups ===", flush=True)
    pool = Pool(procs)
    rows = []
    for lab, A in bank:
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        sn = np.array([1.0 / (2.0 * mu)])
        ss = np.linspace(0.3, 3.0, res)
        print(f"  {lab} (mu_max={mu:.3f})", flush=True)
        for sb in sbs:
            per = []
            for gi, base in enumerate(SEEDS):
                f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F, sb=sb)
                fld = np.mean(pool.map(f, [base * 7919 + r for r in range(S)]), axis=0)
                c = crossings(ss, fld[:, 0])
                per.append(c[0] if c else float("nan"))
            m, lo, hi = boot(per)
            ngood = int(np.isfinite(per).sum())
            p = preds[sb]
            err = (abs(m - p["sigma_s_fw"]) / m * 100
                   if np.isfinite(m) and np.isfinite(p["sigma_s_fw"]) else float("nan"))
            rows.append(dict(graph=lab, mu_max=mu, sigma_b=sb, crossing=m,
                             lo=lo, hi=hi, groups_with_crossing=ngood,
                             pred_fw=p["sigma_s_fw"], rel_err_pct=err))
            print(f"    sb={sb:<5} crossing={m:>7.4f} [{lo:>7.4f},{hi:>7.4f}]  "
                  f"{ngood}/8 groups  pred={p['sigma_s_fw']:>7.4f}  "
                  f"err={err:>6.1f}%", flush=True)
    pool.close()

    print("\n=== reconciliation: which channel does the bias use? ===", flush=True)
    rec, h3 = reconciliation(bank[0][1], F, L, sbs)
    print(f"    {'sigma_b':>8}{'mean|Z|':>11}{'+-SE':>9}{'E[phi^2]':>11}{'+-SE':>9}"
          f"{'q* (MF)':>10}", flush=True)
    for r in rec:
        print(f"    {r['sigma_b']:>8}{r['mean_absZ']:>11.4f}{r['mean_absZ_se']:>9.4f}"
              f"{r['E_dphi2']:>11.4f}{r['E_dphi2_se']:>9.4f}"
              f"{r['q_star_meanfield']:>10.4f}", flush=True)
    # Gate on SE-resolved differences between the extremes, not on point estimates.
    dz = rec[-1]["mean_absZ"] - rec[0]["mean_absZ"]
    sez = np.hypot(rec[-1]["mean_absZ_se"], rec[0]["mean_absZ_se"])
    de = rec[0]["E_dphi2"] - rec[-1]["E_dphi2"]
    see = np.hypot(rec[-1]["E_dphi2_se"], rec[0]["E_dphi2_se"])
    h1 = dz > 2 * sez
    h2 = de > 2 * see
    print(f"    extremes: d(mean|Z|) = {dz:+.4f} +- {sez:.4f}, "
          f"d(E[phi'^2]) = {-de:+.4f} +- {see:.4f}  (gate: 2 SE)", flush=True)
    print(f"    H1 state magnitude rises with sigma_b: {'YES' if h1 else 'NO'}", flush=True)
    print(f"    H2 E[phi'(Z)^2] falls with sigma_b:    {'YES' if h2 else 'NO'}", flush=True)
    print(f"    H3 node differences are bias-free:     max dev {h3:.3e} "
          f"{'(exact -- additive channel cancels, the internal note s.6)' if h3 < 1e-12 else '(NONZERO)'}",
          flush=True)

    ok = [r for r in rows if r["sigma_b"] > 0 and np.isfinite(r["crossing"])]
    med = float(np.median([r["rel_err_pct"] for r in ok])) if ok else float("nan")
    print(f"\n  == E2 VERDICT ==", flush=True)
    print(f"     sigma_b > 0 cells with a measured crossing: {len(ok)}/"
          f"{len([r for r in rows if r['sigma_b'] > 0])}", flush=True)
    print(f"     median |C_ind - measured| / measured = {med:.1f}%", flush=True)
    print(f"     (C_lin is UNDEFINED at every one of these cells -- no origin fixed point)",
          flush=True)

    out = dict(sigma_b=sbs, F=F, L=L, S=S, res=res, seeds=SEEDS,
               predictions={str(k): v for k, v in preds.items()},
               rows=rows, reconciliation=rec, h3_node_diff_dev=h3,
               median_rel_err_pct=med)
    path = os.path.join(outdir, "e2_sigma_b.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\n  wrote {path}", flush=True)
    return 0


def selftest():
    print("=== e2_sigma_b selftest ===")
    fails = []
    bank = graph_zoo()[:1]
    lab, A = bank[0]

    dev = q0(A, F_DEF)
    fails.append(dev != 0.0)
    print(f"  [{'PASS' if dev == 0.0 else 'FAIL'}] Q0 bit-identical to reference ({dev:.3e})")

    g0, s0, _ = c_ind_prediction(0.0)
    ok = not np.isfinite(s0) or abs(g0 - 1.0) < 1e-6
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] sigma_b=0 is degenerate: g_crit={g0:.6f} "
          f"(C_ind == C_lin, mean field sees no displacement)")

    gs = [c_ind_prediction(sb)[0] for sb in (0.1, 0.3, 0.6)]
    ok = all(np.isfinite(g) for g in gs) and gs[0] < gs[1] < gs[2]
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] g_crit rises with sigma_b: "
          f"{[round(g, 4) for g in gs]}")

    rec, h3 = reconciliation(A, F_DEF, 80, [0.0, 0.6])
    ok = h3 < 1e-12
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] H3 bias cancels in node differences exactly "
          f"({h3:.3e}) -- the internal note s.6's additive channel")

    ok = rec[1]["mean_absZ"] > rec[0]["mean_absZ"] and rec[1]["E_dphi2"] < rec[0]["E_dphi2"]
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] H1/H2 bias inflates the state "
          f"({rec[0]['mean_absZ']:.4f} -> {rec[1]['mean_absZ']:.4f}) and depresses "
          f"E[phi'^2] ({rec[0]['E_dphi2']:.4f} -> {rec[1]['E_dphi2']:.4f})")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--graphs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(_ROOT, "e2_out"))
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.smoke or a.full):
        ap.print_help()
        return 0
    zoo = graph_zoo()
    if a.smoke:
        return run(zoo[:2], [0.0, 0.3], F_DEF, 60, 2, 40, a.procs, a.out)
    return run(zoo[:a.graphs], SIGMA_B, F_DEF, L_DEF, S_DEF, RES, a.procs, a.out)


if __name__ == "__main__":
    sys.exit(main())
