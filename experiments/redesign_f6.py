#!/usr/bin/env python3
"""
W4 redesign -- build Family I directly at F = 6 with 512 seeds.

Required by experiments/PREREG_identifiability_amendment2.md:
  * mean field is the WRONG design law at F = 6 (its bias is shape-dependent, and the
    member ordering by E[phi'^2] reshuffles between graphs);
  * the +-0.5% tolerance is BELOW the resolution of a 64-seed estimate (per-seed sd of
    E[phi'^2] is 5.19% of mean => SE = 0.649% at n = 64).  n >= 431 is needed; we use 512.

Tolerances are UNCHANGED.  Only the design law and the seed budget change.

Two stages:
  --screen  mean-field pre-filter to a manageable pool, then measure E and CV at F = 6
            with S = 512 on the design graph.
  --select  choose 5 members with matched MEASURED E and maximal CV spread, then verify
            V1/V2 on all four graphs at S = 512.

Neither stage reads chi*.

SPEED.  A single-cell run wastes the batch dimension of growth_field_mix.  Here the batch
indexes INDEPENDENT REALIZATIONS instead -- fresh weights per batch element -- which is
the same estimator with a different RNG stream, ~100x faster.  `--validate` checks it
against the canonical per-seed path before it is used for anything.

Usage:
    python experiments/redesign_f6.py --validate
    python experiments/redesign_f6.py --screen --pool 200 --S 512
    python experiments/redesign_f6.py --select --S 512
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

from e10_identifiability import (SIGMA_S_OP, TOL_E_REL, VOID_CORR,  # noqa: E402
                                     graph_bank, growth_field_mix)
from identifiability import candidates, MIN_CV_SPREAD, MIN_MEMBERS  # noqa: E402

F_DEF, L_DEF, S_DEF = 6, 160, 512


def state_moments(A, ss, sn, L, F, seed, a, b, S):
    """Pooled E[phi'(Z)] and E[phi'(Z)^2] over late layers x coordinates x S independent
    realizations, at a single (sigma_s, sigma_n) cell.

    The batch dimension indexes realizations with independent per-realization weights --
    the same estimator growth_field_mix computes one seed at a time.
    """
    a = np.asarray(a, float)[:, None, None, None]
    b = np.asarray(b, float)[:, None, None, None]
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    H = np.ones((S, n, F))
    ss_ = ss / np.sqrt(F)
    sn_ = sn / np.sqrt(F)
    s1 = s2 = 0.0
    cnt = 0
    per_real = np.zeros(S)
    for ell in range(L):
        Ws = rng.standard_normal((S, F, F))
        Wn = rng.standard_normal((S, F, F))
        HW = np.einsum("bnf,bfg->bng", H, Ws, optimize=True)
        AHW = np.einsum("bnf,bfg->bng",
                        np.einsum("mn,bnf->bmf", A, H, optimize=True), Wn, optimize=True)
        Z = ss_ * HW + sn_ * AHW                    # sigma_b = 0
        T = np.tanh(Z[None, ...] / b)
        H = np.sum(a * b * T, axis=0)
        Tp = np.sum(a * (1.0 - T ** 2), axis=0)
        if ell >= L // 2:
            s1 += Tp.sum()
            s2 += (Tp ** 2).sum()
            cnt += Tp.size
            per_real += (Tp ** 2).mean(axis=(1, 2))
    m1, m2 = s1 / cnt, s2 / cnt
    cv = float(np.sqrt(max(m2 - m1 ** 2, 0.0)) / m1)
    return float(m2), cv, per_real / (L - L // 2)


def _cell(A):
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    return np.array([SIGMA_S_OP]), np.array([1.0 / (2.0 * mu)]), mu


def validate(F, L):
    """The batched estimator must agree with the canonical per-seed path within SE."""
    print("=== validate the batched estimator against the canonical path ===")
    bank = graph_bank()
    fails = []
    for glab, A in bank[:2]:
        ss, sn, mu = _cell(A)
        can = [growth_field_mix(A, ss, sn, L, F, s, [1.0], [1.0], collect_state=True)[2]
               for s in range(96)]
        can_m, can_se = float(np.mean(can)), float(np.std(can, ddof=1) / np.sqrt(96))
        bat_m, bat_cv, per = state_moments(A, ss[0], sn[0], L, F, 12345, [1.0], [1.0], 96)
        bat_se = float(np.std(per, ddof=1) / np.sqrt(96))
        se = np.hypot(can_se, bat_se)
        ok = abs(can_m - bat_m) < 3 * se
        fails.append(not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {glab:<16} canonical {can_m:.5f} +-{can_se:.5f}"
              f"   batched {bat_m:.5f} +-{bat_se:.5f}   |diff| = {abs(can_m-bat_m):.5f}"
              f" vs 3 SE = {3*se:.5f}")
    print("\nVALIDATE: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def screen(pool_n, S, F, L, outdir):
    """Mean-field pre-filter, then measure E and CV at F = 6 with S seeds."""
    cands = candidates()
    # Keep a wide E band (mean field only orders, it does not transfer) and spread the
    # pool evenly over mean-field CV, which DOES transfer -- Stage A showed CV moving
    # ~170% while E moved ~4%.
    cands.sort(key=lambda c: c["CV"])
    idx = np.linspace(0, len(cands) - 1, pool_n).round().astype(int)
    pool = [cands[i] for i in sorted(set(idx))]

    bank = graph_bank()
    glab, A = bank[0]
    ss, sn, mu = _cell(A)
    print(f"=== SCREEN: {len(pool)} candidates at F={F}, L={L}, S={S} on {glab} "
          f"(mu_max={mu:.3f}) ===", flush=True)
    t0 = time.time()
    recs = []
    for i, c in enumerate(pool):
        E, CV, _ = state_moments(A, ss[0], sn[0], L, F, 777 + i, c["a"], c["b"], S)
        recs.append(dict(a=c["a"], b=c["b"], E_mf=c["E"], CV_mf=c["CV"],
                         E_f6=E, CV_f6=CV))
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"    {i+1}/{len(pool)}  {el:.0f}s  "
                  f"(eta {el/(i+1)*(len(pool)-i-1):.0f}s)", flush=True)
    E = np.array([r["E_f6"] for r in recs])
    C = np.array([r["CV_f6"] for r in recs])
    print(f"  measured at F={F}: E {E.min():.4f}..{E.max():.4f} (span {np.ptp(E):.4f}), "
          f"CV {C.min():.4f}..{C.max():.4f}")
    print(f"  corr(E_mf, E_f6) = {np.corrcoef([r['E_mf'] for r in recs], E)[0,1]:+.3f}"
          f"   corr(CV_mf, CV_f6) = {np.corrcoef([r['CV_mf'] for r in recs], C)[0,1]:+.3f}")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "screen_f6.json")
    json.dump(dict(S=S, F=F, L=L, graph=glab, records=recs), open(path, "w"), indent=1)
    print(f"  wrote {path}  ({time.time()-t0:.0f}s)")
    return 0


def select(S, F, L, outdir):
    """Pick 5 with matched MEASURED E and maximal CV spread; verify on all four graphs."""
    recs = json.load(open(os.path.join(outdir, "screen_f6.json")))["records"]
    print(f"=== SELECT from {len(recs)} screened candidates ===")

    best = None
    for c0 in recs:
        centre = c0["E_f6"]
        band = [c for c in recs
                if abs(c["E_f6"] - centre) <= TOL_E_REL * centre]
        if len(band) < MIN_MEMBERS:
            continue
        band.sort(key=lambda c: c["CV_f6"])
        idx = np.linspace(0, len(band) - 1, MIN_MEMBERS).round().astype(int)
        sel = [band[i] for i in idx]
        rng = sel[-1]["CV_f6"] - sel[0]["CV_f6"]
        if best is None or rng > best[0]:
            best = (rng, centre, sel)

    if best is None:
        print("  NO matched band with >= 5 members exists in the screened pool.")
        print("  -> Report: matched-E families do not exist at F=6 at this tolerance.")
        return 1
    rng_cv, centre, sel = best
    print(f"  band centred at E = {centre:.4f} (+-{100*TOL_E_REL}%), "
          f"CV spread {rng_cv:.4f} (need >= {MIN_CV_SPREAD})")
    for i, c in enumerate(sel):
        print(f"    m{i}  E_f6={c['E_f6']:.4f}  CV_f6={c['CV_f6']:.4f}  "
              f"a={np.round(c['a'],3).tolist()} b={c['b']}")
    if rng_cv < MIN_CV_SPREAD:
        print(f"  -> CV spread {rng_cv:.4f} below {MIN_CV_SPREAD}: FAIL (V1)")

    print(f"\n  -- verify on all four graphs at S={S} (the match must hold simultaneously)")
    ver, ok = [], True
    for glab, A in graph_bank():
        ss, sn, mu = _cell(A)
        Es, CVs = [], []
        for i, c in enumerate(sel):
            E, CV, _ = state_moments(A, ss[0], sn[0], L, F, 4242 + i, c["a"], c["b"], S)
            Es.append(E)
            CVs.append(CV)
            ver.append(dict(graph=glab, member=i, E=E, CV=CV))
        Es = np.array(Es)
        rel = float(np.ptp(Es) / Es.mean())
        good = rel <= 2 * TOL_E_REL
        ok &= good
        print(f"     {glab:<16} E {Es.min():.4f}..{Es.max():.4f} "
              f"= {100*rel:.3f}% of mean -> {'OK' if good else 'FAIL (V1)'}"
              f"   CV {min(CVs):.4f}..{max(CVs):.4f}")

    E = np.array([v["E"] for v in ver])
    C = np.array([v["CV"] for v in ver])
    corr = float(np.corrcoef(E, C)[0, 1])
    good = abs(corr) <= VOID_CORR
    ok &= good
    print(f"     V2: corr(E, CV) = {corr:+.3f} -> {'OK' if good else 'VOID (V2)'}")

    print(f"\n  == REDESIGN VERDICT: {'PASS -- run E10 Stage B' if ok else 'FAIL'} ==")
    path = os.path.join(outdir, "family_f6.json")
    json.dump(dict(S=S, F=F, L=L, centre=centre, cv_spread=rng_cv,
                   passed=bool(ok), corr_E_CV=corr,
                   members=[dict(a=c["a"], b=c["b"], E=c["E_f6"], CV=c["CV_f6"])
                            for c in sel],
                   verification=ver), open(path, "w"), indent=1)
    print(f"  wrote {path}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--S", type=int, default=S_DEF)
    ap.add_argument("--F", type=int, default=F_DEF)
    ap.add_argument("--L", type=int, default=L_DEF)
    ap.add_argument("--out", default=os.path.join(_ROOT, "w4_out"))
    a = ap.parse_args()
    rc = 0
    if a.validate:
        rc |= validate(a.F, a.L)
    if a.screen:
        rc |= screen(a.pool, a.S, a.F, a.L, a.out)
    if a.select:
        rc |= select(a.S, a.F, a.L, a.out)
    if not (a.validate or a.screen or a.select):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
