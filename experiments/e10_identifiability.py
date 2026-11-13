#!/usr/bin/env python3
"""
E10 -- the identifiability measurement.  Does CV[phi'] move chi* at fixed E[phi'^2]?

Family I (experiments/identifiability.py --design) holds E[phi'^2] fixed to +-0.5% while
CV[phi'] spans 0.174..0.395.  This measures chi* across it.

Pre-registration: experiments/PREREG_identifiability.md + _amendment.md.  Read both.
Family II is INFEASIBLE (max reachable E-spread at matched CV = 0.0341 < 0.05 required);
this script does not attempt it.

GATE ORDER IS LOAD-BEARING.  Family I was designed under mean field, which is biased at
F = 6 (E low ~0.045, CV high ~0.06).  Stage A therefore re-measures E[phi'^2] and CV from
the MEASURED state law and re-checks V1/V2 there.  **If V1 fails, the family is void and
this script exits WITHOUT computing chi*** -- the matching is the whole experiment, and a
chi* number from an unmatched family is worse than no number.

Widening beyond report s.7.1: Table 5 is one operating point on ONE graph.  This runs the
same operating point on four graphs spanning the regularity ratio r = dbar/mu_max.

the cluster notes: no internet (graphs are graph6-embedded), no matplotlib (stubbed below, guarding
on sys.modules first -- a stub's __spec__ is None and find_spec raises ValueError on it),
no SLURM (use CUDA_VISIBLE_DEVICES + tmux), NAS at 95-96% (du precheck, JSON summary only).

Usage on the cluster:
    source $ENV_ROOT/env.sh
    source $ENV_ROOT/.venv/bin/activate
    cd $PROJECT
    tmux new -s e10
    python experiments/e10_identifiability.py --selftest
    python experiments/e10_identifiability.py --full --procs 72 --out $PROJECT/e10_out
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
sys.path.insert(0, os.path.join(_ROOT, "log_paper"))   # the reference implementation

# Stub matplotlib BEFORE importing linear_boundary / bias_gated_fractality, which import
# it at module scope for plotting helpers we never call.  Guard on sys.modules first.
if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _mpl = types.ModuleType("matplotlib")
    _mpl.use = lambda *a, **k: None
    _plt = types.ModuleType("matplotlib.pyplot")
    _plt.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _mpl.pyplot = _plt
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _mpl, _plt

import networkx as nx  # noqa: E402
from bias_gated_fractality import tangent_growth_grid as REFERENCE  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]      # house protocol, fixed
SIGMA_S_OP = 1.5                              # report Table 5 operating point
F_DEF, L_DEF, S_DEF = 6, 160, 32
TOL_E_REL, VOID_CORR = 0.005, 0.7             # PREREG s.4 / V2
MIN_FREE_GB = 5.0

# Four graphs spanning the regularity ratio r = dbar/mu_max, graph6-embedded.
GRAPHS = [
    ("MUTAG-0", 'PhEGOC@CG?_@?@?G_?O?@??G'),                 # r = 0.910
    ("IMDB-BINARY-0", 'SXij`@ajDWeO[hGOKSPAAK``aabDDJdL{'),  # r = 0.802
    ("star-n26", 'Y{aG?????????????????????'),               # r = 0.385, built below
    ("cycle-n24", None),                                     # r = 1.000, built below
]


def graph_bank():
    out = []
    for lab, g6 in GRAPHS:
        if lab == "star-n26":
            A = nx.to_numpy_array(nx.star_graph(25))
        elif lab == "cycle-n24":
            A = nx.to_numpy_array(nx.cycle_graph(24))
        else:
            A = nx.to_numpy_array(nx.from_graph6_bytes(g6.encode()))
        out.append((lab, A))
    return out


# =============================================================================
# the field, with a mixture-activation hook.  Structurally identical to
# sweeps/verify.growth_field so that a=[1], b=[1] reproduces the
# validated tanh path bit-for-bit -- asserted in Q0b.
# =============================================================================
def growth_field_mix(A, ss_grid, sn_grid, L, F, seed, a, b, collect_state=False):
    """Top tangent Lyapunov exponent for phi(x) = sum_k a_k b_k tanh(x/b_k).

    With collect_state=True also returns pooled first and second moments of phi'(Z)
    over the second half of the layers -- the same late-layer window chi* averages over,
    and the law that report eq. (6) means by "Z distributed as the pre-activation at
    late layers".
    """
    a = np.asarray(a, float)[:, None, None, None]
    b = np.asarray(b, float)[:, None, None, None]
    n = A.shape[0]
    SS, SN = np.meshgrid(ss_grid, sn_grid, indexing="ij")
    ss, sn = SS.ravel(), SN.ravel()
    nc = ss.size
    ss_ = (ss / np.sqrt(F)).reshape(nc, 1, 1)
    sn_ = (sn / np.sqrt(F)).reshape(nc, 1, 1)

    rng = np.random.default_rng(seed)
    H = np.ones((nc, n, F))                     # repo all-ones init
    v = rng.standard_normal((nc, n, F))
    v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)

    logs = np.zeros((L, nc))
    s1 = s2 = 0.0
    cnt = 0
    for ell in range(L):
        Ws = rng.standard_normal((F, F))
        Wn = rng.standard_normal((F, F))
        _bs = rng.standard_normal((1, F))       # drawn to keep the RNG stream aligned
        HW = np.einsum("bnf,fg->bng", H, Ws, optimize=True)
        AHW = np.einsum("bnf,fg->bng", np.einsum("mn,bnf->bmf", A, H,
                                                 optimize=True), Wn, optimize=True)
        Z = ss_ * HW + sn_ * AHW                # sigma_b = 0 throughout

        T = np.tanh(Z[None, ...] / b)
        H = np.sum(a * b * T, axis=0)           # phi(Z)
        Tp = np.sum(a * (1.0 - T ** 2), axis=0)  # phi'(Z)

        if collect_state and ell >= L // 2:
            s1 += Tp.sum()
            s2 += (Tp ** 2).sum()
            cnt += Tp.size

        Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
        vW = np.einsum("bnf,fg->bng", v, Ws, optimize=True)
        AvW = np.einsum("bnf,fg->bng", Av, Wn, optimize=True)
        v = Tp * (ss_ * vW + sn_ * AvW)
        nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        logs[ell] = np.log(nrm[:, 0, 0] + 1e-300)
        v /= (nrm + 1e-300)

    chi = logs[L // 2:].mean(axis=0).reshape(SS.shape)
    if not collect_state:
        return chi
    m1, m2 = s1 / cnt, s2 / cnt
    return chi, float(m1), float(m2)


def _one(seed, A, ss, sn, L, F, a, b, collect):
    return growth_field_mix(A, ss, sn, L, F, seed, a, b, collect_state=collect)


def boot(v, n_boot=10000, seed=0):
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def disjoint(ci1, ci2):
    return ci1[2] < ci2[1] or ci2[2] < ci1[1]


# =============================================================================
# gates
# =============================================================================
def q0(A, F, verbose=True):
    """Q0a: our field reproduces the validated reference bit-for-bit at tanh."""
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss_t = np.linspace(0.02, 1.8, 24)
    sn_t = np.linspace(0.0, 1.6 / mu, 24)
    ours = growth_field_mix(A, ss_t, sn_t, 40, F, 3, [1.0], [1.0])
    ref = REFERENCE(A, ss_t, sn_t, 0.0, 40, F, 3)
    dev = float(np.abs(ours - ref).max())
    if verbose:
        print(f"  Q0a fidelity: max|ours - reference| = {dev:.3e}", flush=True)
    assert dev == 0.0, f"NOT bit-identical to the validated reference ({dev:.3e})"
    return dev


def stage_a(pool, bank, members, F, L, seeds_state, out):
    """Re-measure E[phi'^2] and CV at F = 6 from the MEASURED state law, then re-check
    V1 and V2 there.  Returns (ok, records).  chi* is NOT computed here."""
    print("\n=== STAGE A: re-verify the matching at F = 6 (PREREG s.3) ===", flush=True)
    print("    mean-field design targets are biased at F = 6; the gate is measured here.",
          flush=True)
    recs = []
    for gi, (glab, A) in enumerate(bank):
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        sn = np.array([1.0 / (2.0 * mu)])           # graph-active ray, never sigma_n = 0
        ss = np.array([SIGMA_S_OP])
        for mi, m in enumerate(members):
            f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F,
                        a=m["a"], b=m["b"], collect=True)
            res = pool.map(f, [1000 * gi + 100 * mi + s for s in range(seeds_state)])
            m1 = float(np.mean([r[1] for r in res]))
            m2 = float(np.mean([r[2] for r in res]))
            cv = float(np.sqrt(max(m2 - m1 ** 2, 0.0)) / m1)
            recs.append(dict(graph=glab, member=mi, mu_max=mu,
                             E_meas=m2, CV_meas=cv,
                             E_design=m["E"], CV_design=m["CV"]))
            print(f"    {glab:<16} m{mi}  E={m2:.4f} (design {m['E']:.4f})   "
                  f"CV={cv:.4f} (design {m['CV']:.4f})", flush=True)

    ok = True
    print("\n    -- V1: is E[phi'^2] still matched to +-0.5% within each graph?", flush=True)
    for glab, _ in bank:
        Es = np.array([r["E_meas"] for r in recs if r["graph"] == glab])
        rel = float(np.ptp(Es) / Es.mean())
        good = rel <= 2 * TOL_E_REL      # +-0.5% band => full width 1%
        ok &= good
        print(f"       {glab:<16} E spread {np.ptp(Es):.5f} = {100*rel:.3f}% of mean "
              f"-> {'OK' if good else 'FAIL (V1)'}", flush=True)

    print("\n    -- V2: is the confound broken at F = 6?", flush=True)
    E = np.array([r["E_meas"] for r in recs])
    C = np.array([r["CV_meas"] for r in recs])
    corr = float(np.corrcoef(E, C)[0, 1]) if np.ptp(E) > 0 else float("nan")
    good = abs(corr) <= VOID_CORR
    ok &= good
    print(f"       corr(E, CV) over all members x graphs = {corr:+.3f} "
          f"-> {'OK' if good else 'VOID (V2)'}", flush=True)
    print(f"       CV range measured: {C.min():.4f} .. {C.max():.4f}", flush=True)

    out["stage_a"] = dict(records=recs, corr_E_CV=corr, passed=bool(ok))
    return ok, recs


def stage_b(pool, bank, members, F, L, S, out):
    """chi* per member per graph, 8 seed-groups, bootstrap CIs, disjoint-CI test."""
    print("\n=== STAGE B: chi* across Family I (8 seed-groups) ===", flush=True)
    recs = []
    for gi, (glab, A) in enumerate(bank):
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        sn = np.array([1.0 / (2.0 * mu)])
        ss = np.array([SIGMA_S_OP])
        print(f"  {glab} (mu_max = {mu:.3f})", flush=True)
        for mi, m in enumerate(members):
            groups = []
            for g, base in enumerate(SEEDS):
                f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F,
                            a=m["a"], b=m["b"], collect=False)
                seeds = [base * 10007 + 1000 * gi + 100 * mi + r for r in range(S)]
                groups.append(float(np.mean([x[0, 0] for x in pool.map(f, seeds)])))
            ci = boot(groups)
            recs.append(dict(graph=glab, member=mi, CV_design=m["CV"],
                             E_design=m["E"], chi=ci[0], lo=ci[1], hi=ci[2],
                             groups=groups))
            print(f"    m{mi}  CV_design={m['CV']:.4f}  "
                  f"chi* = {ci[0]:+.5f} [{ci[1]:+.5f}, {ci[2]:+.5f}]", flush=True)

    print("\n  -- primary test: extremes of CV at matched E, per graph", flush=True)
    verdict = {}
    for glab, _ in bank:
        rs = sorted([r for r in recs if r["graph"] == glab],
                    key=lambda r: r["CV_design"])
        lo_m, hi_m = rs[0], rs[-1]
        dj = disjoint((lo_m["chi"], lo_m["lo"], lo_m["hi"]),
                      (hi_m["chi"], hi_m["lo"], hi_m["hi"]))
        verdict[glab] = bool(dj)
        print(f"     {glab:<16} CV {lo_m['CV_design']:.3f} -> {hi_m['CV_design']:.3f}:  "
              f"chi* {lo_m['chi']:+.5f} vs {hi_m['chi']:+.5f}  "
              f"-> {'DISJOINT (CV moves chi*)' if dj else 'overlapping'}", flush=True)

    n_dj = sum(verdict.values())
    print(f"\n  == E10 VERDICT: {n_dj}/{len(bank)} graphs show disjoint CIs ==", flush=True)
    if n_dj == len(bank):
        print("     CV[phi'] drives chi* AT FIXED E[phi'^2] on every graph tested.")
        print("     -> report s.7.1's stated preference for E[phi'^2] is REFUTED.")
    elif n_dj == 0:
        print("     CV[phi'] does NOT drive chi* at fixed E[phi'^2] on any graph.")
        print("     -> positive evidence for E[phi'^2], WITHIN the two-candidate space")
        print("        Table 5 sets up. It does not exclude a third statistic --")
        print("        Family II is infeasible, so the converse was not run. Say so.")
    else:
        print("     Mixed across graphs -- report per graph, claim nothing global.")
    out["stage_b"] = dict(records=recs, disjoint_by_graph=verdict, n_disjoint=n_dj)
    return recs


# =============================================================================
def selftest():
    print("=== e10 selftest ===")
    fails = []
    A = nx.to_numpy_array(nx.from_graph6_bytes(GRAPHS[0][1].encode()))

    dev = q0(A, F_DEF, verbose=False)
    ok = dev == 0.0
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Q0a bit-identical to validated reference "
          f"({dev:.3e})")

    # Q0b: the mixture hook at a=[1], b=[1] must equal the plain-tanh reference exactly.
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss = np.linspace(0.5, 2.0, 8)
    sn = np.array([1.0 / (2.0 * mu)])
    mix = growth_field_mix(A, ss, sn, 60, F_DEF, 11, [1.0], [1.0])
    ref = REFERENCE(A, ss, sn, 0.0, 60, F_DEF, 11)
    d = float(np.abs(mix - ref).max())
    ok = d == 0.0
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Q0b mixture hook reduces to tanh exactly ({d:.3e})")

    # Q0c: the state-law measurement must reproduce report Table 5's tanh row.
    ss1 = np.array([SIGMA_S_OP])
    res = [growth_field_mix(A, ss1, sn, L_DEF, F_DEF, s, [1.0], [1.0], collect_state=True)
           for s in range(24)]
    m1 = float(np.mean([r[1] for r in res]))
    m2 = float(np.mean([r[2] for r in res]))
    cv = float(np.sqrt(max(m2 - m1 ** 2, 0)) / m1)
    ok = abs(m2 - 0.5126) < 0.02 and abs(cv - 0.4427) < 0.03
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Q0c state law vs Table 5 tanh: "
          f"E={m2:.4f} (Table 5: 0.5126), CV={cv:.4f} (0.4427)")
    print(f"         (graph is {GRAPHS[0][0]}, Table 5 used its own graph -- a few % is "
          f"expected)")

    # sigma_n on the graph-active ray, never zero (trap P1).
    ok = float(sn[0]) > 0 and abs(float(sn[0]) * mu - 0.5) < 1e-12
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] graph-active ray: sigma_n * mu_max = "
          f"{float(sn[0])*mu:.6f} (must be 0.5, never 0)")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--F", type=int, default=F_DEF)
    ap.add_argument("--L", type=int, default=L_DEF)
    ap.add_argument("--S", type=int, default=S_DEF)
    ap.add_argument("--design", default=os.path.join(_ROOT, "w4_out",
                                                     "identifiability_design.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "e10_out"))
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not (a.full or a.smoke):
        ap.print_help()
        return 0

    os.makedirs(a.out, exist_ok=True)
    free_gb = shutil.disk_usage(a.out).free / 2 ** 30
    print(f"du precheck: {free_gb:.1f} GB free at {a.out}", flush=True)
    assert free_gb >= MIN_FREE_GB, f"NAS too full ({free_gb:.1f} GB) -- purge before running"

    design = json.load(open(a.design))
    assert "I" in design["families"], "Family I missing -- run identifiability.py --design"
    members = design["families"]["I"]["members"]
    print(f"Family I: {len(members)} members, E centred at "
          f"{design['families']['I']['centre']:.4f}, CV spread "
          f"{design['families']['I']['spread']:.4f}", flush=True)

    S = 4 if a.smoke else a.S
    L = 40 if a.smoke else a.L
    seeds_state = 8 if a.smoke else 24
    bank = graph_bank()[:2] if a.smoke else graph_bank()
    print(f"F={a.F} L={L} S={S} graphs={len(bank)} procs={a.procs}", flush=True)

    t0 = time.time()
    out = dict(prereg=["experiments/PREREG_identifiability.md",
                       "experiments/PREREG_identifiability_amendment.md"],
               F=a.F, L=L, S=S, smoke=bool(a.smoke), seeds=SEEDS,
               sigma_s=SIGMA_S_OP, ray="sigma_n = 1/(2 mu_max)")

    print("\n=== Q0 fidelity gate (every graph) ===", flush=True)
    out["q0"] = {}
    for glab, A in bank:
        out["q0"][glab] = q0(A, a.F, verbose=False)
        print(f"  {glab:<16} max|ours - reference| = {out['q0'][glab]:.3e}", flush=True)

    pool = Pool(a.procs)
    ok, _ = stage_a(pool, bank, members, a.F, L, seeds_state, out)

    if not ok:
        print("\n*** V1/V2 FAILED AT F = 6. Family I is VOID. ***", flush=True)
        print("    chi* is NOT computed: an unmatched family cannot test anything.", flush=True)
        print("    Report the achieved matching and stop. Do not relax the tolerance.",
              flush=True)
    else:
        stage_b(pool, bank, members, a.F, L, S, out)

    pool.close()
    out["elapsed_s"] = time.time() - t0
    path = os.path.join(a.out, "e10_identifiability.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwrote {path}  ({out['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
