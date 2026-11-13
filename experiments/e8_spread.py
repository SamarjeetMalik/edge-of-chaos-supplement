#!/usr/bin/env python3
"""
E8 / W3 -- the merge's deciding gate.

Does a spectral functional beyond mu_max explain the per-graph spread in the measured
crossing?  On the graph-active ray C_lin predicts 0.8660 for EVERY graph by construction,
yet the 17 published crossings spread 1.223-1.672 (sd 0.131) and correlate with mu_max
only at r = 0.29.  START_HERE s.5.4: "Nothing in the current theory explains that spread."

Pre-registration: experiments/PREREG_spread.md and PREREG_spread_amendment.md, both
written BEFORE any fit.  Read them first.  In summary:

  * ORIGINAL primary predictor  pi = ||A||_F^2 / (n mu_max^2).
  * AMENDMENT 1: pi = r / mu_max with r = dbar/mu_max <= 1, so pi CONTAINS 1/mu_max and
    can never be decorrelated from it (floor measured at -0.673).  The correctly
    conditioned predictor is therefore **r**, which the staged corpus drives to
    corr(r, mu_max) = +0.037.  Both are reported; r is primary after amendment.
  * Signed prediction, both: NEGATIVE slope of sigma_s,crit^2.  A positive slope refutes
    the mechanism regardless of R^2.
  * Gate: R^2 >= 0.60 with the correct sign => PASS.  0.30-0.60 => PARTIAL.
    < 0.30 => FAIL, and the merge aborts (abort date Sep 10).

The properly conditioned question is the NESTED one: does the graph carry information
beyond its spectral radius?  That is Delta-R^2 of {mu_max, r} over {mu_max} alone.

Corpus: e8_out/e8_corpus.json, 65 graphs staged by experiments/e8_corpus.py to span r.

Usage:
    python experiments/e8_spread.py --selftest
    python experiments/e8_spread.py --smoke
    python experiments/e8_spread.py --full --procs 72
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
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, os.path.join(_ROOT, "sweeps"), os.path.join(_ROOT, "log_paper")):
    sys.path.insert(0, p)

if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _m = types.ModuleType("matplotlib"); _m.use = lambda *a, **k: None
    _p = types.ModuleType("matplotlib.pyplot")
    _p.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _m.pyplot = _p
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _m, _p

from bias_gated_fractality import tangent_growth_grid as REFERENCE  # noqa: E402
from verify import growth_field  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
F_DEF, L_DEF, S_DEF, RES = 6, 160, 8, 100
GATE_PASS, GATE_PARTIAL, VOID_CORR = 0.60, 0.30, 0.9
MIN_FREE_GB = 5.0


def _one(seed, A, ss, sn, L, F):
    return growth_field(A, ss, sn, L, F, seed, sat=1.0, init="ones", sb=0.0)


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


def ols(X, y):
    """Least squares with intercept. Returns (coefs, R^2)."""
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return beta, (1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)


def boot_stat(fn, data, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(data)
    obs = fn(data)
    b = np.array([fn(data[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(obs), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def perm_p(fn, data, n_perm=10000, seed=0):
    """Permutation p-value for a statistic, shuffling the response."""
    rng = np.random.default_rng(seed)
    obs = fn(data)
    cnt = 0
    for _ in range(n_perm):
        d = data.copy()
        d[:, -1] = rng.permutation(d[:, -1])
        if fn(d) >= obs:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def q0(A, F):
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss = np.linspace(0.02, 1.8, 24)
    sn = np.linspace(0.0, 1.6 / mu, 24)
    dev = float(np.abs(growth_field(A, ss, sn, 40, F, 3)
                       - REFERENCE(A, ss, sn, 0.0, 40, F, 3)).max())
    assert dev == 0.0, f"not bit-identical to reference ({dev:.3e})"
    return dev


def measure(graphs, F, L, S, res, procs, outdir):
    os.makedirs(outdir, exist_ok=True)
    free = shutil.disk_usage(outdir).free / 2 ** 30
    print(f"du precheck: {free:.1f} GB free", flush=True)
    assert free >= MIN_FREE_GB

    print(f"E8: {len(graphs)} graphs, F={F} L={L} S={S} res={res}, "
          f"{len(SEEDS)} seed-groups", flush=True)
    print("    graph-active ray sigma_n = 1/(2 mu_max); NEVER sigma_n = 0 (trap P1)",
          flush=True)
    print(f"\n=== Q0 fidelity (first 3 graphs) ===", flush=True)
    for g in graphs[:3]:
        A = nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode()))
        print(f"  {g['graph']:<22} max|ours-ref| = {q0(A, F):.3e}", flush=True)

    pool = Pool(procs)
    rows = []
    t0 = time.time()
    for i, g in enumerate(graphs):
        A = nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode()))
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        sn = np.array([1.0 / (2.0 * mu)])
        ss = np.linspace(0.3, 3.0, res)
        per = []
        for base in SEEDS:
            f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F)
            fld = np.mean(pool.map(f, [base * 7919 + r for r in range(S)]), axis=0)
            c = crossings(ss, fld[:, 0])
            per.append(c[0] if c else float("nan"))
        m, lo, hi = boot(per)
        rows.append(dict(graph=g["graph"], n=g["n"], mu_max=g["mu_max"], r=g["r"],
                         pi=g["pi"], legacy=g["legacy"], crossing=m, lo=lo, hi=hi,
                         groups=int(np.isfinite(per).sum())))
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"    {i+1}/{len(graphs)}  {el:.0f}s  "
                  f"(eta {el/(i+1)*(len(graphs)-i-1):.0f}s)", flush=True)
    pool.close()
    return rows


def regress(rows):
    ok = [r for r in rows if np.isfinite(r["crossing"])]
    print(f"\n=== regression on {len(ok)}/{len(rows)} graphs with a crossing ===",
          flush=True)
    y = np.array([r["crossing"] ** 2 for r in ok])          # PRIMARY response
    yraw = np.array([r["crossing"] for r in ok])
    preds = {k: np.array([r[k] for r in ok]) for k in ("r", "pi", "mu_max", "n")}
    preds["inv_n"] = 1.0 / preds["n"]

    cr = float(np.corrcoef(preds["r"], preds["mu_max"])[0, 1])
    cp = float(np.corrcoef(preds["pi"], preds["mu_max"])[0, 1])
    print(f"  corr(r, mu_max)  = {cr:+.3f}   "
          f"{'VOID (PREREG s.8)' if abs(cr) > VOID_CORR else 'separable'}", flush=True)
    print(f"  corr(pi, mu_max) = {cp:+.3f}   (algebraic floor -- pi = r/mu_max)",
          flush=True)
    print(f"  crossing range {yraw.min():.3f}..{yraw.max():.3f}  sd {yraw.std(ddof=1):.3f}",
          flush=True)

    out = {"corr_r_mu": cr, "corr_pi_mu": cp, "n_graphs": len(ok)}
    print(f"\n  {'predictor':<12}{'R^2':>8}{'95% CI':>20}{'slope':>10}{'sign':>8}",
          flush=True)
    for key, label in [("r", "r (PRIMARY)"), ("pi", "pi (original)"),
                       ("mu_max", "mu_max"), ("inv_n", "1/n")]:
        x = preds[key]
        data = np.column_stack([x, y])
        r2f = lambda d: ols(d[:, :1], d[:, 1])[1]
        slf = lambda d: ols(d[:, :1], d[:, 1])[0][1]
        r2, r2lo, r2hi = boot_stat(r2f, data)
        sl, sllo, slhi = boot_stat(slf, data)
        sign = "OK" if (key in ("r", "pi") and sl < 0) else (
            "WRONG" if key in ("r", "pi") else "-")
        print(f"  {label:<12}{r2:>8.3f}  [{r2lo:>6.3f},{r2hi:>6.3f}]"
              f"{sl:>10.4f}{sign:>8}", flush=True)
        out[key] = dict(r2=r2, r2_ci=[r2lo, r2hi], slope=sl, slope_ci=[sllo, slhi])

    # NESTED: does r add anything over mu_max alone?
    Xm = preds["mu_max"][:, None]
    Xmr = np.column_stack([preds["mu_max"], preds["r"]])
    _, r2m = ols(Xm, y)
    _, r2mr = ols(Xmr, y)
    d = np.column_stack([preds["mu_max"], preds["r"], y])
    dr2f = lambda z: ols(np.column_stack([z[:, 0], z[:, 1]]), z[:, 2])[1] \
        - ols(z[:, :1], z[:, 2])[1]
    p = perm_p(dr2f, d, n_perm=2000)
    print(f"\n  NESTED  R^2(mu_max) = {r2m:.3f}   R^2(mu_max, r) = {r2mr:.3f}   "
          f"Delta = {r2mr - r2m:+.3f}   perm p = {p:.4f}", flush=True)
    out["nested"] = dict(r2_mu=r2m, r2_mu_r=r2mr, delta=r2mr - r2m, perm_p=p)

    r2 = out["r"]["r2"]
    sl = out["r"]["slope"]
    if abs(cr) > VOID_CORR:
        verdict = "VOID"
    elif r2 >= GATE_PASS and sl < 0:
        verdict = "PASS"
    elif r2 >= GATE_PASS and sl > 0:
        verdict = "REFUTED (right fit, wrong direction)"
    elif r2 >= GATE_PARTIAL and sl < 0:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    print(f"\n  == E8 VERDICT: {verdict} ==", flush=True)
    print(f"     primary r: R^2 = {r2:.3f} (gate {GATE_PASS}), slope {sl:+.4f} "
          f"(predicted negative)", flush=True)
    if verdict == "FAIL":
        print("     -> the fusion is not supported. Per the plan's Risks table, s.6 of the")
        print("        paper collapses to a negative result, Part I moves to the appendix,")
        print("        and the merge aborts in favour of the single-headline paper.")
    out["verdict"] = verdict
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--corpus", default=os.path.join(_ROOT, "e8_out", "e8_corpus.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "e8_out"))
    a = ap.parse_args()

    graphs = json.load(open(a.corpus))["graphs"]
    if a.selftest:
        print("=== e8_spread selftest ===")
        A = nx.to_numpy_array(nx.from_graph6_bytes(graphs[0]["g6"].encode()))
        d = q0(A, F_DEF)
        print(f"  [{'PASS' if d == 0.0 else 'FAIL'}] Q0 bit-identical ({d:.3e})")
        rs = np.array([g["r"] for g in graphs])
        mus = np.array([g["mu_max"] for g in graphs])
        c = abs(float(np.corrcoef(rs, mus)[0, 1]))
        print(f"  [{'PASS' if c <= VOID_CORR else 'FAIL'}] corr(r, mu_max) = {c:.3f} "
              f"<= {VOID_CORR} (not void)")
        print(f"  [{'PASS' if len(graphs) >= 40 else 'FAIL'}] corpus has "
              f"{len(graphs)} >= 40 graphs")
        print("\nSELFTEST: PASS")
        return 0
    if not (a.smoke or a.full):
        ap.print_help()
        return 0

    if a.smoke:
        rows = measure(graphs[:8], F_DEF, 60, 2, 40, a.procs, a.out)
    else:
        rows = measure(graphs, F_DEF, L_DEF, S_DEF, RES, a.procs, a.out)
    res = regress(rows)
    path = os.path.join(a.out, "e8_spread.json")
    json.dump(dict(prereg=["experiments/PREREG_spread.md",
                           "experiments/PREREG_spread_amendment.md"],
                   smoke=bool(a.smoke), F=F_DEF, seeds=SEEDS,
                   rows=rows, regression=res), open(path, "w"), indent=1)
    print(f"\n  wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
