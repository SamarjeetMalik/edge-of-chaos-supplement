#!/usr/bin/env python3
"""
E1 (new part) -- the width sweep ON THE GRAPH-ACTIVE RAY, and the sigma_b_eff(F) fit.

WHY A NEW RUNNER.  The report's existing F-sweep (F = 6,16,48,128,256) ran at
sigma_n = 0 -- the degenerate ray, where the graph term is multiplied by zero and the
measurement is of a width-F MLP (trap P1).  `PLAN_iclr2027.md` is explicit: it CANNOT be
reused.  Everything else in E1/E3-E7 already has a validated runner
(sweep{,2,3}.py, verify2.py, control.py); this is the one measurement that
does not.

THE FIT.  `FINDING_meanfield_sees_no_displacement.md` observes that a bias and a
finite-width fluctuation do the same thing -- knock the orbit off the origin so the
linearization stops governing -- and defines sigma_b_eff(F) by matching C_ind's predicted
crossing to the measured one at width F.  At F = 6 that gives tanh 0.5636, arctan 0.5612,
erf 0.6386, sublinear 0.6560, softsign 0.1505.

**As it stands that number is worth nothing** -- one number fitted to one number at one
width.  It becomes a result only if sigma_b_eff(F) decays to 0 with a consistent law as
F grows, which is a direct, cheap, falsifiable prediction.  That is what this measures.

> DO NOT BUILD ON THE COINCIDENCE.  sigma_b_eff(tanh, F=6) = 0.5636 sits next to the
> finite-width constant 0.5632 in boundary_extensions.py.  These are unrelated quantities
> -- a bias standard deviation versus a coefficient of 1/F in a critical scale -- and the
> agreement is almost certainly chance.  Revisit only if F = 16 and F = 48 track it too.

PRE-REGISTERED READING, fixed before the run:
  * sigma_b_eff(F) -> 0 with a consistent law  =>  finite width acts as an effective bias;
    the displacement is a finite-width effect, as the C_ind refutation requires.
  * sigma_b_eff(F) flat or non-monotone        =>  the analogy fails; report it as failed
    and drop it. The refutation stands on its own either way.

Usage:
    python experiments/e1_width.py --selftest
    python experiments/e1_width.py --smoke
    python experiments/e1_width.py --full --procs 72        # the cluster: F up to 256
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

from scipy.special import erf as _erf  # noqa: E402

from bias_gated_fractality import tangent_growth_grid as REFERENCE  # noqa: E402
from verify import growth_field  # noqa: E402
from induced_boundary import ACTIVATIONS, g_critical  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
WIDTHS = [4, 6, 16, 48, 128, 256]
ACTS = ["tanh", "erf", "arctan", "softsign", "sublinear"]
L_DEF, S_DEF, RES = 160, 8, 100
MIN_FREE_GB = 5.0


def growth_field_act(A, ss_grid, sn_grid, L, F, seed, act="tanh", init="ones", sb=0.0):
    """growth_field, extended to all five activations of ACTIVATIONS.

    verify.growth_field parameterises only the tanh family through its `sat`
    argument (phi_a(x) = a tanh(x/a)), plus a "sublinear" special case. It has no
    branch for erf, arctan or softsign -- passing those names as `sat` lands in
    the tanh branch and divides by a string.

    This is an exact copy of that routine with three branches ADDED. The tanh and
    sublinear branches keep the reference's own expressions verbatim rather than
    calling ACTIVATIONS[...], because the algebraically identical forms differ in
    the last ulp -- e.g. sublinear's derivative is
    (1+x^2)^-1/4 - x^2/2 (1+x^2)^-5/4 there against u^-5/4 (1 + x^2/2) here --
    and Q0 is a bit-identical gate, not an approximate one. q0() asserts the two
    shared branches still agree to 0.000e+00.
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
        if act == "sublinear":                      # verbatim from the reference
            u = 1.0 + Z ** 2
            H = Z * u ** -0.25
            Tp = u ** -1.25 * (1.0 + 0.5 * Z ** 2)
        elif act == "tanh":                         # reference at sat = 1.0
            H = np.tanh(Z)
            Tp = 1.0 - H ** 2
        elif act == "erf":
            H = _erf(np.sqrt(np.pi) * Z / 2.0)
            Tp = np.exp(-np.pi * Z * Z / 4.0)
        elif act == "arctan":
            H = np.arctan(Z)
            Tp = 1.0 / (1.0 + Z * Z)
        elif act == "softsign":
            d = 1.0 + np.abs(Z)
            H = Z / d
            Tp = 1.0 / d ** 2
        else:
            raise ValueError(act)

        Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
        vW = np.einsum("bnf,fg->bng", v, Ws, optimize=True)
        AvW = np.einsum("bnf,fg->bng", Av, Wn, optimize=True)
        v = Tp * (ss_ * vW + sn_ * AvW)
        nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        logs[_] = np.log(nrm[:, 0, 0] + 1e-300)
        v /= (nrm + 1e-300)

    return logs[L // 2:].mean(axis=0).reshape(SS.shape)


def _one(seed, A, ss, sn, L, F, act):
    return growth_field_act(A, ss, sn, L, F, seed, act=act, init="ones", sb=0.0)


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


def sigma_b_eff(measured_sigma_s, act="tanh", hi=3.0):
    """Invert C_ind: the sigma_b whose predicted crossing equals the measured one.

    g_crit(sigma_b) is increasing, so bisect. Returns nan if the measured crossing is
    outside the reachable range (e.g. at or below C_lin, where no positive bias is needed).
    """
    phi, dphi = ACTIVATIONS[act]
    target = measured_sigma_s ** 2 + 0.25            # gain on the graph-active ray
    lo = 0.0
    if not np.isfinite(target) or g_critical(phi, dphi, hi) < target:
        return float("nan")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        g = g_critical(phi, dphi, mid)
        if not np.isfinite(g) or g < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def q0(A, F):
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss = np.linspace(0.02, 1.8, 24)
    sn = np.linspace(0.0, 1.6 / mu, 24)
    dev = float(np.abs(growth_field(A, ss, sn, 40, F, 3)
                       - REFERENCE(A, ss, sn, 0.0, 40, F, 3)).max())
    assert dev == 0.0, f"not bit-identical to reference ({dev:.3e})"
    # The extended dispatch must not perturb the two branches the reference has.
    # Without this, a copy-edit in growth_field_act could silently change every
    # measurement while the gate above still passed.
    for a, s in (("tanh", 1.0), ("sublinear", "sublinear")):
        d2 = float(np.abs(growth_field_act(A, ss, sn, 40, F, 3, act=a)
                          - growth_field(A, ss, sn, 40, F, 3, sat=s)).max())
        assert d2 == 0.0, f"{a} branch drifted from the reference ({d2:.3e})"
    return dev


def run(graphs, widths, acts, L, S, res, procs, outdir):
    os.makedirs(outdir, exist_ok=True)
    free = shutil.disk_usage(outdir).free / 2 ** 30
    print(f"du precheck: {free:.1f} GB free", flush=True)
    assert free >= MIN_FREE_GB
    print(f"E1-width: {len(graphs)} graphs x F {widths} x {acts}, L={L} S={S} res={res}",
          flush=True)
    print("    graph-active ray sigma_n = 1/(2 mu_max) -- the OLD F-sweep used "
          "sigma_n = 0 and is NOT reusable (trap P1)", flush=True)

    print("\n=== Q0 fidelity ===", flush=True)
    A0 = nx.to_numpy_array(nx.from_graph6_bytes(graphs[0]["g6"].encode()))
    for F in widths[:3]:
        print(f"  F={F:<4} max|ours-ref| = {q0(A0, F):.3e}", flush=True)

    pool = Pool(procs)
    rows, t0 = [], time.time()
    for gi, g in enumerate(graphs):
        A = nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode()))
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        sn = np.array([1.0 / (2.0 * mu)])
        ss = np.linspace(0.3, 3.0, res)
        for act in acts:
            for F in widths:
                f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F, act=act)
                # One map over all len(SEEDS)*S tasks. The inner map used to be
                # over S=8 alone, so every worker above --procs 8 sat idle.
                # Flattened in group-major order, so seed group g still owns
                # exactly tasks [g*S, (g+1)*S) and the grouping is unchanged.
                flds = pool.map(f, [b * 7919 + r for b in SEEDS for r in range(S)])
                per = []
                for gj in range(len(SEEDS)):
                    fld = np.mean(flds[gj * S:(gj + 1) * S], axis=0)
                    c = crossings(ss, fld[:, 0])
                    per.append(c[0] if c else float("nan"))
                m, lo, hi = boot(per)
                rows.append(dict(graph=g["graph"], mu_max=mu, act=act, F=F,
                                 crossing=m, lo=lo, hi=hi,
                                 groups=int(np.isfinite(per).sum()),
                                 sigma_b_eff=sigma_b_eff(m, act)
                                 if act in ACTIVATIONS else float("nan")))
        el = time.time() - t0
        print(f"    graph {gi+1}/{len(graphs)}  {el:.0f}s "
              f"(eta {el/(gi+1)*(len(graphs)-gi-1):.0f}s)", flush=True)
    pool.close()

    print("\n=== sigma_b_eff(F): does it decay to 0? ===", flush=True)
    summary = {}
    for act in acts:
        if act not in ACTIVATIONS:
            continue
        print(f"  {act}", flush=True)
        vals = []
        for F in widths:
            sel = [r["sigma_b_eff"] for r in rows
                   if r["act"] == act and r["F"] == F and np.isfinite(r["sigma_b_eff"])]
            v = float(np.mean(sel)) if sel else float("nan")
            vals.append(v)
            xs = [r["crossing"] for r in rows if r["act"] == act and r["F"] == F]
            print(f"    F={F:<4} mean crossing={np.nanmean(xs):>7.4f}  "
                  f"sigma_b_eff={v:>7.4f}  ({len(sel)}/{len(graphs)} graphs)", flush=True)
        fin = [(F, v) for F, v in zip(widths, vals) if np.isfinite(v)]
        verdict = "insufficient data"
        if len(fin) >= 3:
            Fs = np.array([f for f, _ in fin], float)
            vs = np.array([v for _, v in fin])
            mono = bool(np.all(np.diff(vs) <= 1e-9))
            # decay law: fit sigma_b_eff ~ c / F^p in logs
            b, r2 = np.polyfit(np.log(Fs), np.log(np.maximum(vs, 1e-12)), 1), None
            p = -float(b[0])
            verdict = (f"monotone decreasing, ~F^-{p:.2f}" if mono
                       else "NOT monotone -- analogy fails, drop it")
        print(f"    -> {verdict}", flush=True)
        summary[act] = dict(widths=widths, sigma_b_eff=vals, verdict=verdict)

    path = os.path.join(outdir, "e1_width.json")
    json.dump(dict(widths=widths, acts=acts, seeds=SEEDS, L=L, S=S, res=res,
                   rows=rows, sigma_b_eff_summary=summary), open(path, "w"), indent=1)
    print(f"\n  wrote {path}", flush=True)
    return 0


def selftest():
    print("=== e1_width selftest ===")
    fails = []
    corpus = json.load(open(os.path.join(_ROOT, "e8_out", "e8_corpus.json")))["graphs"]
    A = nx.to_numpy_array(nx.from_graph6_bytes(corpus[0]["g6"].encode()))

    d = q0(A, 6)
    fails.append(d != 0.0)
    print(f"  [{'PASS' if d == 0.0 else 'FAIL'}] Q0 bit-identical ({d:.3e})")

    # The published F=6 fits must be reproduced by the inverter.
    known = {"tanh": 0.5636, "arctan": 0.5612, "erf": 0.6386,
             "sublinear": 0.6560, "softsign": 0.1505}
    worst, detail = 0.0, []
    for act, expect in known.items():
        got = sigma_b_eff(1.5131, act)          # the F=6 measured mean
        worst = max(worst, abs(got - expect))
        detail.append(f"{act} {got:.4f}/{expect:.4f}")
    ok = worst < 0.01
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] inverter reproduces the published F=6 fits "
          f"(max dev {worst:.4f})")
    print(f"         {'  '.join(detail)}")

    # A crossing at C_lin itself needs no bias.
    v = sigma_b_eff(0.8660, "tanh")
    ok = (not np.isfinite(v)) or v < 1e-3
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] crossing at C_lin => sigma_b_eff ~ 0 ({v})")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--graphs", type=int, default=12)
    ap.add_argument("--corpus", default=os.path.join(_ROOT, "e8_out", "e8_corpus.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "e1_out"))
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    corpus = json.load(open(a.corpus))["graphs"]
    if a.smoke:
        return run(corpus[:3], [4, 6, 16], ["tanh"], 60, 2, 40, a.procs, a.out)
    if a.full:
        return run(corpus[:a.graphs], WIDTHS, ACTS, L_DEF, S_DEF, RES, a.procs, a.out)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
