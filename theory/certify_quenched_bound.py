#!/usr/bin/env python3
"""
W1 -- the numerical certificate for the quenched bound, now shipped as a CONJECTURE.

DECISION RECORD. `PLAN_iclr2027.md` W1 set a pre-registered fallback: "If no proof lands:
demote to a conjecture with a numerical certificate -- the bound stated, verified to hold
on 40/40 graphs x 5 activations with CIs, and labelled a conjecture in the theorem
environment. Under no circumstance does an unproved statement ship as a theorem."
Decision date was Sep 1. **Taken 2026-08-15**, on the evidence below and in
`theory/state_tangent_alignment.py`:

  * The target is the eps = 0 form, STRONGER than Remark 3's conjecture:
        chi*_phi  <=  chi*_lin  +  (1/2) log E[phi'(Z)^2]
  * The obstruction is now located exactly -- the STATE-TANGENT ALIGNMENT
    Cov(Z_ia, u_ia) = (1/F)[ss^2 <H_i,v_i> + sn^2 <(AH)_i,(Av)_i>] -- and it is NOT
    small: corpus mean 0.269, worst case 0.844. A factorization proof must carry it as a
    leading-order term, which is research, not a fallback.

So: conjecture + certificate. This script IS the certificate.

WHAT IS CERTIFIED, per (graph, activation) cell:

        slack  :=  chi*_phi - chi*_lin - (1/2) log E[phi'(Z)^2]   <=  0

with chi*_lin the identity activation measured on the SAME graph at the SAME operating
point, E[phi'(Z)^2] measured under the MEASURED late-layer state law (not mean field --
mean field is biased at F = 6), 8 seed-groups, and a 95% bootstrap CI on the slack.

A cell CERTIFIES iff the CI upper bound is < 0. Cells whose CI straddles 0 are reported
as unresolved, NOT as violations, and cells with a CI entirely above 0 are violations and
would refute the conjecture.

Usage:
    python theory/certify_quenched_bound.py --selftest
    python theory/certify_quenched_bound.py --smoke
    python theory/certify_quenched_bound.py --full --graphs 40 --procs 72
"""
import argparse
import importlib.util
import json
import math
import os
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
from induced_boundary import ACTIVATIONS  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
ACTS = ["tanh", "erf", "arctan", "softsign", "sublinear"]
SIGMA_S, F_DEF, L_DEF, S_DEF = 1.5, 6, 160, 8


def field_and_state(A, ss, sn, L, F, seed, act):
    """chi* and the late-layer E[phi'(Z)^2] at a single cell.

    Structurally identical to sweeps/verify.growth_field so that act='tanh'
    reproduces the validated reference bit-for-bit -- asserted by q0().
    """
    # The operation ORDER and array SHAPES mirror growth_field / tangent_growth_grid
    # exactly -- a batch axis of length 1 and the same einsum signatures. Using the
    # obvious `H @ Ws` instead takes a different BLAS path and differs in the last ulp
    # (2.8e-17), which fails the house rule that Q0 be BIT-identical, not merely close.
    phi, dphi = ACTIVATIONS[act]
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    ss_ = np.array([ss / np.sqrt(F)]).reshape(1, 1, 1)
    sn_ = np.array([sn / np.sqrt(F)]).reshape(1, 1, 1)
    H = np.ones((1, n, F))
    v = rng.standard_normal((1, n, F))
    v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)
    logs = np.zeros(L)
    s2 = 0.0
    cnt = 0
    for ell in range(L):
        Ws = rng.standard_normal((F, F))
        Wn = rng.standard_normal((F, F))
        bs = rng.standard_normal((1, F))
        HW = np.einsum("bnf,fg->bng", H, Ws, optimize=True)
        AHW = np.einsum("bnf,fg->bng", np.einsum("mn,bnf->bmf", A, H, optimize=True),
                        Wn, optimize=True)
        Z = ss_ * HW + sn_ * AHW + 0.0 * bs
        Tp = dphi(Z)
        H = phi(Z)
        if ell >= L // 2:
            s2 += float((Tp ** 2).mean())
            cnt += 1
        Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
        vW = np.einsum("bnf,fg->bng", v, Ws, optimize=True)
        AvW = np.einsum("bnf,fg->bng", Av, Wn, optimize=True)
        v = Tp * (ss_ * vW + sn_ * AvW)
        nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        logs[ell] = math.log(nrm[0, 0, 0] + 1e-300)
        v = v / (nrm + 1e-300)
    return float(logs[L // 2:].mean()), (s2 / cnt if cnt else float("nan"))


def _one(seed, A, ss, sn, L, F, act):
    return field_and_state(A, ss, sn, L, F, seed, act)


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan"),
                float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def q0(A, F):
    """Our field must reproduce the validated reference bit-for-bit at tanh."""
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    ss = np.linspace(0.02, 1.8, 5)
    sn = 1.0 / (2.0 * mu)
    worst = 0.0
    for s in ss:
        ours, _ = field_and_state(A, float(s), sn, 40, F, 3, "tanh")
        ref = float(REFERENCE(A, np.array([float(s)]), np.array([sn]), 0.0, 40, F, 3)[0, 0])
        worst = max(worst, abs(ours - ref))
    return worst


def certify(graphs, acts, F, L, S, procs, outdir):
    os.makedirs(outdir, exist_ok=True)
    print(f"=== W1 CERTIFICATE: {len(graphs)} graphs x {len(acts)} activations ===")
    print(f"    sigma_s = {SIGMA_S}, graph-active ray, F = {F}, L = {L}, S = {S}, "
          f"{len(SEEDS)} seed-groups")
    print(f"    certifying:  chi*_phi - chi*_lin - (1/2) log E[phi'^2]  <=  0\n")

    A0 = nx.to_numpy_array(nx.from_graph6_bytes(graphs[0]["g6"].encode()))
    d = q0(A0, F)
    print(f"    Q0 fidelity vs validated reference: max dev = {d:.3e}"
          f"  {'(bit-identical)' if d == 0.0 else '(NOT bit-identical)'}\n")
    assert d == 0.0, "reimplementation diverges from the validated reference"

    pool = Pool(procs)
    rows, t0 = [], time.time()
    for gi, g in enumerate(graphs):
        A = nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode()))
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        sn = 1.0 / (2.0 * mu)

        # chi*_lin on THIS graph at THIS operating point, per seed-group
        lin = []
        for base in SEEDS:
            f = partial(_one, A=A, ss=SIGMA_S, sn=sn, L=L, F=F, act="identity")
            lin.append(float(np.mean([x[0] for x in
                                      pool.map(f, [base * 7919 + r for r in range(S)])])))
        lin = np.array(lin)

        for act in acts:
            chis, es = [], []
            for base in SEEDS:
                f = partial(_one, A=A, ss=SIGMA_S, sn=sn, L=L, F=F, act=act)
                res = pool.map(f, [base * 7919 + r for r in range(S)])
                chis.append(float(np.mean([x[0] for x in res])))
                es.append(float(np.mean([x[1] for x in res])))
            chis, es = np.array(chis), np.array(es)
            slack = chis - lin - 0.5 * np.log(np.maximum(es, 1e-300))
            m, lo, hi = boot(slack)
            rows.append(dict(graph=g["graph"], mu_max=mu, act=act,
                             chi=float(chis.mean()), chi_lin=float(lin.mean()),
                             E_dphi2=float(es.mean()), slack=m, lo=lo, hi=hi,
                             certified=bool(hi < 0), violated=bool(lo > 0)))
        if (gi + 1) % 5 == 0:
            el = time.time() - t0
            print(f"    {gi+1}/{len(graphs)} graphs  {el:.0f}s "
                  f"(eta {el/(gi+1)*(len(graphs)-gi-1):.0f}s)", flush=True)
    pool.close()

    n = len(rows)
    cert = sum(r["certified"] for r in rows)
    viol = sum(r["violated"] for r in rows)
    unres = n - cert - viol
    print(f"\n  == CERTIFICATE ==")
    print(f"     certified (CI entirely below 0):  {cert}/{n}")
    print(f"     unresolved (CI straddles 0):      {unres}/{n}")
    print(f"     VIOLATED  (CI entirely above 0):  {viol}/{n}")
    sl = np.array([r["slack"] for r in rows])
    print(f"     slack range {sl.min():+.4f} .. {sl.max():+.4f}, mean {sl.mean():+.4f}")

    print(f"\n     {'activation':<12}{'cells':>7}{'certified':>11}{'mean slack':>12}")
    for act in acts:
        sub = [r for r in rows if r["act"] == act]
        print(f"     {act:<12}{len(sub):>7}{sum(s['certified'] for s in sub):>11}"
              f"{np.mean([s['slack'] for s in sub]):>12.4f}")

    if viol:
        print(f"\n     *** {viol} VIOLATIONS -- the conjecture is REFUTED as stated. ***")
        for r in rows:
            if r["violated"]:
                print(f"       {r['graph']}/{r['act']}: slack {r['slack']:+.4f} "
                      f"[{r['lo']:+.4f}, {r['hi']:+.4f}]")
    else:
        print(f"\n     No violations. The conjecture stands on this corpus, and ships")
        print(f"     as a CONJECTURE with this certificate -- never as a theorem.")

    p = os.path.join(outdir, "quenched_bound_certificate.json")
    json.dump(dict(decision="W1 demoted to conjecture-with-certificate on 2026-08-15",
                   sigma_s=SIGMA_S, F=F, L=L, S=S, seeds=SEEDS,
                   n_cells=n, certified=cert, unresolved=unres, violated=viol,
                   rows=rows), open(p, "w"), indent=1)
    print(f"\n  wrote {p}")
    return 0


def selftest():
    print("=== certify_quenched_bound selftest ===")
    fails = []
    corpus = json.load(open(os.path.join(_ROOT, "e8_out", "e8_corpus.json")))["graphs"]
    A = nx.to_numpy_array(nx.from_graph6_bytes(corpus[0]["g6"].encode()))

    d = q0(A, F_DEF)
    fails.append(d != 0.0)
    print(f"  [{'PASS' if d == 0.0 else 'FAIL'}] Q0 bit-identical to the validated "
          f"reference ({d:.3e})")

    # identity must give E[phi'^2] = 1 exactly, so its own slack is exactly 0
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    c, e = field_and_state(A, SIGMA_S, 1.0 / (2 * mu), 80, F_DEF, 1, "identity")
    ok = abs(e - 1.0) < 1e-12
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] identity: E[phi'^2] = {e:.12f} (exactly 1) "
          f"=> its slack is identically 0, the CV=0 anchor of Prop. 3")

    # every odd phi in the class must have E[phi'^2] <= 1
    es = {a: field_and_state(A, SIGMA_S, 1.0 / (2 * mu), 80, F_DEF, 1, a)[1] for a in ACTS}
    ok = all(v <= 1.0 + 1e-12 for v in es.values())
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] E[phi'^2] <= 1 for all five odd activations "
          f"({', '.join(f'{k} {v:.3f}' for k, v in es.items())})")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--graphs", type=int, default=40)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--corpus", default=os.path.join(_ROOT, "e8_out", "e8_corpus.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "theory_out"))
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    corpus = json.load(open(a.corpus))["graphs"]
    if a.smoke:
        return certify(corpus[:3], ["tanh", "erf"], F_DEF, 60, 2, a.procs, a.out)
    if a.full:
        return certify(corpus[:a.graphs], ACTS, F_DEF, L_DEF, S_DEF, a.procs, a.out)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
