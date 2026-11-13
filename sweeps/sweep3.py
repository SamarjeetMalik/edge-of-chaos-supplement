#!/usr/bin/env python3
"""
Third-round sweep. Fixes a design flaw and tests the L/F hypothesis.

THE FLAW. Every 1-D experiment so far swept sigma_s at sigma_n = 0. But at
sigma_n = 0 the recursion is Z = sigma_s H W_s: the graph term is multiplied by
zero and the graph is ABSENT. Those sweeps measure a width-F MLP, not a
message-passing network. The tell was in sweep2 F3: max chi* agreed to four
decimals across raw / self-loop / random-walk / symmetric-normalized operators,
which is impossible if the operator mattered.

So the "17 graphs", width-threshold, operator, activation and depth results are
all graph-free. Only the 2-D control (F1) genuinely involved the graph.

THE FIX. Repeat the key sweeps along a ray where the graph participates:
sigma_n = HALF the conic's sigma_n-intercept, i.e. sigma_n = 0.5 / mu_max(A).
There the conic predicts a crossing at sigma_s = sqrt(1 - 0.25) = 0.8660 for
EVERY graph, so the prediction is still graph-independent while the dynamics are
not -- any measured spread is a real graph effect.

  G1  GRAPHS      the 17-graph sweep, redone on the graph-active ray.
  G2  OPERATORS   raw / self-loop / random-walk / symmetric-normalized, same ray.
  G3  ACTIVATIONS the activation family, same ray, with phi' diagnostics.
  G4  PHASE MAP   crossing / no-crossing over (L, F), to test whether the
                  obstruction is organized by width alone or by L/F. Reported as
                  a raw binary map; no scaling law is fitted.

Usage:  python sweep3.py --out sweep3.json [--procs 72] [--only G1,G4]
"""
import argparse, importlib.util, json, os, sys, time, types
from functools import partial
from multiprocessing import Pool

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _m = types.ModuleType("matplotlib"); _m.use = lambda *a, **k: None
    _p = types.ModuleType("matplotlib.pyplot")
    _p.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _m.pyplot = _p
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _m, _p

import linear_boundary as lb
from sweep import graph_zoo, C1_A
from sweep2 import act, operator, mean_field, crossings, zoo6, ODD

RAY = 0.5                      # sigma_n = RAY / mu_max  =>  conic at sqrt(1-RAY^2)
CONIC = float(np.sqrt(1.0 - RAY ** 2))


def phi_diagnostics(name):
    """phi'(0), sup|phi'|, and the decay of phi' at large |x| -- the properties
    that actually matter, rather than the bounded/unbounded taxonomy."""
    x = np.linspace(-40, 40, 20001)
    _, d = act(name, x)
    tail = np.abs(d[np.abs(x) > 20]).max()
    return dict(phi_prime_0=float(np.abs(act(name, np.zeros(1))[1][0])),
                sup_phi_prime=float(np.abs(d).max()),
                phi_prime_tail=float(tail), odd=name in ODD)


def run_ray(pool, A, mu, L, F, S, name="tanh", res=240, smax=3.0):
    ss = np.linspace(0.02, smax, res)
    sn = np.array([RAY / mu])
    g = mean_field(pool, A, ss, sn, L, F, S, name=name)[:, 0]
    return ss, g


def G1_graphs(pool, out, S=32, L=160, F=6):
    print(f"\n=== G1  17 graphs on the GRAPH-ACTIVE ray "
          f"(sigma_n = {RAY}/mu; conic predicts sigma_s = {CONIC:.4f}) ===",
          flush=True)
    rows = []
    for lab, A in graph_zoo():
        mu = float(np.max(np.linalg.eigvalsh(A)))
        ss, g = run_ray(pool, A, mu, L, F, S, "tanh")
        _, gl = run_ray(pool, A, mu, L, F, S, "linear")
        c, cl = crossings(ss, g), crossings(ss, gl)
        rows.append(dict(graph=lab, n=int(A.shape[0]), mu_max=mu,
                         tanh_crossings=c, linear_crossings=cl,
                         tanh_chi_max=float(g.max())))
        print(f"  {lab:16s} n={A.shape[0]:3d} mu={mu:6.3f} | tanh: "
              f"{('NONE' if not c else str(c[:2])):>18s} (max {g.max():+.4f}) "
              f"| linear: {cl[:1]}", flush=True)
    n = sum(1 for r in rows if not r["tanh_crossings"])
    lin = [r["linear_crossings"][0] for r in rows if r["linear_crossings"]]
    print(f"  -> tanh: no crossing on {n}/{len(rows)} graphs. linear crossings "
          f"span [{min(lin):.3f},{max(lin):.3f}] vs conic {CONIC:.4f}"
          if lin else "  -> no linear crossings", flush=True)
    out["G1"] = dict(ray=RAY, conic_sigma_s=CONIC, rows=rows,
                     n_no_crossing=n, n_graphs=len(rows),
                     linear_min=min(lin) if lin else None,
                     linear_max=max(lin) if lin else None)


def G2_operators(pool, out, S=32, L=160, F=6):
    print(f"\n=== G2  graph operators on the graph-active ray ===", flush=True)
    rows = []
    for lab, A0 in zoo6()[:4]:
        for kind in ["raw", "selfloop", "rw", "sym"]:
            A = operator(A0, kind)
            mu = float(np.max(np.abs(np.linalg.eigvals(A))))
            ss, g = run_ray(pool, A, mu, L, F, S, "tanh")
            _, gl = run_ray(pool, A, mu, L, F, S, "linear")
            c, cl = crossings(ss, g), crossings(ss, gl)
            rows.append(dict(graph=lab, operator=kind, mu_max=mu,
                             tanh_crossings=c, linear_crossings=cl,
                             chi_max=float(g.max())))
            print(f"  {lab:12s} {kind:9s} mu={mu:6.3f} tanh: "
                  f"{('NONE' if not c else str(c[:2])):>18s} (max {g.max():+.4f})"
                  f" | linear: {cl[:1]}", flush=True)
    n = sum(1 for r in rows if not r["tanh_crossings"])
    distinct = len({round(r["chi_max"], 4) for r in rows})
    print(f"  -> no crossing in {n}/{len(rows)} cells; {distinct} distinct "
          f"max chi* values across {len(rows)} cells (a graph-free sweep would "
          f"give one per graph)", flush=True)
    out["G2"] = dict(rows=rows, n_no_crossing=n, n_cells=len(rows),
                     n_distinct_chi=distinct)


def G3_activations(pool, out, S=32, L=160, F=6):
    print(f"\n=== G3  activations on the graph-active ray ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    mu = float(np.max(np.linalg.eigvalsh(A)))
    rows = []
    for name in ["tanh", "sublinear", "softsign", "arctan", "erf",
                 "relu", "gelu", "linear"]:
        d = phi_diagnostics(name)
        ss, g = run_ray(pool, A, mu, L, F, S, name)
        c = crossings(ss, g)
        rows.append(dict(activation=name, crossings=c, chi_max=float(g.max()), **d))
        print(f"  {name:10s} odd={str(d['odd']):5s} phi'(0)={d['phi_prime_0']:.3f} "
              f"sup|phi'|={d['sup_phi_prime']:.3f} tail={d['phi_prime_tail']:.2e} "
              f"| {'NONE' if not c else str(c[:2])} max={g.max():+.4f}", flush=True)
    out["G3"] = dict(rows=rows)


def G4_phasemap(pool, out, S=32, res=200):
    print(f"\n=== G4  (L, F) phase map on the graph-active ray ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    mu = float(np.max(np.linalg.eigvalsh(A)))
    Ls = [20, 40, 80, 160, 320, 640]
    Fs = [4, 6, 8, 12, 16, 24, 32]
    rows = []
    print("        " + "".join(f"F={F:<5d}" for F in Fs), flush=True)
    for L in Ls:
        line = f"  L={L:4d} "
        for F in Fs:
            ss, g = run_ray(pool, A, mu, L, F, S, "tanh", res=res)
            c = crossings(ss, g)
            rows.append(dict(L=L, F=F, LoverF=L / F, crossing=bool(c),
                             first_crossing=(c[0] if c else None),
                             chi_max=float(g.max())))
            line += ("  YES  " if c else "  no   ")
        print(line, flush=True)
    # is the boundary organized by F alone, or by L/F?
    crit_F = {}
    for L in Ls:
        no = [r["F"] for r in rows if r["L"] == L and not r["crossing"]]
        crit_F[L] = max(no) if no else None
    print(f"  largest non-crossing F at each L: {crit_F}", flush=True)
    vals = [v for v in crit_F.values() if v is not None]
    verdict = ("WIDTH-ONLY: the largest non-crossing width is the same at every "
               f"depth ({vals[0]}), so the obstruction is set by F, not by L/F."
               if len(set(vals)) == 1 else
               f"DEPTH-DEPENDENT: largest non-crossing F varies with L ({crit_F}); "
               "an L/F reading is worth testing.")
    print(f"  -> {verdict}", flush=True)
    out["G4"] = dict(rows=rows, critical_F_by_L=crit_F, verdict=verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sweep3.json")
    ap.add_argument("--procs", type=int, default=72)
    ap.add_argument("--only", default="G1,G2,G3,G4")
    a = ap.parse_args()
    want = set(a.only.split(","))
    print(f"sweep3: ray sigma_n = {RAY}/mu_max, conic at sigma_s = {CONIC:.4f}",
          flush=True)
    pool = Pool(a.procs)
    out = dict(ray=RAY, conic_sigma_s=CONIC)
    if "G1" in want: G1_graphs(pool, out)
    if "G2" in want: G2_operators(pool, out)
    if "G3" in want: G3_activations(pool, out)
    if "G4" in want: G4_phasemap(pool, out)
    pool.close(); pool.join()
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
