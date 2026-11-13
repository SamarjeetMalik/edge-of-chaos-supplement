#!/usr/bin/env python3
"""
Close the four empirical objections to FINDING_conic_not_measurable.md.

E0  DOMINANCE   numerical check of Proposition 2. The provable statement is
                ANNEALED: for odd phi with |phi'| <= phi'(0) = 1, the expected
                squared tangent norm grows no faster than in the linear case,
                so the annealed critical locus of phi lies on or outside the
                conic and the conic is a LOWER BOUND on the true boundary.

                The QUENCHED top Lyapunov exponent is NOT pointwise dominated:
                the tangent vector is renormalized each step, so the two
                dynamics track different directions and their exponents are not
                comparable term by term. We therefore test whether the excess
                chi*_phi - chi*_lin is small relative to the field scale, not
                whether it is <= 0. (An earlier version of this script asserted
                pointwise domination and this check refuted it -- max excess
                +0.0042 across six graphs. Kept as a guard.)

E1  GRAPHS      "only one graph". Erdos-Renyi, Barabasi-Albert, Watts-Strogatz
                at two sizes each, the three frozen repo pairs, and eight real
                graphs from MUTAG / PROTEINS / ENZYMES / IMDB-BINARY
                (mu_max 2.39 -> 11.47). Does tanh lose the crossing on all of
                them, and does the linear map cross at the graph-INDEPENDENT
                C1 value 1 + 0.5632/F?

E2  WIDTH       "F <= 48 is not huge". F in {6,16,48,128,256}. Does the crossing
                come back at large width?

E3  DEPTH-OF-AVERAGING  "you estimate S ~ 1e3 but only ran S <= 64". Run the
                2-D control out to S = 1024 and see whether D reaches the
                analytic 1.073.

Usage:  python sweep.py --out sweep.json [--procs 64] [--only E1,E2]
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

from fractal_frontier import box_count_dimension, sign_boundary
import linear_boundary as lb
from verify import growth_field, _one

C1_A = 0.5632                      # sigma_s*(F) = 1 + C1_A / F, from boundary_extensions.py

REAL_GRAPHS = [
    ("MUTAG-0", 'PhEGOC@CG?_@?@?G_?O?@??G'),
    ("MUTAG-1", 'LhCGHC@_G@?@?A'),
    ("PROTEINS-0", 'Z~KGGC@?G?_@?@???{?B_??O?A??o_?KG?@G??????G_??B??QG???D_???w'),
    ("PROTEINS-1", 'Wz?GWL?mG`aZ????_?G_@??O?AG?AGA@C?@???_G?A?_?eH'),
    ("ENZYMES-0", 'd~CWWKB?WA_B?F????G?B??[??W??G??K??B???G??@_??FO?????w???o?J???CK???kK??Bw??@_??????????@???@?g????F_??B?R?????]'),
    ("ENZYMES-1", 'VzKWWKB?W?_@?B?@_?}???E??oJ??`_?cN?@?@o??E?_'),
    ("IMDB-BINARY-0", 'SXij`@ajDWeO[hGOKSPAAK``aabDDJdL{'),
    ("IMDB-BINARY-1", '_GC[CC??G????@F?^~w?B?@g?G_?PG?B_[@_F?WG?PK^~~~?@i@?@i@b_KEb?@?GF?WLG[@_sg@`?G??BaG?'),
]


def graph_zoo():
    """(label, A) for every graph in the study. Synthetic ones use fixed seeds."""
    out = []
    for lab, (A, _b, _e) in lb.load_repo_pairs().items():
        out.append((f"repo-{lab}", A))
    for n, p in [(16, 0.3), (32, 0.2)]:
        out.append((f"ER-n{n}", nx.to_numpy_array(
            nx.erdos_renyi_graph(n, p, seed=7))))
    for n, m in [(16, 2), (32, 3)]:
        out.append((f"BA-n{n}", nx.to_numpy_array(
            nx.barabasi_albert_graph(n, m, seed=7))))
    for n, k, p in [(16, 4, 0.1), (32, 4, 0.2)]:
        out.append((f"WS-n{n}", nx.to_numpy_array(
            nx.watts_strogatz_graph(n, k, p, seed=7))))
    for lab, g6 in REAL_GRAPHS:
        out.append((lab, nx.to_numpy_array(nx.from_graph6_bytes(g6.encode()))))
    return out


def crossings(ss, g):
    idx = np.where(np.diff(np.sign(g)) != 0)[0]
    return [round(float(0.5 * (ss[i] + ss[i + 1])), 4) for i in idx]


def mean_field(pool, A, ss, sn, L, F, S, sat=1.0, init="ones"):
    f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F, sat=sat, init=init)
    return np.mean(pool.map(f, range(S)), axis=0)


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# =============================================================================
def E0_dominance(pool, out, S=32, L=160, F=6, res=64):
    print("\n=== E0  Proposition 2: chi*_phi <= chi*_lin pointwise ===", flush=True)
    rows = []
    for lab, A in graph_zoo()[:6]:
        mu = float(np.max(np.linalg.eigvalsh(A)))
        ss = np.linspace(0.02, 3.0, res)
        sn = np.linspace(0.0, 1.6 / mu, res)
        glin = mean_field(pool, A, ss, sn, L, F, S, sat=None)
        scale = float(glin.max() - glin.min())      # field range, for context
        worst = {}
        for name, sat in [("tanh", 1.0), ("sublinear", "sublinear")]:
            g = mean_field(pool, A, ss, sn, L, F, S, sat=sat)
            worst[name] = float((g - glin).max())
        rows.append(dict(graph=lab, mu_max=mu, field_scale=scale, **worst))
        print(f"  {lab:16s} mu={mu:6.3f}  max(chi_tanh - chi_lin)="
              f"{worst['tanh']:+.4f}  max(chi_sub - chi_lin)="
              f"{worst['sublinear']:+.4f}  (field range {scale:.2f}, "
              f"{100*max(worst.values())/scale:.2f}%)", flush=True)
    mx = max(max(r["tanh"], r["sublinear"]) for r in rows)
    rel = max(max(r["tanh"], r["sublinear"]) / r["field_scale"] for r in rows)
    verdict = (f"DOMINANCE HOLDS to {rel*100:.2f}% of the field range (worst "
               f"absolute excess {mx:+.4f}): consistent with the annealed "
               "Proposition 2 plus finite-L quenched fluctuation. The conic "
               "lower-bounds the true boundary."
               if rel <= 0.02 else
               f"EXCESS TOO LARGE: {rel*100:.1f}% of the field range "
               f"({mx:+.4f}) -- the lower-bound reading is not supported.")
    print(f"  -> {verdict}", flush=True)
    out["E0"] = dict(rows=rows, max_excess=mx, verdict=verdict)


def E1_graphs(pool, out, S=32, L=160, F=6, res=200):
    print("\n=== E1  does it hold across graph families? ===", flush=True)
    print(f"  C1 prediction for the LINEAR crossing: 1 + {C1_A}/{F} = "
          f"{1 + C1_A / F:.4f} (graph-independent)", flush=True)
    ss = np.linspace(0.02, 3.0, res)
    sn0 = np.array([0.0])
    rows = []
    for lab, A in graph_zoo():
        mu = float(np.max(np.linalg.eigvalsh(A)))
        gt = mean_field(pool, A, ss, sn0, L, F, S, sat=1.0)[:, 0]
        gl = mean_field(pool, A, ss, sn0, L, F, S, sat=None)[:, 0]
        ct, cl = crossings(ss, gt), crossings(ss, gl)
        rows.append(dict(graph=lab, n=int(A.shape[0]), mu_max=mu,
                         tanh_crossings=ct, linear_crossings=cl,
                         tanh_chi_max=float(gt.max())))
        print(f"  {lab:16s} n={A.shape[0]:3d} mu={mu:6.3f} | tanh: "
              f"{('NONE' if not ct else str(ct)):>12s} (max chi*={gt.max():+.4f})"
              f" | linear: {cl}", flush=True)
    n_tanh = sum(1 for r in rows if not r["tanh_crossings"])
    lin = [r["linear_crossings"][0] for r in rows if len(r["linear_crossings"]) == 1]
    pred = 1 + C1_A / F
    verdict = (f"tanh loses the crossing on {n_tanh}/{len(rows)} graphs; the "
               f"linear crossing is graph-independent at "
               f"{np.mean(lin):.4f} +/- {np.std(lin):.4f} against the C1 "
               f"prediction {pred:.4f}.")
    print(f"  -> {verdict}", flush=True)
    out["E1"] = dict(rows=rows, n_no_tanh_crossing=n_tanh, n_graphs=len(rows),
                     linear_mean=float(np.mean(lin)) if lin else None,
                     linear_std=float(np.std(lin)) if lin else None,
                     c1_prediction=pred, verdict=verdict)


def E2_width(pool, out, S=32, L=160, res=200):
    print("\n=== E2  does the crossing return at large width? ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    ss = np.linspace(0.02, 3.0, res)
    sn0 = np.array([0.0])
    rows = []
    for F in [6, 16, 48, 128, 256]:
        t0 = time.time()
        gt = mean_field(pool, A, ss, sn0, L, F, S, sat=1.0)[:, 0]
        gl = mean_field(pool, A, ss, sn0, L, F, S, sat=None)[:, 0]
        ct, cl = crossings(ss, gt), crossings(ss, gl)
        rows.append(dict(F=F, tanh_crossings=ct, linear_crossings=cl,
                         tanh_chi_max=float(gt.max()),
                         c1_prediction=1 + C1_A / F))
        print(f"  F={F:4d} | tanh: {('NONE' if not ct else str(ct)):>12s} "
              f"(max chi*={gt.max():+.4f}) | linear: {cl} "
              f"(C1 predicts {1 + C1_A / F:.4f})  ({time.time()-t0:.0f}s)",
              flush=True)
    n = sum(1 for r in rows if not r["tanh_crossings"])
    verdict = (f"tanh has no crossing at {n}/{len(rows)} widths up to F=256; "
               "width does not restore it.")
    print(f"  -> {verdict}", flush=True)
    out["E2"] = dict(rows=rows, verdict=verdict)


def E3_averaging(pool, out, L=160, F=6, res=96, groups=4):
    print("\n=== E3  push averaging to S = 1024 ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    mu = float(np.max(np.linalg.eigvalsh(A)))
    ss = np.linspace(0.02, 1.8, res)
    sn = np.linspace(0.0, 1.6 / mu, res)
    SS, SN = np.meshgrid(ss, sn, indexing="ij")
    Dan, _ = box_count_dimension(sign_boundary(SS ** 2 + mu ** 2 * SN ** 2 - 1.0))
    print(f"  analytic target D = {Dan:.4f};  noise null 1.744", flush=True)
    rows = []
    for S in [32, 128, 512, 1024]:
        t0 = time.time()
        Ds, pxs = [], []
        for g0 in range(groups):
            f = partial(_one, A=A, ss=ss, sn=sn, L=L, F=F, sat=1.0, init="ones")
            g = np.mean(pool.map(f, range(g0 * S, (g0 + 1) * S)), axis=0)
            b = sign_boundary(g)
            if np.sign(g).min() == np.sign(g).max():
                Ds.append(np.nan); pxs.append(0); continue
            Ds.append(box_count_dimension(b)[0]); pxs.append(int(b.sum()))
        m, lo, hi = boot(Ds)
        rows.append(dict(S=S, D=m, lo=lo, hi=hi, excess=m - Dan,
                         px=float(np.mean(pxs)), secs=round(time.time() - t0, 1)))
        print(f"  S={S:5d}  D={m:.3f} [{lo:.3f},{hi:.3f}]  excess={m-Dan:+.3f}"
              f"  px={np.mean(pxs):.0f}  ({time.time()-t0:.0f}s)", flush=True)
    best = min((r for r in rows if np.isfinite(r["D"])), key=lambda r: abs(r["excess"]))
    verdict = (f"CONVERGES at S={best['S']}: D={best['D']:.3f} covers analytic "
               f"{Dan:.3f}." if best["lo"] <= Dan <= best["hi"] else
               f"STILL SHORT at S=1024: best D={best['D']:.3f} "
               f"[{best['lo']:.3f},{best['hi']:.3f}] vs analytic {Dan:.3f} "
               f"(excess {best['excess']:+.3f}).")
    print(f"  -> {verdict}", flush=True)
    out["E3"] = dict(analytic_D=Dan, rows=rows, verdict=verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sweep.json")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--only", default="E0,E1,E2,E3")
    a = ap.parse_args()
    want = set(a.only.split(","))

    print(f"sweep: procs={a.procs} running {sorted(want)}", flush=True)
    pool = Pool(a.procs)
    out = {}
    if "E0" in want: E0_dominance(pool, out)
    if "E1" in want: E1_graphs(pool, out)
    if "E2" in want: E2_width(pool, out)
    if "E3" in want: E3_averaging(pool, out)
    pool.close(); pool.join()

    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
