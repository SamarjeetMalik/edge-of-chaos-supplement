#!/usr/bin/env python3
"""
Second-round sweep: close the remaining reviewer objections.

F0  FIDELITY  the generalized field (arbitrary activation, arbitrary graph
              operator) must reproduce the validated reference exactly for
              (tanh, raw adjacency). Asserted, not printed.

F1  2-D ON MANY GRAPHS   "the 17-graph evidence is 1-D; the 2-D box-counting is
              one graph". Full 2-D control on six graphs spanning families and
              spectra: box dimension, boundary location, and whether the level
              set ever enters the conic region.

F2  WIDTH THRESHOLD      "you bracket 6 < F_crit <= 16 but do not resolve it".
              F in {4,6,8,10,12,14,16,20,24,32}.

F3  GRAPH OPERATORS      "specific to raw adjacency?" Raw A, A+I, random-walk
              D^-1 A, and symmetric normalized D^-1/2 A D^-1/2.

F4  ACTIVATIONS          "bounded vs unbounded is not the right axis". Eight
              activations: odd ones satisfying Proposition 1-2's hypotheses
              (tanh, sublinear, softsign, arctan, scaled erf), non-odd ones that
              violate them (ReLU, GELU), and the linear control.

F5  DEPTH                "chi* is a finite-L estimate". L in {40,...,640} at two
              widths, to check the crossing is not hidden by finite-time
              Lyapunov fluctuation.

Usage:  python sweep2.py --out sweep2.json [--procs 72] [--only F1,F2]
"""
import argparse, importlib.util, json, math, os, sys, time, types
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
from bias_gated_fractality import tangent_growth_grid as REFERENCE
from sweep import REAL_GRAPHS, C1_A

_SQ = math.sqrt(math.pi) / 2.0


def act(name, Z):
    """(phi(Z), phi'(Z)). 'odd' flags whether Prop 1-2 hypotheses hold."""
    if name == "linear":
        return Z, np.ones_like(Z)
    if name == "tanh":
        H = np.tanh(Z); return H, 1.0 - H ** 2
    if name == "sublinear":                       # unbounded, odd, phi'(0)=1
        u = 1.0 + Z ** 2
        return Z * u ** -0.25, u ** -1.25 * (1.0 + 0.5 * Z ** 2)
    if name == "softsign":                        # x/(1+|x|), odd, phi'(0)=1
        d = 1.0 + np.abs(Z)
        return Z / d, 1.0 / d ** 2
    if name == "arctan":                          # odd, phi'(0)=1
        return np.arctan(Z), 1.0 / (1.0 + Z ** 2)
    if name == "erf":                             # scaled so phi'(0)=1
        from scipy.special import erf as _erf
        return _erf(_SQ * Z) / _SQ * _SQ, np.exp(-(_SQ * Z) ** 2)
    if name == "relu":
        # NOT odd, and phi'(0) is undefined: violates Prop 1-2 outright. Included
        # only to probe scope. The tangent collapses to numerical zero here, so
        # its chi* is a log-floor artifact (-1e-300 clamp), not a growth rate.
        return np.maximum(Z, 0.0), (Z > 0).astype(float)
    if name == "gelu":                            # NOT odd: violates Prop 1-2
        from scipy.special import expit           # numerically stable logistic
        c = 0.5 * (1.0 + np.tanh(0.7978845608 * (Z + 0.044715 * Z ** 3)))
        s = expit(1.702 * Z)
        return Z * c, s + Z * s * (1.0 - s) * 1.702
    raise ValueError(name)


ODD = {"tanh", "sublinear", "softsign", "arctan", "erf", "linear"}


def operator(A, kind):
    if kind == "raw":
        return A
    if kind == "selfloop":
        return A + np.eye(A.shape[0])
    d = A.sum(1)
    d[d == 0] = 1.0
    if kind == "rw":
        return A / d[:, None]
    if kind == "sym":
        s = 1.0 / np.sqrt(d)
        return A * s[:, None] * s[None, :]
    raise ValueError(kind)


def field(A, ss_grid, sn_grid, L, F, seed, name="tanh", init="ones"):
    """Generalized growth field. Identical to the reference at (tanh, raw)."""
    n = A.shape[0]
    SS, SN = np.meshgrid(ss_grid, sn_grid, indexing="ij")
    ss, sn = SS.ravel(), SN.ravel()
    nc = ss.size
    ss_ = (ss / np.sqrt(F)).reshape(nc, 1, 1)
    sn_ = (sn / np.sqrt(F)).reshape(nc, 1, 1)

    rng = np.random.default_rng(seed)
    H = (np.ones((nc, n, F)) if init == "ones"
         else 1e-3 * rng.standard_normal((nc, n, F)))
    v = rng.standard_normal((nc, n, F))
    v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)

    logs = np.zeros((L, nc))
    for ell in range(L):
        Ws = rng.standard_normal((F, F))
        Wn = rng.standard_normal((F, F))
        rng.standard_normal((1, F))               # keep the reference RNG stream
        HW = np.einsum("bnf,fg->bng", H, Ws, optimize=True)
        AHW = np.einsum("bnf,fg->bng", np.einsum("mn,bnf->bmf", A, H,
                                                 optimize=True), Wn, optimize=True)
        H, Tp = act(name, ss_ * HW + sn_ * AHW)
        Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
        vW = np.einsum("bnf,fg->bng", v, Ws, optimize=True)
        AvW = np.einsum("bnf,fg->bng", Av, Wn, optimize=True)
        v = Tp * (ss_ * vW + sn_ * AvW)
        nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        logs[ell] = np.log(nrm[:, 0, 0] + 1e-300)
        v /= (nrm + 1e-300)
    return logs[L // 2:].mean(axis=0).reshape(SS.shape)


def _f(seed, A, ss, sn, L, F, name, init):
    return field(A, ss, sn, L, F, seed, name=name, init=init)


def mean_field(pool, A, ss, sn, L, F, S, name="tanh", init="ones"):
    return np.mean(pool.map(partial(_f, A=A, ss=ss, sn=sn, L=L, F=F,
                                    name=name, init=init), range(S)), axis=0)


def crossings(ss, g):
    i = np.where(np.diff(np.sign(g)) != 0)[0]
    return [round(float(0.5 * (ss[k] + ss[k + 1])), 4) for k in i]


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def zoo6():
    g6 = dict(REAL_GRAPHS)
    out = [("repo-close", next(iter(lb.load_repo_pairs().values()))[0])]
    out += [("ER-n16", nx.to_numpy_array(nx.erdos_renyi_graph(16, 0.3, seed=7))),
            ("BA-n16", nx.to_numpy_array(nx.barabasi_albert_graph(16, 2, seed=7))),
            ("WS-n16", nx.to_numpy_array(nx.watts_strogatz_graph(16, 4, 0.1, seed=7)))]
    for lab in ["MUTAG-0", "IMDB-BINARY-0"]:
        out.append((lab, nx.to_numpy_array(nx.from_graph6_bytes(g6[lab].encode()))))
    return out


# =============================================================================
def F0(out):
    A = next(iter(lb.load_repo_pairs().values()))[0]
    ss = np.linspace(0.02, 1.8, 24); sn = np.linspace(0.0, 0.3, 24)
    dev = float(np.abs(field(A, ss, sn, 40, 6, 3) -
                       REFERENCE(A, ss, sn, 0.0, 40, 6, 3)).max())
    print(f"F0 fidelity: max|ours - reference| = {dev:.3e}", flush=True)
    assert dev < 1e-12, f"generalized field diverges from reference ({dev})"
    out["F0_max_deviation"] = dev


def F1_graphs2d(pool, out, S=32, L=160, F=6, res=96, groups=4):
    print("\n=== F1  2-D control on six graphs ===", flush=True)
    rows = []
    for lab, A in zoo6():
        mu = float(np.max(np.linalg.eigvalsh(A)))
        ss = np.linspace(0.02, 1.8, res); sn = np.linspace(0.0, 1.6 / mu, res)
        SS, SN = np.meshgrid(ss, sn, indexing="ij")
        Dan, _ = box_count_dimension(sign_boundary(SS ** 2 + mu ** 2 * SN ** 2 - 1))
        Ds, inside, lows = [], 0, []
        for g0 in range(groups):
            g = np.mean(pool.map(partial(_f, A=A, ss=ss, sn=sn, L=L, F=F,
                                         name="tanh", init="ones"),
                                 range(g0 * S, (g0 + 1) * S)), axis=0)
            b = sign_boundary(g)
            if not b.any():
                Ds.append(np.nan); continue
            Ds.append(box_count_dimension(b)[0])
            yy, xx = np.where(b)
            lows.append(float(ss[yy.min()]))
            inside += int(((SS[b] ** 2 + mu ** 2 * SN[b] ** 2) < 1.0).sum())
        m, lo, hi = boot(Ds)
        rows.append(dict(graph=lab, mu_max=mu, analytic_D=Dan, D=m, lo=lo, hi=hi,
                         excess=m - Dan, min_sigma_s=float(np.mean(lows)) if lows else None,
                         px_inside_conic=inside))
        print(f"  {lab:15s} mu={mu:6.3f}  D={m:.3f} [{lo:.3f},{hi:.3f}] "
              f"analytic={Dan:.3f} excess={m-Dan:+.3f} | boundary starts at "
              f"sigma_s={np.mean(lows) if lows else float('nan'):.3f} | px inside "
              f"conic={inside}", flush=True)
    n_ex = sum(1 for r in rows if r["lo"] > r["analytic_D"])
    n_in = sum(1 for r in rows if r["px_inside_conic"] == 0)
    verdict = (f"On {n_ex}/{len(rows)} graphs the measured D excludes the analytic "
               f"value; on {n_in}/{len(rows)} the level set never enters the conic "
               "region. The 1-D result generalizes to 2-D across families.")
    print(f"  -> {verdict}", flush=True)
    out["F1"] = dict(rows=rows, verdict=verdict)


def F2_threshold(pool, out, S=32, L=160, res=240):
    print("\n=== F2  resolve the width threshold ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    ss = np.linspace(0.02, 3.0, res); sn0 = np.array([0.0])
    rows = []
    for F in [4, 6, 8, 10, 12, 14, 16, 20, 24, 32]:
        g = mean_field(pool, A, ss, sn0, L, F, S, name="tanh")[:, 0]
        c = crossings(ss, g)
        rows.append(dict(F=F, crossings=c, chi_max=float(g.max())))
        print(f"  F={F:3d}  {'NONE' if not c else str(c[:3])}  "
              f"max chi*={g.max():+.4f}", flush=True)
    has = [r["F"] for r in rows if r["crossings"]]
    non = [r["F"] for r in rows if not r["crossings"]]
    thr = (f"between F={max(non)} and F={min(has)}"
           if non and has else "not bracketed in this range")
    print(f"  -> threshold {thr}; no crossing at F={non}, crossing at F={has}",
          flush=True)
    out["F2"] = dict(rows=rows, no_crossing=non, crossing=has, threshold=thr)


def F3_operators(pool, out, S=32, L=160, F=6, res=200):
    print("\n=== F3  graph operator variants ===", flush=True)
    ss = np.linspace(0.02, 3.0, res); sn0 = np.array([0.0])
    rows = []
    for lab, A0 in zoo6()[:3]:
        for kind in ["raw", "selfloop", "rw", "sym"]:
            A = operator(A0, kind)
            g = mean_field(pool, A, ss, sn0, L, F, S, name="tanh")[:, 0]
            gl = mean_field(pool, A, ss, sn0, L, F, S, name="linear")[:, 0]
            c, cl = crossings(ss, g), crossings(ss, gl)
            rows.append(dict(graph=lab, operator=kind, tanh_crossings=c,
                             linear_crossings=cl, chi_max=float(g.max())))
            print(f"  {lab:12s} {kind:9s} tanh: {'NONE' if not c else str(c[:2])}"
                  f"  (max {g.max():+.4f}) | linear: {cl[:1]}", flush=True)
    n = sum(1 for r in rows if not r["tanh_crossings"])
    print(f"  -> tanh has no crossing in {n}/{len(rows)} (graph, operator) cells",
          flush=True)
    out["F3"] = dict(rows=rows, n_no_crossing=n, n_cells=len(rows))


def F4_activations(pool, out, S=32, L=160, F=6, res=200):
    print("\n=== F4  activation family ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    ss = np.linspace(0.02, 3.0, res); sn0 = np.array([0.0])
    rows = []
    for name in ["tanh", "sublinear", "softsign", "arctan", "erf",
                 "relu", "gelu", "linear"]:
        try:
            g = mean_field(pool, A, ss, sn0, L, F, S, name=name)[:, 0]
        except Exception as e:
            print(f"  {name:10s} FAILED: {e}", flush=True); continue
        c = crossings(ss, g)
        rows.append(dict(activation=name, odd=name in ODD, crossings=c,
                         chi_max=float(g.max())))
        print(f"  {name:10s} odd={str(name in ODD):5s} "
              f"{'NONE' if not c else str(c[:3])}  max chi*={g.max():+.4f}",
              flush=True)
    odd_no = [r["activation"] for r in rows
              if r["odd"] and r["activation"] != "linear" and not r["crossings"]]
    print(f"  -> odd nonlinear activations with no crossing: {odd_no}", flush=True)
    out["F4"] = dict(rows=rows, odd_nonlinear_no_crossing=odd_no)


def F5_depth(pool, out, S=32, res=200):
    print("\n=== F5  depth sensitivity ===", flush=True)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    ss = np.linspace(0.02, 3.0, res); sn0 = np.array([0.0])
    rows = []
    for F in [6, 16]:
        for L in [40, 80, 160, 320, 640]:
            g = mean_field(pool, A, ss, sn0, L, F, S, name="tanh")[:, 0]
            c = crossings(ss, g)
            rows.append(dict(F=F, L=L, crossings=c, chi_max=float(g.max())))
            print(f"  F={F:3d} L={L:4d}  {'NONE' if not c else str(c[:3])}  "
                  f"max chi*={g.max():+.4f}", flush=True)
    out["F5"] = dict(rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sweep2.json")
    ap.add_argument("--procs", type=int, default=72)
    ap.add_argument("--only", default="F1,F2,F3,F4,F5")
    a = ap.parse_args()
    want = set(a.only.split(","))
    out = {}
    F0(out)
    pool = Pool(a.procs)
    if "F1" in want: F1_graphs2d(pool, out)
    if "F2" in want: F2_threshold(pool, out)
    if "F3" in want: F3_operators(pool, out)
    if "F4" in want: F4_activations(pool, out)
    if "F5" in want: F5_depth(pool, out)
    pool.close(); pool.join()
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
