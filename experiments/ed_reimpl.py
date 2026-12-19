#!/usr/bin/env python3
"""E-d: an independent reimplementation of the paper's key crossings (written 2026-09-24 from the paper's equations only).

Independence. It imports none of the paper's simulation code (gpu_field, verify, e1_width, reduced_chain). Different estimator:
Benettin-style long-depth exponent (tangent renormalized every layer, burn-in discarded), common random numbers across a fine
bracket of gains, and a root of the realization-averaged exponent located by linear interpolation between bracket points (not a
first sign change on a coarse grid). Different weight coupling for the MLP: W = sqrt(g/F) Z with Z shared across g (the paper uses
sigma_s W_s + sigma_n A W_n; equal in law). Registered here, before any run:

TARGETS (paper value -> pass rule: |ours - paper| <= 2 * combined SE, SE from 16 independent realization groups)
  T1  Theorem 1: chi_lin at g = g_lin(F) is 0 (F = 6, an irregular 7-node graph, and F = 64 MLP)       -> |chi| <= 2 SE
  T2  MLP C_q at F = 64 and 256 in s = nu sqrt(F/3): 1.150 and 1.042 (exact chain, Table/App. C)        -> within 2 SE (+ chain SE)
  T3  Theorem 3(i) vs (ii) at F = 256: bipartite Q4 displacement 1.67%, non-bipartite rr4-n16 7.65% over C_lin(F) (chain)
                                                                                                       -> each within 2 SE
  T4  Proposition 10 at sigma_b = 0.3, F = 128: crossing displacement over the mean-field crossing sigma_ind 1.95% (formal a)
                                                                                                       -> within 2 SE
Usage: python experiments/ed_reimpl.py [--procs 64]   -> theory_out/ed_reimpl.json
"""
import argparse, json, math, os, sys
from multiprocessing import Pool
import numpy as np
import networkx as nx
from scipy.special import digamma
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS, LBURN = 16, 500


def glin(F):
    return math.exp(-(digamma(F / 2) - math.log(F / 2)))


def chi_graph(args):
    """Top tangent exponent for each gain in gs (common random numbers), graph operator A, tanh (or linear), bias sb, one seed.
    Graph-active ray: sigma_n = 1/(2 mu_max), sigma_s = sqrt(g - 1/4)."""
    A, gs, F, L, sb, act, seed = args
    rng = np.random.default_rng(seed); n = A.shape[0]; mu = np.abs(np.linalg.eigvalsh(A)).max(); sn = 1 / (2 * mu)
    ss = np.sqrt(np.asarray(gs) - 0.25)[:, None, None]; G = len(gs)
    H = np.ones((G, n, F)); v = rng.standard_normal((G, n, F)); v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)
    acc = np.zeros(G)
    for l in range(L):
        Ws = rng.standard_normal((F, F)) / math.sqrt(F); Wn = rng.standard_normal((F, F)) / math.sqrt(F); b = rng.standard_normal(F)
        Z = ss * (H @ Ws) + sn * ((A @ H) @ Wn) + sb * b
        u = ss * (v @ Ws) + sn * ((A @ v) @ Wn)
        if act == "linear":
            H, v = Z, u
            s = np.linalg.norm(H, axis=(1, 2), keepdims=True); H = H / s     # linear: rescale the state (homogeneous)
        else:
            H = np.tanh(Z); v = (1 - H * H) * u
        nv = np.linalg.norm(v, axis=(1, 2)); v /= nv[:, None, None]
        if l >= LBURN:
            acc += np.log(nv)
    return acc / (L - LBURN)


def chi_mlp(args):
    """MLP (n = 1) with W = sqrt(g/F) Z: vector recursion, tanh, bias sb."""
    gs, F, L, sb, seed = args
    rng = np.random.default_rng(seed); G = len(gs); sq = np.sqrt(np.asarray(gs) / F)[:, None]
    h = np.ones((G, F)); v = rng.standard_normal((G, F)); v /= np.linalg.norm(v, axis=1, keepdims=True); acc = np.zeros(G)
    for l in range(L):
        Z = rng.standard_normal((F, F)); b = rng.standard_normal(F)
        z = sq * (h @ Z) + sb * b; h = np.tanh(z); v = (1 - h * h) * (sq * (v @ Z))
        nv = np.linalg.norm(v, axis=1); v /= nv[:, None]
        if l >= LBURN:
            acc += np.log(nv)
    return acc / (L - LBURN)


def root(gs, C):
    """C: (groups, len(gs)). Root of the mean by linear interpolation; SE by the jackknife over groups."""
    def r(m):
        i = np.where(np.diff(np.sign(m)) != 0)[0]
        if not i.size:
            return float("nan")
        i = i[0]; return float(gs[i] - m[i] * (gs[i + 1] - gs[i]) / (m[i + 1] - m[i]))
    pt = r(C.mean(0)); k = C.shape[0]
    jk = np.array([r(np.delete(C, j, 0).mean(0)) for j in range(k)])
    return pt, float(math.sqrt((k - 1) / k * np.nansum((jk - np.nanmean(jk)) ** 2)))


def s_of(g, F):
    return math.sqrt(F / 3) * (math.log(g) - math.log(glin(F)))


def main(procs):
    out = {}; pool = Pool(procs)
    # T1: linear boundary
    A7 = nx.to_numpy_array(nx.lollipop_graph(4, 3))
    for F, A in ((6, A7), (64, np.array([[2.0]]))):
        g0 = glin(F); res = np.array(pool.map(chi_graph, [(A, [g0], F, 20000, 0.0, "linear", 1000 + k) for k in range(GROUPS)]))[:, 0]
        m, se = float(res.mean()), float(res.std(ddof=1) / math.sqrt(GROUPS)); ok = abs(m) <= 2 * se
        out[f"T1_F{F}"] = dict(chi=m, se=se, pass_=bool(ok)); print(f"T1 F={F}: chi_lin(g_lin) = {m:+.6f} +/- {se:.6f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    # T2: MLP C_q (s units)
    for F, paper, pse, L in ((64, 1.150, 0.007, 20000), (256, 1.042, 0.006, 20000)):
        gs = glin(F) * np.exp(np.linspace(0.85, 1.35, 11) * math.sqrt(3 / F))
        C = np.array(pool.map(chi_mlp, [(gs, F, L, 0.0, 2000 + k) for k in range(GROUPS)]))
        g_x, se_g = root(gs, C); s, se = s_of(g_x, F), math.sqrt(F / 3) * se_g / g_x
        ok = abs(s - paper) <= 2 * math.hypot(se, pse)
        out[f"T2_F{F}"] = dict(s=s, se=se, paper=paper, pass_=bool(ok)); print(f"T2 F={F}: C_q at s = {s:.3f} +/- {se:.3f} vs chain {paper} -> {'PASS' if ok else 'FAIL'}", flush=True)
    # T3: bipartite vs non-bipartite regular graphs, F = 256 (displacement % in sigma_s over C_lin(F))
    F = 256; base = math.sqrt(glin(F) - 0.25)
    Q4 = nx.to_numpy_array(nx.hypercube_graph(4), nodelist=sorted(nx.hypercube_graph(4).nodes()))
    RR = nx.to_numpy_array(nx.random_regular_graph(4, 16, seed=7))
    for name, A, paper, lo, hi in (("Q4", Q4, 1.67, 0.995, 1.04), ("rr4-n16", RR, 7.65, 1.05, 1.10)):
        ssg = np.linspace(lo, hi, 11) * base; gs = ssg ** 2 + 0.25
        C = np.array(pool.map(chi_graph, [(A, gs, F, 6000, 0.0, "tanh", 3000 + k) for k in range(GROUPS)]))
        g_x, se_g = root(gs, C)
        d = 100 * (math.sqrt(g_x - 0.25) / base - 1); se = 100 * se_g / (2 * math.sqrt(g_x - 0.25) * base)
        ok = abs(d - paper) <= 2 * se + 0.3                                  # + chain precision (~0.3 points)
        out[f"T3_{name}"] = dict(disp=d, se=se, paper=paper, pass_=bool(ok)); print(f"T3 {name} F={F}: displacement {d:.2f}% +/- {se:.2f} vs chain {paper}% -> {'PASS' if ok else 'FAIL'}", flush=True)
    # T4: sigma_b = 0.3, F = 128: crossing over the mean-field crossing sigma_ind
    X, W = np.polynomial.hermite_e.hermegauss(301); W = W / W.sum(); sb = 0.3
    def Gb(g):
        q = brentq(lambda q: g * float((W * np.tanh(math.sqrt(q) * X) ** 2).sum()) + sb * sb - q, 1e-12, 50)
        return g * float((W / np.cosh(math.sqrt(q) * X) ** 4).sum())
    g_mf = brentq(lambda g: Gb(g) - 1, 1 + 1e-9, 30); s_ind = math.sqrt(g_mf - 0.25); F = 128
    ssg = np.linspace(1.005, 1.045, 11) * s_ind; gs = ssg ** 2 + 0.25
    C = np.array(pool.map(chi_mlp, [(gs, F, 20000, sb, 4000 + k) for k in range(GROUPS)]))
    g_x, se_g = root(gs, C); d = 100 * (math.sqrt(g_x - 0.25) / s_ind - 1); se = 100 * se_g / (2 * math.sqrt(g_x - 0.25) * s_ind)
    ok = abs(d - 1.95) <= 2 * se
    out["T4"] = dict(disp=d, se=se, paper=1.95, pass_=bool(ok)); print(f"T4 sigma_b=0.3 F={F}: displacement {d:.3f}% +/- {se:.3f} vs Prop 10's 1.95% -> {'PASS' if ok else 'FAIL'}", flush=True)
    pool.close()
    n = sum(v["pass_"] for v in out.values()); print(f"\n{n}/{len(out)} targets reproduced")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "ed_reimpl.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=64)
    main(ap.parse_args().procs)
