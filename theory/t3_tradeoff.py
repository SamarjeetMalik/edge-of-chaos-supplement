#!/usr/bin/env python3
"""T3 trade-off (2026-09-23). One linear step from tangent v (n x F): u = s_s v W_s + s_n (A v) W_n, W ~ N(0, 1/F).
Given v, the columns of u are iid N(0, C), C = (s_s^2 v v^T + s_n^2 A v v^T A)/F, so
    D(v) := E log(||u||^2/||v||^2) = log R(v) + Pen(spec C),   R = s_s^2 + s_n^2 ||Av||^2/||v||^2 <= g.
CLAIM (proved in app:irregular): if log(g/s2^2) >= 2/(F-2), s2^2 = s_s^2 + s_n^2 mu2^2 (mu2 = second-largest |eig A|),
then D(v) <= log g + 2 gamma_F = 2 chi_lin(F) for EVERY v; the intermediate bound is
    D(v) <= log R + 2 gamma_F + 2 b/(F-2),   b = share of tr C off the top eigenvector.
(a) checks D(v) (Monte Carlo) against the intermediate bound and against 2 chi_lin, on random v of varying spread;
(b) gives the bipartite counterexample, where the gap condition fails.
(c) NONLINEAR RATIO STEP (the remaining gap): along tanh trajectories, is the time average of ||v'||^2/||u||^2
    below the time average of m_w (the tangent-weighted mean of E phi'^2 at the conditional variances)?"""
import os, sys, math, json, numpy as np, networkx as nx
from scipy.special import digamma
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)
gam = lambda F: 0.5 * (digamma(F / 2) - math.log(F / 2))
xs, ws = np.polynomial.hermite_e.hermegauss(120); ws = ws / ws.sum()

def D_mc(A, v, ss, sn, F, N=40000):
    C = (ss ** 2 * v @ v.T + sn ** 2 * (A @ v) @ (A @ v).T) / F
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    Y = rng.chisquare(F, (N, lam.size))
    return float(np.mean(np.log(Y @ lam)) - math.log((v ** 2).sum())), C

def parts(A, v, ss, sn, F):
    ev, E = np.linalg.eigh(A); k = int(np.argmax(np.abs(ev))); e1 = E[:, k]
    Av = A @ v; R = (ss ** 2 * (v ** 2).sum() + sn ** 2 * (Av ** 2).sum()) / (v ** 2).sum()
    g = ss ** 2 + sn ** 2 * ev[k] ** 2
    y1 = e1 @ v; T = R * (v ** 2).sum(); b = 1 - g * (y1 ** 2).sum() / T
    mu2 = np.sort(np.abs(ev))[-2]; s2 = ss ** 2 + sn ** 2 * mu2 ** 2
    return R, g, b, s2

def part_ab():
    print("(a) linear trade-off: D(v) vs intermediate bound vs 2 chi_lin(F)")
    for name, A, F in (("path-n12 (gap large)", nx.to_numpy_array(nx.path_graph(12)), 24),
                       ("lollipop-8-6", nx.to_numpy_array(nx.lollipop_graph(8, 6)), 16),
                       ("lollipop-8-6", nx.to_numpy_array(nx.lollipop_graph(8, 6)), 6)):
        mu = np.abs(np.linalg.eigvalsh(A)).max(); ss, sn = 1.0, 1 / (2 * mu)
        ev, E = np.linalg.eigh(A); k = int(np.argmax(np.abs(ev)))
        R0, g, _, s2 = parts(A, np.outer(E[:, k], np.ones(F)), ss, sn, F)
        cond = math.log(g / s2) >= 2 / (F - 2)
        worst, worst_int = -9, -9
        for spread in (0.0, 0.05, 0.2, 0.5, 1.0):
            for _ in range(8):
                v = np.outer(E[:, k], rng.standard_normal(F)) + spread * rng.standard_normal((A.shape[0], F))
                d, _ = D_mc(A, v, ss, sn, F); R, g, b, s2 = parts(A, v, ss, sn, F)
                worst = max(worst, d - (math.log(g) + 2 * gam(F)))
                worst_int = max(worst_int, d - (math.log(R) + 2 * gam(F) + 2 * b / (F - 2)))
        print(f"  {name:22s} F={F:3d}  log(g/s2)={math.log(g/s2):.3f} vs 2/(F-2)={2/(F-2):.3f} -> condition {'HOLDS' if cond else 'fails'};"
              f"  max[D - intermediate] = {worst_int:+.4f} (must be <= 0)   max[D - 2chi_lin] = {worst:+.4f}")
    print("(b) bipartite counterexample (star-n9, +mu and -mu eigenvectors, equal split, orthogonal channels):")
    A = nx.to_numpy_array(nx.star_graph(8)); ev, E = np.linalg.eigh(A); F = 6
    mu = ev.max(); ss, sn = 1.0, 1 / (2 * mu); ip, im = int(np.argmax(ev)), int(np.argmin(ev))
    y1 = np.zeros(F); y1[0] = 1; y2 = np.zeros(F); y2[1] = 1
    for name, v in (("top eigvec only (rank 1)", np.outer(E[:, ip], y1)), ("+mu/-mu split (rank 2)", np.outer(E[:, ip], y1) + np.outer(E[:, im], y2))):
        d, _ = D_mc(A, v, ss, sn, F, N=400000); g = ss ** 2 + sn ** 2 * mu ** 2
        print(f"  {name:26s} D - 2chi_lin = {d - (math.log(g) + 2 * gam(F)):+.4f}")

def mfun(q, dphi):
    return float((ws * dphi(np.sqrt(q) * xs) ** 2).sum())

def part_c():
    print("(c) nonlinear ratio step, time averages along tanh trajectories (sigma_s = 1.5, graph-active ray, L = 400, 16 runs)")
    G = json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]
    names = ["star-n40", "doublestar-24-24", "wheel-n32", "ENZYMES-g5", "NCI1-g2", "barbell-14-20", "ba-n48-m1", "PROTEINS-g0"]
    dphi = lambda z: 1 / np.cosh(z) ** 2
    out = {}
    for F in (6, 24):
        for nm in names:
            A = nx.to_numpy_array(nx.from_graph6_bytes(next(g for g in G if g["graph"] == nm)["g6"].encode()))
            n = A.shape[0]; mu = np.abs(np.linalg.eigvalsh(A)).max(); ss, sn = 1.5, 1 / (2 * mu)
            rat, mw = [], []
            for r in range(16):
                rr = np.random.default_rng(100 + r); H = np.ones((n, F)); v = rr.standard_normal((n, F)); v /= np.linalg.norm(v)
                for l in range(400):
                    q = (ss ** 2 * (H ** 2).sum(1) + sn ** 2 * ((A @ H) ** 2).sum(1)) / F
                    s = (ss ** 2 * (v ** 2).sum(1) + sn ** 2 * ((A @ v) ** 2).sum(1)) / F
                    Ws = rr.standard_normal((F, F)) / math.sqrt(F); Wn = rr.standard_normal((F, F)) / math.sqrt(F)
                    Z = ss * H @ Ws + sn * (A @ H) @ Wn; u = ss * v @ Ws + sn * (A @ v) @ Wn
                    vn = dphi(Z) * u
                    if l >= 200:
                        rat.append(float((vn ** 2).sum() / (u ** 2).sum()))
                        mw.append(float((s / s.sum()) @ np.array([mfun(qi, dphi) for qi in q])))
                    H = np.tanh(Z); nr = np.linalg.norm(vn); v = vn / nr
            rat, mw = np.array(rat), np.array(mw); d = rat - mw
            se = d.reshape(16, -1).mean(1).std(ddof=1) / 4
            out[f"{nm}_F{F}"] = (float(rat.mean()), float(mw.mean()), float(d.mean()), float(se))
            print(f"  F={F:2d} {nm:18s} E[ratio] {rat.mean():.4f}  E[m_w] {mw.mean():.4f}  diff {d.mean():+.4f} +/- {se:.4f}"
                  f"  {'OK' if d.mean() + 2*se < 0 else ('~0' if d.mean() - 2*se < 0 else 'VIOLATES')}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "t3_tradeoff_ratio.json"), "w"), indent=1)

if __name__ == "__main__":
    part_ab(); part_c()
