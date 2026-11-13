#!/usr/bin/env python3
"""T-c diagnostic (2026-09-24): which term of the sigma_b > 0 expansion 2 chi* = log G + a/F carries the ~1% miss at sigma_b = 0.6?

Exact per-step decomposition on the chain (theory/reduced_chain.step). With m(q, rho) := E[B/F | q, rho] = S(q) - rho^2 q K(q)
(exact: zeta = rho x + sqrt(1 - rho^2) e), at g = g_mf where log(g S(q*)) = 0,
    F 2chi = F E[log S(q) - log S(q*)]            (state)
           + F E[log(1 - rho^2 qK(q)/S(q))]        (alignment)
           + F E[log(B/F) - log m(q, rho)]          (sampling),
and each part is compared with its formal coefficient a_state, a_align, a_samp (theory/t2_bias_expansion.coeff), together with
the ingredients: E q - q*, Var q, E rho^2 against f'' Var/(2(1-f')), V/(F(1-f'^2)), v/(F(1-kappa)).
Usage: python theory/tc_diagnose.py [--sb 0.6] [--Fs 64,128] [--chains 128] [--steps 150000]
"""
import argparse, math, os, sys, json
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import reduced_chain as RC                       # noqa: E402
import t2_bias_expansion as T2                   # noqa: E402

phi, dphi = RC.act_fns("tanh")


def run(sb, F, chains, steps, burn, seed):
    g = brentq(lambda g: T2.logG(g, sb), 1.0 + 1e-9, 30.0); c = T2.coeff(g, sb); qs = c["q"]
    qg = np.linspace(max(1e-6, 0.3 * qs), 2.5 * qs, 4000)
    Sg = np.array([T2.moments(v)["S"] for v in qg]); Qg = np.array([T2.moments(v)["Q"] for v in qg])
    S = lambda q: np.interp(q, qg, Sg); qK = lambda q: np.interp(q, qg, Sg - Qg)
    rng = np.random.default_rng(seed); q = np.full(chains, qs); rho = np.zeros(chains)
    acc = {k: np.zeros(chains) for k in ("state", "align", "samp", "total", "q", "q2", "rho2")}; n = 0
    lS0 = math.log(float(T2.moments(qs)["S"]))
    for l in range(burn + steps):
        r = RC.step(q, rho, np.full(chains, g), F, sb, rng, phi, dphi)
        if l >= burn:
            Sq = S(q); m = Sq - rho * rho * qK(q); lb = np.log(r["B"] / F)
            acc["state"] += np.log(Sq) - lS0; acc["align"] += np.log(m / Sq); acc["samp"] += lb - np.log(m)
            acc["total"] += math.log(g) + lb; acc["q"] += q; acc["q2"] += q * q; acc["rho2"] += rho * rho; n += 1
        q, rho = r["q"], r["rho"]
    mean = {k: v / n for k, v in acc.items()}
    se = lambda x: float(x.std(ddof=1) / math.sqrt(x.size))
    out = dict(sb=sb, F=F, g=g, q_star=qs, coeff=c)
    for k in ("state", "align", "samp", "total"):
        out[k] = (float(F * mean[k].mean()), F * se(mean[k]))
    Eq = mean["q"]; Vq = mean["q2"] - Eq ** 2
    out["F(Eq - q*)"] = (float(F * (Eq.mean() - qs)), F * se(Eq)); out["F Var q"] = (float(F * Vq.mean()), F * se(Vq))
    out["F E rho^2"] = (float(F * mean["rho2"].mean()), F * se(mean["rho2"]))
    # formal ingredients
    m0 = T2.moments(qs); h = 1e-4 * qs
    fp = lambda qq: g * T2.moments(qq)["P"] + sb * sb
    f1 = (fp(qs + h) - fp(qs - h)) / (2 * h); f2 = (fp(qs + h) - 2 * fp(qs) + fp(qs - h)) / h ** 2
    V = g * g * m0["Vphi2"]; varF = V / (1 - f1 * f1)
    Pb = m0["P"] + sb * sb / g; kappa = m0["T"] ** 2 / (m0["S"] * Pb); v = m0["f2d2"] / (m0["S"] * Pb)
    out["pred"] = {"F(Eq - q*)": f2 * varF / (2 * (1 - f1)), "F Var q": varF, "F E rho^2": v / (1 - kappa)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sb", type=float, default=0.6); ap.add_argument("--Fs", default="64,128")
    ap.add_argument("--chains", type=int, default=128); ap.add_argument("--steps", type=int, default=150000)
    a = ap.parse_args(); res = []
    for F in map(int, a.Fs.split(",")):
        r = run(a.sb, F, a.chains, a.steps, 3000, 100 + F); res.append(r); c = r["coeff"]
        print(f"sigma_b={a.sb} F={F}: g_mf={r['g']:.5f} q*={r['q_star']:.4f}")
        for k, ck in (("state", "a_state"), ("align", "a_align"), ("samp", "a_samp"), ("total", "a")):
            print(f"   {k:6s}: chain {r[k][0]:+.4f} +/- {r[k][1]:.4f}   formal {c[ck]:+.4f}   diff {r[k][0] - c[ck]:+.4f}")
        for k in ("F(Eq - q*)", "F Var q", "F E rho^2"):
            print(f"   {k:11s}: chain {r[k][0]:+.4f} +/- {r[k][1]:.4f}   formal {r['pred'][k]:+.4f}")
    json.dump(res, open(os.path.join(os.path.dirname(HERE), "theory_out", f"tc_diagnose_sb{a.sb}.json"), "w"), indent=1, default=float)
