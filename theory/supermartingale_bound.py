#!/usr/bin/env python3
"""Proposition 5: a rigorous finite-depth bound on the expected tangent growth (2026-09-13).

Statement (odd phi, |phi'| <= phi'(0) = 1, phi'^2 non-increasing in |x|, symmetric A,
any sigma_b >= 0, any depth L, any start layer):

    E[ log(||v^L|| / ||v^0||) ]  <=  (L/2) log g  +  (1/2) sum_{l<L} E[ log M_l ],
    g = sigma_s^2 + mu_max^2 sigma_n^2,   M_l = max_{i,a} m(q_ia^l) = m(min_{i,a} q_ia^l),
    m(q) = E[phi'(sqrt(q) xi)^2],  q_ia^l = Var(Z_ia^l | F_l)  >=  sigma_b^2.

Proof: E[||v^{l+1}||^2 | F_l] <= g M_l ||v^l||^2 (Lemma 1 per coordinate, then ||A||_2 = mu_max),
so Y_l = ||v^l||^2 / prod_{k<l} (g M_k) is a supermartingale; Jensen on log Y_L.

This script checks the statement numerically three ways, none of which is the proof:
  --onestep     Monte Carlo of E[||v'||^2 | state] against g M ||v||^2 at fixed states,
                including v aligned with H (the case the Lemma 1 correction exists for).
  --sigmab      the deterministic corollary M_l <= m(sigma_b^2): on the graph-active ray the
                expected exponent is negative for sigma_s < sqrt(1/m(sigma_b^2) - 1/4). Compared
                against all 32 measured sigma_b > 0 crossings (must lie at or above it).
  --trajectory  the bound evaluated along simulated trajectories (min_ia q_ia per layer) against
                the measured finite-L exponent of the same trajectories (must lie above it).

Usage:  python theory/supermartingale_bound.py --all   -> theory_out/supermartingale_bound.json
"""
import argparse, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "sweeps"), os.path.join(ROOT, "log_paper")):
    sys.path.insert(0, _p)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(201)
GH_W = GH_W / GH_W.sum()


def dphi(name, x):
    if name == "tanh":
        return 1.0 / np.cosh(np.clip(x, -350, 350)) ** 2
    if name == "sublinear":
        u = 1.0 + x ** 2
        return u ** -1.25 * (1.0 + 0.5 * x ** 2)
    raise ValueError(name)


def phi(name, x):
    return np.tanh(x) if name == "tanh" else x * (1.0 + x ** 2) ** -0.25


def m_of_q(name, q):
    q = np.asarray(q, float)
    return (GH_W * dphi(name, np.sqrt(q)[..., None] * GH_X) ** 2).sum(-1)


def onestep(rng, n_states=6, n_mc=40000):
    """Fixed state (H, v); Monte Carlo over one layer of weights."""
    from sweep import graph_zoo
    A = dict(graph_zoo())["BA-n16"]
    mu = float(np.max(np.abs(np.linalg.eigvalsh(A))))
    n, F = A.shape[0], 6
    rows = []
    for k in range(n_states):
        act = "tanh" if k % 2 == 0 else "sublinear"
        ss, sn, sb = [(1.5, 0.5 / mu, 0.0), (2.2, 1.0 / mu, 0.3), (0.9, 0.8 / mu, 0.6)][k % 3]
        H = rng.standard_normal((n, F)) * (0.3 + k)
        v = H.copy() if k in (0, 3) else rng.standard_normal((n, F))   # aligned cases
        AH, Av = A @ H, A @ v
        g = ss ** 2 + mu ** 2 * sn ** 2
        q = (ss ** 2 * (H ** 2).sum(1) + sn ** 2 * (AH ** 2).sum(1)) / F + sb ** 2   # per node
        M = float(m_of_q(act, q.min()))
        acc = 0.0
        for chunk in range(n_mc // 2000):
            Ws = rng.standard_normal((2000, F, F)) / math.sqrt(F)
            Wn = rng.standard_normal((2000, F, F)) / math.sqrt(F)
            b = rng.standard_normal((2000, 1, F))
            Z = ss * H @ Ws + sn * AH @ Wn + sb * b
            u = ss * v @ Ws + sn * Av @ Wn
            acc += (dphi(act, Z) ** 2 * u ** 2).sum((1, 2)).sum()
        lhs = acc / n_mc
        rhs = g * M * (v ** 2).sum()
        rows.append(dict(act=act, aligned=k in (0, 3), lhs=lhs, rhs=rhs, ratio=lhs / rhs))
        print(f"  onestep {act:9s} aligned={k in (0, 3)!s:5s} E||v'||^2={lhs:10.4f}  "
              f"g M ||v||^2={rhs:10.4f}  ratio={lhs / rhs:.4f}")
    return rows


def sigmab():
    d = json.load(open(os.path.join(ROOT, "e2_out", "e2_sigma_b.json")))
    rows = []
    for sb in sorted({r["sigma_b"] for r in d["rows"]}):
        m = float(m_of_q("tanh", sb ** 2))
        g_thm = 1.0 / m
        s_thm = math.sqrt(max(g_thm - 0.25, 0.0))
        cr = [r["crossing"] for r in d["rows"] if r["sigma_b"] == sb and r["crossing"] == r["crossing"]]
        rows.append(dict(sigma_b=sb, m=m, g_thm=g_thm, sigma_s_thm=s_thm,
                         measured_min=min(cr), measured_max=max(cr), n=len(cr),
                         violations=sum(c < s_thm for c in cr)))
        print(f"  sigma_b={sb:4.2f}  m(sb^2)={m:.4f}  proven ordered below sigma_s={s_thm:.4f}  "
              f"measured {min(cr):.3f}-{max(cr):.3f} ({len(cr)} graphs)  violations={rows[-1]['violations']}")
    return rows


def trajectory(seeds=16, L=160, F=6):
    """Instrumented copy of sweeps/verify.growth_field (tanh, init ones); asserts it
    reproduces growth_field bit-for-bit before using the recorded state variances."""
    from sweep import graph_zoo
    from verify import growth_field
    A = dict(graph_zoo())["repo-close"]
    mu = float(np.max(np.abs(np.linalg.eigvalsh(A))))
    n = A.shape[0]
    out = []
    for sb in (0.0, 0.3):
        ss = np.linspace(0.5, 2.5, 21)
        sn = np.array([0.5 / mu])
        meas, bound = np.zeros((seeds, ss.size)), np.zeros((seeds, ss.size))
        for sd in range(seeds):
            ref = growth_field(A, ss, sn, L, F, sd, sb=sb)[:, 0]
            nc = ss.size
            ss_ = (ss / np.sqrt(F)).reshape(nc, 1, 1); sn_ = (sn[0] / np.sqrt(F))
            rng = np.random.default_rng(sd)
            H = np.ones((nc, n, F))
            v = rng.standard_normal((nc, n, F)); v /= np.linalg.norm(v, axis=(1, 2), keepdims=True)
            logs, logM = np.zeros((L, nc)), np.zeros((L, nc))
            for l in range(L):
                Ws = rng.standard_normal((F, F)); Wn = rng.standard_normal((F, F)); bs = rng.standard_normal((1, F))
                AH = np.einsum("mn,bnf->bmf", A, H, optimize=True)
                q = ((ss[:, None] ** 2) * (H ** 2).sum(2) + (sn[0] ** 2) * (AH ** 2).sum(2)) / F + sb ** 2
                logM[l] = np.log(m_of_q("tanh", q.min(axis=1)))
                HW = np.einsum("bnf,fg->bng", H, Ws, optimize=True)
                AHW = np.einsum("bnf,fg->bng", AH, Wn, optimize=True)
                Z = ss_ * HW + sn_ * AHW + sb * bs
                H = np.tanh(Z); Tp = 1.0 - H ** 2
                Av = np.einsum("mn,bnf->bmf", A, v, optimize=True)
                v = Tp * (ss_ * np.einsum("bnf,fg->bng", v, Ws, optimize=True)
                          + sn_ * np.einsum("bnf,fg->bng", Av, Wn, optimize=True))
                nrm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
                logs[l] = np.log(nrm[:, 0, 0] + 1e-300); v /= (nrm + 1e-300)
            mine = logs[L // 2:].mean(0)
            assert np.array_equal(mine, ref), "instrumented copy diverged from growth_field"
            g = ss ** 2 + 0.25
            meas[sd] = mine
            bound[sd] = 0.5 * np.log(g) + 0.5 * logM[L // 2:].mean(0)
        mm, bb = meas.mean(0), bound.mean(0)
        se = meas.std(0, ddof=1) / math.sqrt(seeds)
        viol = int(np.sum(mm - bb > 2 * se))
        def zero(x, y):
            s = np.sign(y); i = np.where(np.diff(s) != 0)[0]
            return float(x[i[0]] - y[i[0]] * (x[i[0] + 1] - x[i[0]]) / (y[i[0] + 1] - y[i[0]])) if i.size else None
        rec = dict(sigma_b=sb, sigma_s=ss.tolist(), measured=mm.tolist(), bound=bb.tolist(), se=se.tolist(),
                   violations_2se=viol, measured_cross=zero(ss, mm), bound_cross=zero(ss, bb))
        out.append(rec)
        print(f"  trajectory sigma_b={sb}: measured crossing {rec['measured_cross']}, bound crossing "
              f"{rec['bound_cross']}, points with measured > bound + 2SE: {viol}/{ss.size}")
        for i in range(0, ss.size, 4):
            print(f"      sigma_s={ss[i]:.2f}  measured {mm[i]:+.4f} +- {se[i]:.4f}   bound {bb[i]:+.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onestep", action="store_true"); ap.add_argument("--sigmab", action="store_true")
    ap.add_argument("--trajectory", action="store_true"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = {}
    if a.onestep or a.all:
        print("== one-step check"); res["onestep"] = onestep(np.random.default_rng(0))
    if a.sigmab or a.all:
        print("== sigma_b corollary vs measured crossings"); res["sigmab"] = sigmab()
    if a.trajectory or a.all:
        print("== trajectory bound vs measured exponent"); res["trajectory"] = trajectory()
    os.makedirs(os.path.join(ROOT, "theory_out"), exist_ok=True)
    p = os.path.join(ROOT, "theory_out", "supermartingale_bound.json")
    json.dump(res, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
