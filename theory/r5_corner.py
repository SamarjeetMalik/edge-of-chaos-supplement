#!/usr/bin/env python3
"""R5b (2026-09-25): the corner-uniform one-step drift of log(1 - rho^2), via Anderson's inequality.

Exact one-step geometry (sigma_b = 0): with x, e i.i.d. N(0, I_F), z = sqrt(q) x, s = phi(z), w = phi'(z), zeta = rho x + sqrt(u) e,
u = 1 - rho^2, write e = alpha xhat + e_perp. Then 1 - rho'^2 = |P_s^perp(w o zeta)|^2 / |w o zeta|^2 and
P_s^perp(w o zeta) = t b + sqrt(u) G, with t = rho|x| + sqrt(u) alpha, b = P_s^perp(w o xhat), G = P_s^perp(w o e_perp).
Given (x, alpha), G is a centred Gaussian, so by Anderson |t b + sqrt(u) G| stochastically dominates |sqrt(u) G|, whence
    E log(1 - rho'^2) - log u >= D(q, rho) := E log|G|^2 - E log|w o zeta|^2.
Claim to check: F D = F(psi((F-1)/2) - psi(F/2)) + K0 Q rho^2 + O((Q + Q^2)/F), uniformly in rho (K0 = 4 for tanh, Q = F q).
Reports, per (F, Q, rho): the chain's F E[log(1-rho'^2) - log u], F D, and the prediction; control variates log|e_perp|^2,
log|zeta|^2 (exact means) reduce noise.  Usage: python theory/r5_corner.py [--procs 24]
"""
import json, math, os, sys
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def cell(a):
    F, Q, rho, N, seed = a
    rng = np.random.default_rng(seed); q = Q / F; u = 1 - rho * rho; B = 4000
    acc = np.zeros(3); acc2 = np.zeros(3); n = 0
    Elog_perp = digamma((F - 1) / 2) + math.log(2); Elog_zeta = digamma(F / 2) + math.log(2)
    for _ in range(N // B):
        x = rng.standard_normal((B, F)); e = rng.standard_normal((B, F))
        xn = np.linalg.norm(x, axis=1, keepdims=True); xh = x / xn
        al = (e * xh).sum(1, keepdims=True); ep = e - al * xh
        z = math.sqrt(q) * x; s = np.tanh(z); w = 1 / np.cosh(z) ** 2
        sh = s / np.linalg.norm(s, axis=1, keepdims=True)
        zeta = rho * x + math.sqrt(u) * e; wz = w * zeta
        num = wz - (wz * sh).sum(1, keepdims=True) * sh
        G = w * ep; G = G - (G * sh).sum(1, keepdims=True) * sh
        lnum = np.log((num * num).sum(1)); lden = np.log((wz * wz).sum(1)); lG = np.log((G * G).sum(1))
        lperp = np.log((ep * ep).sum(1)); lzeta = np.log((zeta * zeta).sum(1))
        chain = lnum - math.log(u) - lden            # log(1 - rho'^2) - log u, computed stably
        # control variates with exact means: chain ~ (lperp - lzeta) + small; D ~ (lG - lden) with lG ~ lperp, lden ~ lzeta
        c1 = chain - (lperp - Elog_perp) + (lzeta - Elog_zeta)
        c2 = (lG - lperp) - (lden - lzeta)
        c3 = lnum - math.log(u) - lG                 # the Anderson gap, >= 0 in conditional mean
        v = np.stack([c1, c2, c3], 1); acc += v.sum(0); acc2 += (v * v).sum(0); n += B
    m = acc / n; se = np.sqrt(acc2 / n - m * m) / math.sqrt(n)
    base = F * (digamma((F - 1) / 2) - digamma(F / 2))
    return dict(F=F, Q=Q, rho=rho, chain=F * m[0], se_chain=F * se[0], D=base + F * m[1], se_D=F * se[1], gap=F * m[2], se_gap=F * se[2],
                pred=base + 4 * Q * rho * rho)


if __name__ == "__main__" and "--centred" not in sys.argv:
    from multiprocessing import Pool
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 24
    jobs = [(F, Q, rho, 200000 if F <= 256 else 80000, 7 + i) for i, (F, Q, rho) in enumerate(
        (F, Q, rho) for F in (64, 256, 1024) for Q in (0.25, 1.0, 4.0) for rho in (0.0, 0.5, 0.9, 0.999, 1 - 1e-8))]
    with Pool(procs) as P:
        out = P.map(cell, jobs)
    print("    F     Q   rho        | chain F E[dlog u] | F D (Anderson bound) | pred F(psi-psi)+4Q rho^2 | gap F E[chain - D] (>= 0)")
    for r in out:
        print(f" {r['F']:5d} {r['Q']:5.2f} {r['rho']:.8f} | {r['chain']:+8.4f} ±{r['se_chain']:.4f} | {r['D']:+8.4f} ±{r['se_D']:.4f}   | {r['pred']:+8.4f}"
              f"              | {r['gap']:+.4f} ±{r['se_gap']:.4f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r5_corner.json"), "w"), indent=1)


def centred(a):
    """The centred comparison step. Given x, y = w o zeta ~ N(rho w o x, u W^2). Split y = y_s shat + y_perp; given (x, y_s),
    y_perp ~ N(m(y_s), u Sigma0). Replace y_perp by Z = sqrt(u) Z0, Z0 ~ N(0, Sigma0) independent of y_s:
    u~' = u|Z0|^2 / (y_s^2 + u|Z0|^2) is stochastically below u' (Anderson, conditionally on (x, y_s)).
    Returns F E log(u~'/u), its prediction, F Var log(u~'/u), and F log E[(u/u~')^{theta/2}] at theta = 0.5 against
    (theta/2)(1 - 4 Q rho^2) (first order) -- the exponential-moment bound the Lyapunov argument needs."""
    F, Q, rho, N, seed = a
    rng = np.random.default_rng(seed); q = Q / F; u = 1 - rho * rho; B = 4000; th = 0.5
    L = []
    for _ in range(N // B):
        x = rng.standard_normal((B, F)); z = math.sqrt(q) * x; s = np.tanh(z); w = 1 / np.cosh(z) ** 2
        sh = s / np.linalg.norm(s, axis=1, keepdims=True)
        v1 = w * rng.standard_normal((B, F)); v2 = w * rng.standard_normal((B, F))
        ys = (sh * (rho * w * x)).sum(1) + math.sqrt(u) * (sh * v1).sum(1)
        w2s = w * w * sh; den = (sh * w2s).sum(1, keepdims=True)
        Pw2s = w2s - (w2s * sh).sum(1, keepdims=True) * sh
        Pv = v2 - (v2 * sh).sum(1, keepdims=True) * sh
        Z0 = Pv - Pw2s / den * (sh * v2).sum(1, keepdims=True)
        n2 = (Z0 * Z0).sum(1)
        L.append(np.log(n2) - np.log(ys * ys + u * n2))
    L = np.concatenate(L)
    base = F * (digamma((F - 1) / 2) - digamma(F / 2))
    return dict(F=F, Q=Q, rho=rho, drift=F * L.mean(), se=F * L.std() / math.sqrt(len(L)), pred=base + 4 * Q * rho * rho,
                FVar=F * L.var(), expmom=F * math.log(np.mean(np.exp(-th / 2 * L))), expmom_first=-th / 2 * (base + 4 * Q * rho * rho))


if __name__ == "__main__" and "--centred" in sys.argv:
    from multiprocessing import Pool
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 24
    jobs = [(F, Q, rho, 200000 if F <= 256 else 80000, 70 + i) for i, (F, Q, rho) in enumerate(
        (F, Q, rho) for F in (64, 256, 1024) for Q in (0.25, 1.0, 4.0) for rho in (0.0, 0.5, 0.9, 0.999, 1 - 1e-8))]
    with Pool(procs) as P:
        out = P.map(centred, jobs)
    print("    F     Q   rho        | F E log(u~'/u) (pred)         | F Var  | F log E(u/u~')^{1/4} (first order)")
    for r in out:
        print(f" {r['F']:5d} {r['Q']:5.2f} {r['rho']:.8f} | {r['drift']:+8.4f} ±{r['se']:.4f} ({r['pred']:+8.4f}) | {r['FVar']:6.3f} | {r['expmom']:+8.4f} ({r['expmom_first']:+8.4f})", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r5_corner_centred.json"), "w"), indent=1)
