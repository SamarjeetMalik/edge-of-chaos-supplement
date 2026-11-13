#!/usr/bin/env python3
"""Input L2 of Appendix A.6, made self-contained (2026-09-16, review round 6).

The chain's alignment update is the uncentered sample cosine of F i.i.d. pairs
    X_a = phi(sqrt(q) x_a)/sqrt(q) = x_a psi(sqrt(q) x_a),     Y_a = phi'(sqrt(q) x_a) zeta_a,
with (x_a, zeta_a) standard bivariate normal of correlation rho. Since
    rho-hat^2 = S3^2/(S1 S2),   S1 = mean X^2, S2 = mean Y^2, S3 = mean XY,
rho-hat^2 is a smooth function h2(u,v,w) = w^2/(uv) of three sample means, and its 1/F moment
expansion follows from the second-order delta method with the joint moments of (X, Y) -- no
appeal to the Gaussian sample-correlation literature, and no cumulant expansion:
    E[rho-hat^2] = r^2 + v2(q,rho)/F + O(F^-2),   r = E[XY]/sqrt(E[X^2] E[Y^2]),
    v2 = (1/2) sum_ij d^2 h2/dmu_i dmu_j * Cov(W_i, W_j),   W = (X^2, Y^2, XY),
and likewise for h4 = w^4/(u^2 v^2), giving E[rho-hat^4] = r^4 + v4/F + O(F^-2).

This script (i) prints v2, v4 for the Gaussian limit and checks them against Monte Carlo,
(ii) does the same for the actual pairs at several (q, rho), (iii) checks v2 -> (1-r^2)(1-2r^2)
as q -> 0, i.e. the O(q) claim used in the proof.

NOTE the Gaussian fourth-moment coefficient is v4 = 6r^2 - 14r^4 + 8r^6, NOT 6r^2(1-r^2)^2:
the latter was cited in an earlier draft of the appendix and is wrong (Monte Carlo rejects it at
15 standard errors at r^2 = 1/2, F = 256). The proof only uses v4 = O(r^2), which both satisfy.

Usage: python theory/sample_cosine.py -> theory_out/sample_cosine.json
"""
import json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, HW = np.polynomial.hermite_e.hermegauss(120); HW = HW / HW.sum()

def delta_coeffs(m, C):
    u, v, w = m
    H2 = dict(uu=2*w**2/(u**3*v), vv=2*w**2/(u*v**3), ww=2/(u*v),
              uv=w**2/(u**2*v**2), uw=-2*w/(u**2*v), vw=-2*w/(u*v**2))
    H4 = dict(uu=6*w**4/(u**4*v**2), vv=6*w**4/(u**2*v**4), ww=12*w**2/(u**2*v**2),
              uv=4*w**4/(u**3*v**3), uw=-8*w**3/(u**3*v**2), vw=-8*w**3/(u**2*v**3))
    out = []
    for D in (H2, H4):
        out.append(0.5*(D['uu']*C[0, 0] + D['vv']*C[1, 1] + D['ww']*C[2, 2]
                        + 2*D['uv']*C[0, 1] + 2*D['uw']*C[0, 2] + 2*D['vw']*C[1, 2]))
    return out

def pair_moments(q, rho, act="tanh"):
    """Joint moments of (X, Y) by 2-D Gauss-Hermite quadrature."""
    x = H[:, None]; z = H[None, :]; wq = np.outer(HW, HW)
    zeta = rho*x + math.sqrt(max(1-rho*rho, 0.0))*z
    s = math.sqrt(q)
    if act == "tanh":
        phi = np.tanh(s*x); dphi = 1.0 - np.tanh(s*x)**2
    elif act == "softsign":
        phi = (s*x)/(1+np.abs(s*x)); dphi = 1.0/(1+np.abs(s*x))**2
    else:
        raise ValueError(act)
    X = phi/s if q > 0 else x*np.ones_like(zeta)
    X = np.broadcast_to(X, zeta.shape); Y = np.broadcast_to(dphi, zeta.shape)*zeta
    E = lambda A: float((wq*A).sum())
    m = np.array([E(X**2), E(Y**2), E(X*Y)])
    W = [X**2, Y**2, X*Y]
    C = np.array([[E(W[i]*W[j]) - m[i]*m[j] for j in range(3)] for i in range(3)])
    r = m[2]/math.sqrt(m[0]*m[1])
    return m, C, r

def mc_pairs(q, rho, F, reps, act="tanh", seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((reps, F)); e = rng.standard_normal((reps, F))
    zeta = rho*x + math.sqrt(max(1-rho*rho, 0.0))*e
    s = math.sqrt(q)
    if act == "tanh":
        phi = np.tanh(s*x); dphi = 1.0 - np.tanh(s*x)**2
    else:
        phi = (s*x)/(1+np.abs(s*x)); dphi = 1.0/(1+np.abs(s*x))**2
    X = phi/s if q > 0 else x
    Y = dphi*zeta
    rh = (X*Y).sum(1)/np.sqrt((X*X).sum(1)*(Y*Y).sum(1))
    return (rh**2).mean(), (rh**2).std(ddof=1)/math.sqrt(reps), (rh**4).mean(), (rh**4).std(ddof=1)/math.sqrt(reps)

def main():
    out = {"gaussian": [], "pairs": [], "q_limit": []}
    print("(i) Gaussian limit: v2 = (1-r^2)(1-2r^2)? v4 = 6r^2-14r^4+8r^6?")
    for r in (0.3, 0.5, 0.707, 0.9):
        m = np.array([1.0, 1.0, r])
        C = np.array([[2.0, 2*r*r, 2*r], [2*r*r, 2.0, 2*r], [2*r, 2*r, 1+r*r]])
        v2, v4 = delta_coeffs(m, C)
        cl2 = (1-r*r)*(1-2*r*r); cl4 = 6*r*r - 14*r**4 + 8*r**6
        print(f"  r={r:5.3f}  v2={v2:9.6f} (closed form {cl2:9.6f})  v4={v4:9.6f} (closed form {cl4:9.6f})")
        out["gaussian"].append(dict(r=r, v2=v2, v2_closed=cl2, v4=v4, v4_closed=cl4))
    print("(ii) actual pairs, delta vs Monte Carlo (tanh)")
    print(f"  {'q':>7} {'rho':>5} {'r':>8} {'v2':>9} {'F':>6} {'MC E[rh^2]':>12} {'pred':>10} {'z':>6}")
    for q in (0.01, 0.1, 0.5):
        for rho in (0.2, 0.6):
            m, C, r = pair_moments(q, rho); v2, v4 = delta_coeffs(m, C)
            for F in (256, 1024):
                m2, s2, m4, s4 = mc_pairs(q, rho, F, 200000)
                pred = r*r + v2/F; z = (m2 - pred)/s2
                print(f"  {q:7.3f} {rho:5.2f} {r:8.5f} {v2:9.5f} {F:6d} {m2:12.6f} {pred:10.6f} {z:6.2f}")
                out["pairs"].append(dict(q=q, rho=rho, r=r, v2=v2, v4=v4, F=F, mc=m2, mc_se=s2, pred=pred, z=z))
    print("(iii) v2(q,rho) - (1-r^2)(1-2r^2) should be O(q)")
    for rho in (0.2, 0.6):
        for q in (0.2, 0.05, 0.0125, 0.003125):
            m, C, r = pair_moments(q, rho); v2, _ = delta_coeffs(m, C)
            d = v2 - (1-r*r)*(1-2*r*r)
            print(f"  rho={rho:4.2f} q={q:8.6f}  v2={v2:9.6f}  gap={d:+9.6f}  gap/q={d/q:+8.4f}")
            out["q_limit"].append(dict(rho=rho, q=q, v2=v2, gap=d, gap_over_q=d/q))
    p = os.path.join(ROOT, "theory_out", "sample_cosine.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
