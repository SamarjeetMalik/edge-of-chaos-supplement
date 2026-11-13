#!/usr/bin/env python3
"""T2/E3 (2026-09-19): the O(1/F) coefficient of the exponent at sigma_b > 0 (simple root), from the exact chain.

Expansion (derived in the step function of theory/reduced_chain.py): 2 chi* = log G(g) + a(g)/F + o(1/F), where
G(g) = g S(q*) is the mean-field gain at the fixed point q* = g P(q*) + sigma_b^2, and a = a_samp + a_align + a_state:
  a_samp  = -(3 E[c^2]/S^2 - 1)/2                     c = phi'(sqrt(q*) x)^2, S = E c  (log of a weighted chi^2 mean)
  a_align = -(qK/S) * v / (1 - kappa)                 stationary rho^2 = v/(F(1-kappa)); the cost per unit rho^2 is qK/S;
            kappa = T^2 / (S (P + sb^2/g)),  v = E[phi^2 phi'^2] / (S (P + sb^2/g))   (the bias dilutes the state)
  a_state = (log S)'(q*) F E[dq] + 1/2 (log S)''(q*) F Var(q)    q-fluctuations: Var = V/(F(1-f'^2)),
            E[dq] = f'' Var / (2(1-f')), with f(q) = g P(q) + sb^2 and V = g^2 Var(phi(sqrt q xi)^2)
Here P = E phi^2, Q = E[phi'^2 x^2], T = E[phi phi' x] at q*, and qK = S - Q (Stein).
Mode --check: simulate the chain's 2 chi directly (long runs) and compare F(2 chi - log G) with a.
Mode --predict: the crossing shift -a / (F d log G/dg) as a sigma_s displacement, against the measured bias test."""
import sys, os, math, json, numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reduced_chain as RC
xs, ws = np.polynomial.hermite_e.hermegauss(301); ws = ws / ws.sum()
phi = np.tanh; dphi = lambda z: 1 / np.cosh(z) ** 2
E = lambda f: float((ws * f).sum())

def qstar(g, sb):
    return brentq(lambda q: g * E(phi(math.sqrt(q) * xs) ** 2) + sb * sb - q, 1e-12, 50)

def moments(q):
    z = math.sqrt(q) * xs; f, d = phi(z), dphi(z); c = d * d
    return dict(P=E(f * f), S=E(c), Ec2=E(c * c), Q=E(c * xs * xs), T=E(f * d * xs), f2d2=E(f * f * c),
                Vphi2=E(f ** 4) - E(f * f) ** 2)

def logG(g, sb):
    return math.log(g * moments(qstar(g, sb))["S"])

def coeff(g, sb):
    q = qstar(g, sb); m = moments(q); S = m["S"]
    a_samp = -(3 * m["Ec2"] / S ** 2 - 1) / 2
    Pb = m["P"] + sb * sb / g
    kappa = m["T"] ** 2 / (S * Pb); v = m["f2d2"] / (S * Pb)
    a_align = -((S - m["Q"]) / S) * v / (1 - kappa)
    h = 1e-4 * q
    fp = lambda qq: g * moments(qq)["P"] + sb * sb
    f1 = (fp(q + h) - fp(q - h)) / (2 * h); f2 = (fp(q + h) - 2 * fp(q) + fp(q - h)) / h ** 2
    lS = lambda qq: math.log(moments(qq)["S"])
    l1 = (lS(q + h) - lS(q - h)) / (2 * h); l2 = (lS(q + h) - 2 * lS(q) + lS(q - h)) / h ** 2
    V = g * g * m["Vphi2"]; varF = V / (1 - f1 * f1); edF = f2 * varF / (2 * (1 - f1))
    a_state = l1 * edF + 0.5 * l2 * varF
    return dict(q=q, a=a_samp + a_align + a_state, a_samp=a_samp, a_align=a_align, a_state=a_state)

def chain_2chi(g, sb, F, L=400000, burn=2000, seeds=(1, 2, 3, 4)):
    vals = []
    for sd in seeds:
        rng = np.random.default_rng(sd); q = np.array([qstar(g, sb)]); rho = np.array([0.0]); acc = 0.0
        for l in range(burn + L):
            r = RC.step(q, rho, np.array([g]), F, sb, rng, phi, dphi,
                        x=rng.standard_normal((1, F)), e=rng.standard_normal((1, F)))
            if l >= burn:
                acc += math.log(g * r["B"][0] / F)            # 2 chi by definition: E log ||w'||^2/||w||^2, NO control
                # (2026-09-19: an earlier version subtracted log(S_zeta/F) as a 'zero-mean control'. It is not zero-mean:
                #  its mean is 2 gamma_F ~ -1/F, which shifted F*2chi by ~ +1. Only log(S_zeta/S_x) is zero-mean.)
            q, rho = r["q"], r["rho"]
        vals.append(acc / L)
    v = np.array(vals); return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))

if __name__ == "__main__":
    sb = 0.3; g0 = brentq(lambda g: logG(g, sb), 1.0 + 1e-9, 30.0)
    c = coeff(g0, sb)
    print(f"sigma_b={sb}: g_mf={g0:.5f} q*={c['q']:.4f}  a = {c['a']:+.4f}  (samp {c['a_samp']:+.4f}, align {c['a_align']:+.4f}, state {c['a_state']:+.4f})")
    if "--check" in sys.argv:
        print("chain check at g = g_mf (log G = 0): F*(2 chi) should approach a")
        for F in (32, 64, 128, 256):
            m, se = chain_2chi(g0, sb, F)
            print(f"  F={F:4d}  F*2chi = {F*m:+.4f} +/- {F*se:.4f}   vs a = {c['a']:+.4f}", flush=True)
    if "--predict" in sys.argv:
        dlg = (logG(g0 * 1.0001, sb) - logG(g0 * 0.9999, sb)) / (0.0002 * g0)
        meas = {r["F"]: r for r in json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "iclr_out", "bias_scaling.json")))["rows"] if r["sigma_b"] == sb}
        s0 = math.sqrt(g0 - 0.25)
        print(" F     full prediction   linear-term only   measured [95% CI]")
        for F in (48, 128, 256, 512, 1024):
            gx = g0 - c["a"] / (F * dlg)
            print(f"{F:5d}   {100*(math.sqrt(gx-0.25)/s0-1):+7.3f}%          {meas[F]['pred_pct']:+7.3f}%        {meas[F]['disp_pct']:+7.3f}% [{meas[F]['lo']:+.2f}, {meas[F]['hi']:+.2f}]")
