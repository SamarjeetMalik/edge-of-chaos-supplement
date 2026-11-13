#!/usr/bin/env python3
"""T-g check (2026-09-24): the Lambda term of the window law's next order, analytically.
For tanh, Lambda(q) = (4/3) q^2 - 8 q^3 + O(q^4) and ell(q) = -log(Phi(q)/q) = 2q - (11/3) q^2 + 12 q^3 + O(q^4) (checked below
against quadrature). Stationarity of log q and of q gives E_pi q = nu/2 + 11 nu^2/24 + O(F^-3/2), Var_pi q = nu/(4F) (1 + o(1)),
hence F E_pi Lambda = s^2 - [(7 sqrt3/6) s^3 - s/sqrt3] F^-1/2 + O(F^-1), s = nu sqrt(F/3). This measures E_pi q and Var_pi q on the
exact chain at the stored crossings and compares T1 = F E_pi Lambda (theory_out/tg_next_order.json) with (a) the exact Lambda at
the measured moments and (b) the two-term series. Usage (from the repo root): python theory/tg_lambda_check.py
"""
import sys, math, numpy as np
import os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import reduced_chain as RC, tg_next_order as T
from multiprocessing import Pool
X, W = T.X, T.W
def ser(q):
    z = math.sqrt(q) * X; sh2 = 1 / np.cosh(z) ** 2; th = np.tanh(z)
    m, Phi = float((W * sh2 ** 2).sum()), float((W * th ** 2).sum())
    return math.log(m) - math.log(Phi / q), -math.log(Phi / q)
for q in (1e-3, 1e-2, 3e-2):
    L, l = ser(q); print(f"q={q}: Lambda={L:.6e} series {(4/3)*q*q-8*q**3:.6e}   ell={l:.6e} series {2*q-(11/3)*q*q+12*q**3:.6e}")
def run(a):
    F, mu, seed = a; phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(seed); g = np.array([math.exp(mu)])
    L = int(min(4e5, 200 * F)); q = np.array([mu]); rho = np.zeros(1); s1 = s2 = 0.0
    for l in range(3000 + L):
        r = RC.step(q, rho, g, F, 0.0, rng, phi, dphi)
        if l >= 3000: s1 += q[0]; s2 += q[0] ** 2
        q, rho = r["q"], r["rho"]
    return s1 / L, s2 / L
if __name__ == "__main__":
    R = T.roots()
    with Pool(64) as P:
        for F in (256, 1024, 2048):
            nu = R[F] - T.logglin(F); res = np.array(P.map(run, [(F, R[F], 40 + k) for k in range(16)]))
            m1, m2 = res[:, 0].mean(), res[:, 1].mean(); V = m2 - m1 ** 2
            print(f"F={F}: nu={nu:.5f}  E q = {m1:.6f} (pred nu/2+11nu^2/24 = {nu/2+11*nu*nu/24:.6f})  Var q*F/nu = {V*F/nu:.4f} (pred 0.25)"
                  f"  SE(E q)={res[:,0].std()/4:.2e}", flush=True)
            s = nu * math.sqrt(F / 3); h = 1e-4; T1 = json.load(open(os.path.join(T.ROOT, "theory_out", "tg_next_order.json")))[str(F)]["T1"][0]
            d2 = (ser(m1 + h)[0] - 2 * ser(m1)[0] + ser(m1 - h)[0]) / h ** 2
            two = s * s + (-(7 * math.sqrt(3) / 6) * s ** 3 + s / math.sqrt(3)) / math.sqrt(F)
            print(f"   T1 measured {T1:.4f} | exact Lambda at measured moments {F * (ser(m1)[0] + 0.5 * d2 * V):.4f} | two-term series {two:.4f}", flush=True)
