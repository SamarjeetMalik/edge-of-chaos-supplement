#!/usr/bin/env python3
"""T1 exploration (2026-09-19): what happens to the alignment cost in the boundary layer near C_lin(F)?
For tanh on the exact chain, at s = nu*sqrt(F) from 0.02 to sqrt(3): F*E_pi[4 q rho^2] (the alignment cost, K(0)=4),
2F*chi (the true exponent), F*E_pi[q] against the Step-4 prediction nu/(6|a|) = nu/2, and P_pi(rho^2 > 1/2)."""
import sys, os, math, numpy as np
from scipy.special import digamma
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reduced_chain as RC
S = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, math.sqrt(3)])
for F in (256, 1024):
    lgl = math.log(F / 2) - digamma(F / 2); mus = lgl + S / math.sqrt(F)
    L = 60000 if F == 256 else 30000
    tots, als, eps, tails = [], [], [], []
    for sd in RC.SEEDS[:4]:
        t, a, e = RC.true_exponent(F, "tanh", mus, L, sd, burn=6000)
        tots.append(F * t); als.append(F * a); eps.append(e); tails.append(RC.true_exponent.tail)
    t, a, e = np.mean(tots, 0), np.mean(als, 0), np.mean(eps, 0)
    print(f"F={F}")
    print("   s        2F*chi   cost F*E[4q rho^2]   F*E[q]   F*nu/2 (Step 4)   cost / (2F nu)")
    for i, s in enumerate(S):
        nu = s / math.sqrt(F)
        print(f"  {s:5.2f}   {t[i]:+7.3f}    {a[i]:7.3f}          {F*e[i]:7.3f}    {F*nu/2:7.3f}        {a[i]/(2*F*nu):6.3f}")
