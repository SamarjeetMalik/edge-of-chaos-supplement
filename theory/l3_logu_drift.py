#!/usr/bin/env python3
"""Exploratory (2026-09-18): numerical check of the inequality needed to repair the proof of Lemma L3.
D_F(q,rho) = F*E[log(1-rho'^2) - log(1-rho^2)] - F*q*rho^2 >= -C with C bounded in F. Observed minimum -1.0 (at rho = 0)
over F in 64..4096, q in [0.3,3]/sqrt(F), rho in [0, 0.9999]. Stationarity of log(1-rho^2) then gives
E_pi[q rho^2] <= C/F without the tail bound L3.
"""
import numpy as np
phi=np.tanh; dphi=lambda z: 1/np.cosh(z)**2
rng=np.random.default_rng(1)
RH=(0.0,0.5,0.9,0.99,0.999,0.9999)
print("D_F(q,rho) = F*E[log(1-rho'^2) - log(1-rho^2) | q,rho]  minus  F*q*rho^2   (route needs this >= -C, C bounded in F)")
for F in (64,256,1024,4096):
    for k in (0.3,1.0,3.0):
        q=k/np.sqrt(F); n={64:6000,256:3000,1024:1200,4096:300}[F]; row=[]
        for rh in RH:
            x=rng.standard_normal((n,F)); e=rng.standard_normal((n,F))
            zeta=rh*x+np.sqrt(1-rh*rh)*e; z=np.sqrt(q)*x
            X=phi(z); Y=dphi(z)*zeta
            lu=np.log1p(-(X*Y).sum(1)**2/((X*X).sum(1)*(Y*Y).sum(1)))
            D=F*(lu.mean()-np.log1p(-rh*rh)) - F*q*rh*rh
            row.append(f"{D:+7.1f}")
        print(f"F={F:5d} q={k:3.1f}/sqrtF  "+" ".join(row))
print("rho:                  "+" ".join(f"{r:7}" for r in RH))
