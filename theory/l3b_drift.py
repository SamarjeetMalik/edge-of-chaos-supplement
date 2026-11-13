#!/usr/bin/env python3
"""Check of Lemma L3b (2026-09-18): F*(E log(1-rhohat^2) - log u - (K/S) q rho^2) >= -C.
Observed worst value about -1 over F = 32..4096, q in [0.3,3]/sqrt(F), rho up to 0.9999. The single
outlier (-5.06 at F=4096, rho=0.5, n=500) is Monte Carlo noise: -0.44 +/- 0.50 with 18000 samples."""
import numpy as np
phi=np.tanh; dphi=lambda z: 1/np.cosh(z)**2
xs,ws=np.polynomial.hermite_e.hermegauss(240); ws=ws/ws.sum()
def KS(q):
    z=np.sqrt(q)*xs; d=dphi(z)
    S=(ws*d*d).sum(); Q=(ws*d*d*xs*xs).sum()
    return (S-Q)/q, S
rng=np.random.default_rng(7)
print("L3b claim: F*(E log(1-rhohat^2) - log u - (K/S) q rho^2) >= -C, C bounded in F")
print("  F    q         rho:   0.0     0.5     0.9    0.99   0.999  0.9999   | worst")
for F in (32,64,256,1024,4096):
    for k in (0.3,1.0,3.0):
        q=k/np.sqrt(F); K,S=KS(q); c=K/S; out=[]
        n={32:20000,64:12000,256:6000,1024:2000,4096:500}[F]
        for rho in (0.0,0.5,0.9,0.99,0.999,0.9999):
            u=1-rho*rho
            x=rng.standard_normal((n,F)); e=rng.standard_normal((n,F))
            zeta=rho*x+np.sqrt(u)*e; z=np.sqrt(q)*x
            X=phi(z); Y=dphi(z)*zeta
            l=np.log1p(-(X*Y).sum(1)**2/((X*X).sum(1)*(Y*Y).sum(1)))
            out.append(F*(l.mean()-np.log(u)-c*q*rho*rho))
        print(f"{F:5d} {k:3.1f}/sqrtF     "+" ".join(f"{v:+7.2f}" for v in out)+f"   | {min(out):+7.2f}")
