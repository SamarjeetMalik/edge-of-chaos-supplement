#!/usr/bin/env python3
"""Why the split form of L3b fails (2026-09-18). Splitting the drift into a population term log((1-r^2)/u) and a
sampling term E log(1-rhohat^2) - log(1-r^2) needs the sampling term >= -C/F. That does not hold: at rho = 1 the
e-randomness vanishes (Y = D x), N = ||P_Xperp Y||^2 stops concentrating, and F*(log E N - E log N) grows
(8.8, 15.2, 23.6 at F = 64, 256, 1024). The denominator step is bounded (0.4-1.1). L3b must therefore be proved in
combined form; see paper/PROOF_AUDIT.md.
"""
import numpy as np
phi=np.tanh; dphi=lambda z: 1/np.cosh(z)**2
rng=np.random.default_rng(3)
print("Route for L3b: 1-rhohat^2 = ||P_Xperp Y||^2 / ||Y||^2.")
print("Need both F*(log E N - E log N) and F*(log E||Y||^2 - E log||Y||^2) bounded (the C/F losses).")
print("   F   rho      F*(logEN - ElogN)   F*(logE|Y|2 - Elog|Y|2)   F*(Elog(1-rhohat^2) - log(1-r^2))")
for F in (64,256,1024):
    q=1/np.sqrt(F)
    for rho in (0.0,0.9,0.99,0.999,1.0):
        n=20000 if F<=256 else 6000
        x=rng.standard_normal((n,F)); e=rng.standard_normal((n,F))
        z=np.sqrt(q)*x; X=phi(z); d=dphi(z)
        zeta=rho*x+np.sqrt(max(1-rho*rho,0.0))*e
        Y=d*zeta
        XY=(X*Y).sum(1); X2=(X*X).sum(1); Y2=(Y*Y).sum(1)
        N=Y2-XY*XY/X2
        t1=F*(np.log(N.mean())-np.mean(np.log(N)))
        t2=F*(np.log(Y2.mean())-np.mean(np.log(Y2)))
        # population r^2 at this (q,rho)
        xs,ws=np.polynomial.hermite_e.hermegauss(240); ws=ws/ws.sum()
        zz=np.sqrt(q)*xs; f2=(ws*phi(zz)**2).sum(); Q=(ws*dphi(zz)**2*xs*xs).sum()
        S=(ws*dphi(zz)**2).sum(); T=(ws*phi(zz)*dphi(zz)*xs).sum()
        r2=rho*rho*T*T/(f2*(rho*rho*Q+(1-rho*rho)*S))
        tot=F*(np.mean(np.log1p(-(XY*XY)/(X2*Y2)))-np.log1p(-r2))
        print(f" {F:5d}  {rho:6.3f}   {t1:+8.2f}            {t2:+8.2f}              {tot:+8.2f}")
