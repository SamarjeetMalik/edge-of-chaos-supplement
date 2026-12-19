#!/usr/bin/env python3
"""Exploratory numerical checks for the log-u step of the proof (L3 in paper/PROOF_AUDIT.md), 2026-09-18.
(i) population contraction 1-r^2 >= (1-rho^2)(1 + c q rho^2), exact Gauss-Hermite; (ii) raw sampling log-loss
near the corner. The combined drift test is in theory/l3_logu_drift.py."""
import numpy as np
xs, ws = np.polynomial.hermite_e.hermegauss(200); ws = ws/ws.sum()
phi = np.tanh; dphi = lambda z: 1/np.cosh(z)**2
def r2(q, rho):
    z = np.sqrt(q)*xs; f, d = phi(z), dphi(z)
    Ef2 = (ws*f*f).sum(); Efdx = (ws*f*d*xs).sum()
    Ed2x2 = (ws*d*d*xs*xs).sum(); Ed2 = (ws*d*d).sum()
    return rho**2*Efdx**2/(Ef2*(rho**2*Ed2x2 + (1-rho**2)*Ed2))
print("(i) population contraction: c(q,rho) = [(1-r^2)/(1-rho^2) - 1]/(q rho^2); must stay >= c0 > 0")
for q in (0.01, 0.05, 0.1, 0.3, 0.6, 1.0):
    cs=[((1-r2(q,rh))/(1-rh**2)-1)/(q*rh**2) for rh in (0.1,0.5,0.9,0.99,0.999,0.99999)]
    print(f"  q={q:5.2f}  " + " ".join(f"{c:7.3f}" for c in cs) + f"   at rho=1: 1-r^2 = {1-r2(q,1.0):.2e}")
print("   (rho = 0.1 0.5 0.9 0.99 0.999 0.99999)")
print("\n(ii) F*(E log(1-rhohat^2) - log(1-r^2)), MC, q = 1/sqrt(F)")
rng=np.random.default_rng(0)
for F in (64, 256, 1024):
    q=1/np.sqrt(F); row=[]
    for rh in (0.0, 0.5, 0.9, 0.99, 0.999, 1.0):
        n=4000 if F<1024 else 1500
        x=rng.standard_normal((n,F)); e=rng.standard_normal((n,F))
        zeta=rh*x+np.sqrt(max(1-rh*rh,0))*e; z=np.sqrt(q)*x
        X=phi(z); Y=dphi(z)*zeta
        rhat2=(X*Y).sum(1)**2/((X*X).sum(1)*(Y*Y).sum(1))
        val=F*(np.mean(np.log1p(-rhat2)) - np.log1p(-r2(q,rh)))
        se=F*np.std(np.log1p(-rhat2))/np.sqrt(n)
        row.append(f"{val:+6.2f}±{se:.2f}")
    print(f"  F={F:5d}  " + "  ".join(row))
print("   (rho = 0 0.5 0.9 0.99 0.999 1.0)")
