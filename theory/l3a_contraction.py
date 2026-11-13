#!/usr/bin/env python3
"""Check of Lemma L3a (population contraction), 2026-09-18.
1 - r^2 >= (1-rho^2)(1 + (K/S) q rho^2) with K = (S-Q)/q = -E[(phi'^2)''(sqrt q xi)], S = E phi'^2,
Q = E[phi'^2 x^2], P = E phi^2, T = E[phi phi' x]. Proof: Cauchy-Schwarz (PQ >= T^2) plus S >= Q.
The minimum over rho is 0 (equality at rho = 0) for tanh, erf and softsign at every q tested."""
import numpy as np
xs, ws = np.polynomial.hermite_e.hermegauss(240); ws = ws/ws.sum()
acts = {"tanh": (np.tanh, lambda z: 1/np.cosh(z)**2),
        "erf": (lambda z: np.sqrt(np.pi)/2*np.vectorize(__import__('math').erf)(z)*2/np.sqrt(np.pi), lambda z: np.exp(-z*z)*2/np.sqrt(np.pi)),
        "softsign": (lambda z: z/(1+abs(z)), lambda z: 1/(1+abs(z))**2)}
for name,(phi,dphi) in acts.items():
    print(f"--- {name} ---")
    print("   q      K/S      min_rho[(1-r^2)-u(1+ (K/S) q rho^2)]   PQ-T^2    S-Q-qK")
    for q in (0.01,0.05,0.2,0.5,1.0,2.0):
        z=np.sqrt(q)*xs; f,d=phi(z),dphi(z)
        P=(ws*f*f).sum(); Q=(ws*d*d*xs*xs).sum(); S=(ws*d*d).sum(); T=(ws*f*d*xs).sum()
        K=(S-Q)/q; c=K/S
        worst=1e9
        for rho in np.concatenate([np.linspace(0,0.999,80),[0.9999,1.0]]):
            u=1-rho*rho
            r2=rho*rho*T*T/(P*(rho*rho*Q+u*S))
            worst=min(worst,(1-r2)-u*(1+c*q*rho*rho))
        print(f" {q:5.2f}  {c:7.4f}   {worst:+.3e}                     {P*Q-T*T:.3e}  {S-Q-q*K:+.0e}")
