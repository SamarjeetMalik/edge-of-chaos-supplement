#!/usr/bin/env python3
"""Check of Lemma L3c (2026-09-18): away from the corner one sampling step costs log(1-rho^2) exactly 1/F + O(q/F).
Gaussian pairs on the same draws are a control variate with a known mean (Bartlett: psi((F-1)/2) - psi(F/2)).
Observed: -0.750/-0.832/-0.898/-0.949 at rho = 0, F = 64..4096 (gap to -1 is O(q))."""
import numpy as np
from scipy.special import digamma
phi=np.tanh; dphi=lambda z: 1/np.cosh(z)**2
xs,ws=np.polynomial.hermite_e.hermegauss(240); ws=ws/ws.sum()
def r2pop(q,rho):
    z=np.sqrt(q)*xs; f,d=phi(z),dphi(z)
    P=(ws*f*f).sum(); Q=(ws*d*d*xs*xs).sum(); S=(ws*d*d).sum(); T=(ws*f*d*xs).sum()
    return rho*rho*T*T/(P*(rho*rho*Q+(1-rho*rho)*S))
rng=np.random.default_rng(5)
def lg(a,b): return np.log1p(-(a*b).sum(1)**2/((a*a).sum(1)*(b*b).sum(1)))
print("sampling constant s = F*(E log(1-rhohat^2) - log(1-r^2)); Gaussian pairs give exactly F*(psi((F-1)/2)-psi(F/2)) -> -1")
print("control variate: same draws with Gaussian pairs (X=x, Y=zeta), whose mean is known exactly\n")
print("    F    s   exact-Gauss   rho=0.0        0.5           0.7           0.9      (q = 1/sqrt F)")
for F in (64,256,1024,4096):
    q=1/np.sqrt(F); gexact=F*(digamma((F-1)/2)-digamma(F/2)); row=[]
    for rho in (0.0,0.5,0.7,0.9):
        u=1-rho*rho; vals=[]
        tot=0; n_done=0; acc=[]
        for chunk in range({64:40,256:20,1024:8,4096:3}[F]):
            n=4000 if F<=256 else (2000 if F==1024 else 800)
            x=rng.standard_normal((n,F)); e=rng.standard_normal((n,F)); zeta=rho*x+np.sqrt(u)*e
            z=np.sqrt(q)*x
            a=lg(phi(z),dphi(z)*zeta); b=lg(x,zeta)
            acc.append(F*(a-b))
        d=np.concatenate(acc)
        s=d.mean()+gexact + F*(np.log1p(-rho*rho)-np.log1p(-r2pop(q,rho)))
        row.append(f"{s:+6.3f}±{d.std()/np.sqrt(d.size):.3f}")
    print(f" {F:5d}   {gexact:+.4f}    "+"  ".join(row))
