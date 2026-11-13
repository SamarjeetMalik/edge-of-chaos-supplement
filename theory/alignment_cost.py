#!/usr/bin/env python3
"""Check of Proposition prop:cost (2026-09-18): F*E_pi[rho^2 q K(q)] -> 1 on the exact chain at the predicted crossing.
8 seeds, burn-in 60*sqrt(F). Observed 0.835/0.934/0.975 at F = 1024/4096/16384 (exact K(q)); 1.006/1.026/1.022 with
K frozen at K(0) = 12|a| (the leading-order 'alignment cost' the appendix reported before). An earlier run with a fixed
3000-step burn-in and 4 seeds gave 0.851 at F = 4096; that burn-in is too short at that width."""
import sys, os, time
import numpy as np
from scipy.special import digamma
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory"))
import reduced_chain as RC  # noqa: E402

def main():
    phi, dphi = RC.act_fns("tanh")
    xs, ws = np.polynomial.hermite_e.hermegauss(200); ws = ws / ws.sum()
    qg = np.linspace(1e-5, 1.0, 6000)
    Kg = np.array([((ws*dphi(np.sqrt(v)*xs)**2).sum() - (ws*dphi(np.sqrt(v)*xs)**2*xs*xs).sum())/v for v in qg])
    print("   F    F*E[qK(q)rho^2]      F*E[4q rho^2]     F*E[q^2 rho^2]")
    for F, L in ((1024, 40000), (4096, 40000), (16384, 24000)):
        g = np.exp(np.log(F/2) - digamma(F/2) + np.sqrt(3/F))
        S = 8; rng = np.random.default_rng(100 + F)
        q = np.full(S, 1/np.sqrt(F)); rho = np.zeros(S); a = np.zeros(S); b = np.zeros(S); c = np.zeros(S); n = 0
        burn = int(60*np.sqrt(F))
        for l in range(L + burn):
            r = RC.step(q, rho, np.full(S, g), F, 0.0, rng, phi, dphi,
                        x=rng.standard_normal((S, F)), e=rng.standard_normal((S, F)))
            q, rho = r["q"], r["rho"]
            if l >= burn:
                a += q*np.interp(q, qg, Kg)*rho**2; b += 4*q*rho**2; c += q*q*rho**2; n += 1
        a *= F/n; b *= F/n; c *= F/n
        se = lambda v: v.std(ddof=1)/np.sqrt(S)
        print(f"{F:6d}   {a.mean():.3f} ± {se(a):.3f}      {b.mean():.3f} ± {se(b):.3f}     {c.mean():.4f}", flush=True)

if __name__ == "__main__":
    main()
