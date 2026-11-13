#!/usr/bin/env python3
"""Figure data (not a test): stationary samples of (Q, rho) = (Fq, rho) from the exact chain (tanh, sigma_b = 0) in the boundary layer,
nu = x/F, for comparison with the invariant law of Proposition 7(b): Q ~ Gamma(shape x, rate c = 6|a| = 2), (1 + rho)/2 ~ Beta(x - 1/2, x - 1/2).
F = 1024, x in {1, 2}; 16 seeds; burn-in 60F, then 400F layers, thinned every 8 layers. Output theory_out/chain_vs_diffusion.npz.
Usage: python theory/fig_chain_vs_diffusion.py [--procs 32]"""
import math, os, sys
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
F, XS, SEEDS, SEED0 = 1024, (1.0, 2.0), 16, 880000


def one(a):
    import reduced_chain as RC
    x, seed = a
    phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(seed)
    g = np.array([math.exp(x / F - (digamma(F / 2) - math.log(F / 2)))]); q = np.array([x / (2 * F)]); rho = np.array([0.5])
    Qs, Rs = [], []
    for l in range(460 * F):
        r = RC.step(q, rho, g, F, 0.0, rng, phi, dphi); q, rho = r["q"], r["rho"]
        if l >= 60 * F and l % 8 == 0:
            Qs.append(F * q[0]); Rs.append(rho[0])
    return x, np.array(Qs), np.array(Rs)


if __name__ == "__main__":
    from multiprocessing import get_context
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 32
    with get_context("fork").Pool(procs) as P:
        R = P.map(one, [(x, SEED0 + 100 * i + k) for i, x in enumerate(XS) for k in range(SEEDS)])
    out = {}
    for x in XS:
        out[f"Q_{x:g}"] = np.concatenate([r[1] for r in R if r[0] == x]); out[f"rho_{x:g}"] = np.concatenate([r[2] for r in R if r[0] == x])
        Q, rh = out[f"Q_{x:g}"], out[f"rho_{x:g}"]
        print(f"x={x}: n={len(Q)}  E Q = {Q.mean():.3f} (theory {x/2:.3f})  E rho^2 = {np.mean(rh**2):.3f} (theory {1/(2*x):.3f})")
    np.savez(os.path.join(ROOT, "theory_out", "chain_vs_diffusion.npz"), **out)
