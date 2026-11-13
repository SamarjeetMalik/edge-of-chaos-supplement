#!/usr/bin/env python3
r"""First pass at proving Conjecture 1 WITH the alignment term, instead of
assuming it vanishes.

THE SITUATION
-------------
Conjecture 1 says  chi*_phi <= chi*_lin + 1/2 log E[phi'(Z)^2].
It is exactly tight when phi' is constant across coordinates (Prop. 4), and the
paper locates the obstruction precisely: conditional on the state and tangent,
(Z, u) is jointly Gaussian with covariance eq. (6), and the factorization that
delivers the bound is exact only when that covariance vanishes. Measured, it does
not -- alignment 0.281 on the certificate corpus.

The paper then reports something the proof attempt should have used: alignment
tracks the certificate slack at r = -0.81 (partial -0.76), and MORE alignment
means MORE margin. A correlation that strong says the correction is systematic,
not noise, and its sign says the obstruction HELPS. That is the opposite of an
obstruction; it is an unused resource.

THE DECOMPOSITION
-----------------
Per layer, v^{l+1} = phi'(Z) . u, so the one-step gain over the linear map is

    G = ||v^{l+1}||^2 / ||u||^2 = sum_ia phi'(Z_ia)^2 u_ia^2 / sum_ia u_ia^2,

i.e. a WEIGHTED average of phi'^2 with weights w_ia = u_ia^2/||u||^2. The bound
needs <phi'^2>_w <= E[phi'^2] (unweighted). Independence would give it; instead
we compute the correction exactly.

For a mean-zero jointly Gaussian pair (Z,u), Var Z = q, Var u = s^2, corr rho,
write u = (c/q) Z + xi with xi independent of Z. Then

    E[phi'(Z)^2 u^2] = s^2 E[phi'(Z)^2] * ( 1 - rho^2 (1 - kappa) ),
    kappa := E[phi'(Z)^2 Z^2] / ( q E[phi'(Z)^2] ).

CLAIM (the lemma this rests on):  kappa <= 1.
    kappa <= 1  <=>  Cov(phi'(Z)^2, Z^2) <= 0.
phi odd => phi' even; for every activation in the paper's class phi'^2 is
non-increasing in |x| while Z^2 is increasing in |x|, so the covariance of a
decreasing and an increasing function of the same variable is <= 0 (Chebyshev's
association / Harris inequality).

CONSEQUENCE
    E[phi'(Z)^2 u^2] <= s^2 E[phi'(Z)^2],  with the deficit exactly
    rho^2 (1 - kappa), strictly positive whenever the alignment is nonzero and
    phi' is non-constant.

So the alignment does not obstruct the bound -- it strengthens it, by a factor
(1 - rho^2(1-kappa)), and the strengthening grows with rho^2. That is exactly the
sign and the monotonicity the r = -0.81 measurement reports.

WHAT THIS IS AND IS NOT
    IS:     an exact one-step identity plus a proved inequality, giving a bound
            that carries the alignment explicitly rather than wishing it away.
    IS NOT: the full quenched statement. Going from one step to chi* needs the
            stationary average of log G, and (Z,u) at different layers are not
            independent. Oseledets gives existence of the limit; what remains is
            to control E_stationary[log G], where Jensen (log concave) points the
            right way but the layer-to-layer dependence still needs an argument.

Usage:  python theory/corrected_quenched_bound.py            # verify
        python theory/corrected_quenched_bound.py --selftest # gates
"""
import sys

import numpy as np
from scipy.special import erf

# 201, matching induced_boundary.py. numpy's hermegauss computes weights as
# 1/(fm*fm) and overflows above ~300 nodes, silently returning nan -- which a
# max()-based gate then reports as -inf and PASSES. Both were true here.
_GH_N = 201


def _gh(q):
    """Probabilists' Gauss-Hermite nodes/weights for N(0, q)."""
    x, w = np.polynomial.hermite_e.hermegauss(_GH_N)
    return x * np.sqrt(q), w / w.sum()


def _egauss(f, q):
    r"""E[f(Z)], Z ~ N(0,q), by ADAPTIVE quadrature split at the origin.

    Not Gauss-Hermite. GH is exact for polynomials and converges fast only for
    smooth integrands; softsign has phi'(x) = 1/(1+|x|)^2, so phi'^2 has a KINK
    at x = 0 and GH(201) misprices E[phi'^2] by ~5.7% at q = 1 -- which showed up
    here as a 1.4e-1 disagreement with direct simulation while the four smooth
    activations agreed to ~1e-3. Splitting the interval at 0 puts the kink on a
    boundary, where adaptive quadrature handles it exactly.
    """
    from scipy.integrate import quad
    s = np.sqrt(q)

    def g(x):
        return f(np.array([x]))[0] * np.exp(-x * x / (2 * q)) / (s * np.sqrt(2 * np.pi))

    lo, _ = quad(g, -40 * s, 0.0, limit=400)
    hi, _ = quad(g, 0.0, 40 * s, limit=400)
    return lo + hi


ACTS = {
    "tanh":      lambda x: 1.0 - np.tanh(x) ** 2,
    "erf":       lambda x: np.exp(-np.pi * x ** 2 / 4.0),
    "arctan":    lambda x: 1.0 / (1.0 + x ** 2),
    "softsign":  lambda x: 1.0 / (1.0 + np.abs(x)) ** 2,
    "sublinear": lambda x: (1.0 + x ** 2) ** (-1.25) * (1.0 + x ** 2 / 2.0),
}


def kappa(dphi, q):
    """E[phi'(Z)^2 Z^2] / (q E[phi'(Z)^2]) for Z ~ N(0,q)."""
    num = _egauss(lambda x: dphi(x) ** 2 * x ** 2, q)
    den = _egauss(lambda x: dphi(x) ** 2, q) * q
    return num / den


def predicted(dphi, q, s2, rho):
    """The identity's prediction for E[phi'(Z)^2 u^2]."""
    ed2 = _egauss(lambda x: dphi(x) ** 2, q)
    return s2 * ed2 * (1.0 - rho ** 2 * (1.0 - kappa(dphi, q)))


def monte_carlo(dphi, q, s2, rho, n=4_000_000, seed=0):
    """Direct simulation of E[phi'(Z)^2 u^2] for a correlated Gaussian pair."""
    r = np.random.default_rng(seed)
    z = r.standard_normal(n)
    e = r.standard_normal(n)
    Z = np.sqrt(q) * z
    U = np.sqrt(s2) * (rho * z + np.sqrt(max(1 - rho ** 2, 0.0)) * e)
    return float(np.mean(dphi(Z) ** 2 * U ** 2))


def main(selftest=False):
    print("=" * 76)
    print("LEMMA  kappa = E[phi'^2 Z^2] / (q E[phi'^2])  must be <= 1")
    print("=" * 76)
    print(f"  {'activation':<12}" + "".join(f"{('q='+str(q)):>12}" for q in (0.1, 0.5, 1.0, 3.0, 10.0)))
    worst, n_bad = -np.inf, 0
    for name, dphi in ACTS.items():
        row = ""
        for q in (0.1, 0.5, 1.0, 3.0, 10.0):
            k = kappa(dphi, q)
            if not np.isfinite(k):
                n_bad += 1
            worst = max(worst, k)
            row += f"{k:>12.6f}"
        print(f"  {name:<12}{row}")
    verdict = ("** NON-FINITE: the gate is meaningless, do not read it as a pass **"
               if n_bad else "OK (<= 1)" if worst <= 1.0 else "** VIOLATED **")
    print(f"\n  max kappa over all cells = {worst:.6f}   {verdict}")
    print("  kappa = 1 exactly iff phi' is constant (the linear case), which is")
    print("  the same equality case as Prop. 3's Poincare argument.")

    print("\n" + "=" * 76)
    print("IDENTITY  E[phi'(Z)^2 u^2] = s^2 E[phi'^2] (1 - rho^2 (1 - kappa))")
    print("=" * 76)
    print(f"  {'activation':<12}{'q':>6}{'rho':>7}{'predicted':>14}{'monte carlo':>14}{'rel err':>11}")
    worst_err = 0.0
    for name, dphi in list(ACTS.items()):
        for q, rho in ((1.0, 0.0), (1.0, 0.5), (1.0, 0.9), (3.0, 0.7), (0.3, -0.6)):
            p = predicted(dphi, q, 2.0, rho)
            m = monte_carlo(dphi, q, 2.0, rho)
            err = abs(p - m) / m
            worst_err = max(worst_err, err)
            print(f"  {name:<12}{q:>6.1f}{rho:>7.2f}{p:>14.6f}{m:>14.6f}{err:>11.2e}")
    print(f"\n  worst relative error vs simulation = {worst_err:.2e}")

    print("\n" + "=" * 76)
    print("CONSEQUENCE  the alignment STRENGTHENS the bound; deficit = rho^2(1-kappa)")
    print("=" * 76)
    print(f"  {'activation':<12}{'q':>6}" + "".join(f"{('rho='+str(r)):>12}" for r in (0.0, 0.3, 0.5, 0.8)))
    for name, dphi in ACTS.items():
        for q in (1.0,):
            k = kappa(dphi, q)
            row = "".join(f"{100*(r**2*(1-k)):>11.3f}%" for r in (0.0, 0.3, 0.5, 0.8))
            print(f"  {name:<12}{q:>6.1f}{row}")
    print("\n  Read: at the measured alignment ~0.281, the one-step bound has")
    print("  roughly rho^2(1-kappa) of headroom -- monotone increasing in rho^2,")
    print("  which is the direction the r = -0.81 slack correlation reports.")

    if selftest:
        # n_bad guards the -inf false pass: a max() over nan is not evidence.
        ok = (n_bad == 0 and np.isfinite(worst)
              and worst <= 1.0 + 1e-12 and worst_err < 5e-3)
        print(f"\nSELFTEST: {'PASS' if ok else 'FAIL'} "
              f"(non-finite kappa: {n_bad}, kappa<=1: {worst <= 1.0 + 1e-12}, "
              f"identity: {worst_err:.2e} < 5e-3)")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main("--selftest" in sys.argv))
