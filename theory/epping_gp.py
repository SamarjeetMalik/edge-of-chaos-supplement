#!/usr/bin/env python3
r"""Epping et al. (NeurIPS 2024, arXiv:2406.02269) non-oversmoothing criterion.

"Graph Neural Networks Do Not Always Oversmooth", Epping, Rene, Helias, Schaub.

This implements THEIR criterion, not an approximation of it, so that the `epping`
arm of experiments/e11_init.py is a faithful baseline rather than a
hand-rolled stand-in. Everything below is traced to a numbered equation.

  (6)  A = I - (g/d_max)(D - Adj)                 row-stochastic, g in (0,1)
  (9)  K^{l+1} = sigma_b^2 11^T + sigma_w^2 A C^{l} A^T
  (22) C_{gd} = (2/pi) arcsin( (pi/2)K_{gd} / sqrt((1+(pi/2)K_{gg})(1+(pi/2)K_{dd})) )
       -- analytic only for phi(x) = erf(sqrt(pi) x / 2), which is the activation
       all of their experiments use, and which is exactly our `erf`.
  (17) H_{ab,gd} = sigma_w^2 sum_{tf} (1/2)(1+delta_{gd}) A_{at} A_{bf} dC_{tf}/dK_{gd}
  (20) max_i |lambda_i^p| > 1   <=>  NON-OVERSMOOTHING (chaotic)

The linearization point for (20) is the CONSTANT-covariance (zero-distance) state
K_{ab} = k, not a general equilibrium; row-stochasticity makes that an exact fixed
point (19), which is what makes the criterion well posed.

------------------------------------------------------------------------------
TWO THINGS THE PAPER DOES NOT GIVE, BOTH RESOLVED AGAINST THE AUTHORS' OWN CODE
------------------------------------------------------------------------------
1. dC/dK is never printed for a general graph. Differentiating (22), with
   s = pi/2 and z_{tf} = s K_{tf}/sqrt((1+sK_{tt})(1+sK_{ff})):

     dC_{tf}/dK_{gd} = (2/pi)(1-z^2)^{-1/2} [
           s * 1[{t,f} == {g,d}] / sqrt((1+sK_tt)(1+sK_ff))
         - (z/2) s ( 1[g=d=t]/(1+sK_tt) + 1[g=d=f]/(1+sK_ff) ) ]

   with K_{gd} and K_{dg} treated as ONE variable. `--selftest` checks this
   against central finite differences and checks that (17) assembled from it
   reproduces the true Jacobian of the map (9)+(22).

2. THE PAPER'S PRINTED COMPLETE-GRAPH COEFFICIENTS (35)-(38) ARE WRONG, and we
   do not use them. Eq (19) forces g_a + g_c = h_a + h_c = sigma_w^2 (setting
   C_a = C_c = c must return sigma_b^2 + sigma_w^2 c in both). The printed
   values violate this -- at N=5, g=0.3 they give 1.7575 and 2.1569 sigma_w^2 --
   and using them yields critical values wrong by up to 46x.

   The authors' RELEASED CODE is correct (github.com/bepping/non-oversmoothing-gcns,
   src/GCN_methods/models.py, class complete_graph_GCNGP), and satisfies both
   identities identically:
       b = 1 - g,  eps = g/(N-1),  so b + (N-1)eps = 1 and
       g_a + g_c = h_a + h_c = sigma_w^2 [b + (N-1)eps]^2 = sigma_w^2.
   So (35)-(38) are typos in the manuscript, their published Figure 1 is fine,
   and implementing the corrected algebra IS implementing their method. We use
   their code's coefficients verbatim below and `--selftest` asserts the two
   identities hold.

Usage:
    python theory/epping_gp.py --selftest
    python theory/epping_gp.py --table          # sigma_w,crit^2, complete graph
"""
import argparse
import sys

import numpy as np

S = np.pi / 2.0                      # the (pi/2) that appears throughout eq (22)


# ---------------------------------------------------------------------------
# eq (22) and its derivative, for phi(x) = erf(sqrt(pi) x / 2)
# ---------------------------------------------------------------------------
def C_of_K(K):
    """eq (22), elementwise on a full covariance matrix K."""
    d = np.sqrt(1.0 + S * np.diag(K))
    z = S * K / np.outer(d, d)
    return (2.0 / np.pi) * np.arcsin(np.clip(z, -1.0, 1.0))


def C_a(k):
    """Diagonal branch of (22): C(K_tt = K_tf = k). Used for the scalar state."""
    return (2.0 / np.pi) * np.arcsin(S * k / (1.0 + S * k))


def dC_dK(K):
    """d C_{tf} / d K_{gd} at K, as an (N,N,N,N) array. K_{gd} and K_{dg} are ONE
    variable, which is the convention that makes eq (17) reproduce the Jacobian."""
    n = K.shape[0]
    dg = np.sqrt(1.0 + S * np.diag(K))
    z = S * K / np.outer(dg, dg)
    z = np.clip(z, -1.0 + 1e-15, 1.0 - 1e-15)
    pref = (2.0 / np.pi) / np.sqrt(1.0 - z ** 2)

    out = np.zeros((n, n, n, n))
    # term 1: unordered pair match {t,f} == {g,d}
    for t in range(n):
        for f in range(n):
            val = pref[t, f] * S / (dg[t] * dg[f])
            out[t, f, t, f] += val
            out[t, f, f, t] += val if t != f else 0.0
    # term 2: only fires on the diagonal variable K_{gg}
    for t in range(n):
        for f in range(n):
            c = pref[t, f] * (z[t, f] / 2.0) * S
            out[t, f, t, t] -= c / (1.0 + S * K[t, t])
            out[t, f, f, f] -= c / (1.0 + S * K[f, f])
    return out


# ---------------------------------------------------------------------------
# the operator, the scalar state, and eq (17)/(20)
# ---------------------------------------------------------------------------
def shift_operator(adj, g):
    """eq (6). Row-stochastic by construction; asserted."""
    deg = adj.sum(axis=1)
    d_max = deg.max()
    A = np.eye(adj.shape[0]) - (g / d_max) * (np.diag(deg) - adj)
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-12), "operator not row-stochastic"
    return A


def scalar_fixed_point(sw2, sb2=0.0, iters=20000, tol=1e-14):
    """k = sigma_b^2 + sigma_w^2 C_a(k), the constant-covariance state (19).

    For sb2 = 0 and sw2 <= 1 the only root is k = 0; a positive root opens for
    sw2 > 1, which is why every critical value is > 1."""
    k = max(sb2, 1e-3 if sw2 > 1.0 else 0.0)
    if sb2 == 0.0 and sw2 <= 1.0:
        return 0.0
    for _ in range(iters):
        nk = sb2 + sw2 * C_a(k)
        if abs(nk - k) < tol:
            return nk
        k = nk
    return k


def perturbation_radius(A, sw2, sb2=0.0):
    """max_i |lambda_i^p| of eq (17), linearized at the constant-covariance state."""
    n = A.shape[0]
    k = scalar_fixed_point(sw2, sb2)
    K = np.full((n, n), k)
    dC = dC_dK(K)
    # H_{ab,gd} = sw2 * sum_{tf} (1/2)(1+delta_gd) A_at A_bf dC_{tf}/dK_{gd}
    M = np.einsum("at,bf,tfgd->abgd", A, A, dC, optimize=True) * sw2
    w = np.ones((n, n)) * 0.5
    np.fill_diagonal(w, 1.0)
    M = M * w[None, None, :, :]
    H = M.reshape(n * n, n * n)
    # H is non-symmetric, so complex pairs are possible: take the modulus.
    return float(np.max(np.abs(np.linalg.eigvals(H))))


def sigma_w_sq_crit(adj, g, sb2=0.0, lo=1.0 + 1e-9, hi=1e6, iters=200):
    """Bisect eq (20): the sigma_w^2 at which max|lambda^p| = 1."""
    f = lambda x: perturbation_radius(shift_operator(adj, g), x, sb2) - 1.0
    if f(hi) < 0:
        return float("nan")
    for _ in range(iters):
        mid = np.sqrt(lo * hi)                 # geometric: the range spans decades
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-12:
            break
    return float(np.sqrt(lo * hi))


# ---------------------------------------------------------------------------
# complete graph: the authors' own two-variable reduction (their models.py)
# ---------------------------------------------------------------------------
def complete_graph_coeffs(N, g, sw2=1.0):
    """g_a, g_c, h_a, h_c exactly as in the authors' released code."""
    b = 1.0 - g
    eps = g / (N - 1.0)
    g_a = (b ** 2 + (N - 1) * eps ** 2) * sw2
    g_c = 2 * ((N - 1) * b * eps + (N - 2) * (N - 1) / 2 * eps ** 2) * sw2
    h_a = (2 * b * eps + (N - 2) * eps ** 2) * sw2
    h_c = (b ** 2 + eps ** 2 + 2 * (N - 2) * (N - 3) / 2 * eps ** 2
           + 2 * (N - 2) * (eps * b + eps ** 2)) * sw2
    return g_a, g_c, h_a, h_c


def complete_graph_crit(N, g, sb2=0.0, lo=1.0 + 1e-12, hi=1e9):
    """sigma_w^2 at which the c-map slope at c=1 equals 1 (their chaos_condition).

    slope = (h_c - g_c) * C'_c(K) / K  with  K = sb2 + sw2 C_a(K),
    C'_c(K) = (2/pi) r / sqrt(1-r^2),  r = (pi/2)K/(1+(pi/2)K).
    Since h_c - g_c = sw2 u^2 with u = 1 - gN/(N-1), this is sw2 u^2 C'_c(K)/K.
    """
    def slope(sw2):
        K = scalar_fixed_point(sw2, sb2)
        if K <= 0.0:
            return -1.0
        r = S * K / (1.0 + S * K)
        Cc = (2.0 / np.pi) * r / np.sqrt(max(1.0 - r ** 2, 1e-300))
        _, g_c, _, h_c = complete_graph_coeffs(N, g, sw2)
        return (h_c - g_c) * Cc / K - 1.0
    if slope(hi) < 0:
        return float("nan")
    for _ in range(300):
        mid = np.sqrt(lo * hi)
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-13:
            break
    return float(np.sqrt(lo * hi))


def complete_adj(N):
    return np.ones((N, N)) - np.eye(N)


# ---------------------------------------------------------------------------
def selftest():
    fails = []

    def chk(ok, msg):
        fails.append(not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")

    print("=== epping_gp selftest ===")

    # 1. The identities eq (19) forces, which the PRINTED (35)-(38) violate.
    worst = 0.0
    for N in (5, 7, 10, 100):
        for g in (0.15, 0.3, 0.5, 0.9):
            ga, gc, ha, hc = complete_graph_coeffs(N, g, 1.0)
            worst = max(worst, abs(ga + gc - 1.0), abs(ha + hc - 1.0))
    chk(worst < 1e-12,
        f"authors' coefficients satisfy g_a+g_c = h_a+h_c = sigma_w^2 (max dev {worst:.2e})")

    # 2. h_c - g_c = g_a - h_a = sigma_w^2 u^2
    worst = 0.0
    for N in (5, 10, 50):
        for g in (0.2, 0.45, 0.8):
            ga, gc, ha, hc = complete_graph_coeffs(N, g, 1.0)
            u = 1.0 - g * N / (N - 1.0)
            worst = max(worst, abs((hc - gc) - u ** 2), abs((ga - ha) - u ** 2))
    chk(worst < 1e-12, f"h_c-g_c = g_a-h_a = u^2 (max dev {worst:.2e})")

    # 3. dC/dK against central finite differences.
    rng = np.random.default_rng(0)
    n = 5
    B = rng.standard_normal((n, n))
    K = B @ B.T / n + np.eye(n)
    ana = dC_dK(K)
    worst, h = 0.0, 1e-6
    for gi in range(n):
        for di in range(gi, n):
            Kp, Km = K.copy(), K.copy()
            Kp[gi, di] += h; Kp[di, gi] = Kp[gi, di]
            Km[gi, di] -= h; Km[di, gi] = Km[gi, di]
            num = (C_of_K(Kp) - C_of_K(Km)) / (2 * h)
            worst = max(worst, float(np.abs(num - ana[:, :, gi, di]).max()))
    chk(worst < 1e-7, f"dC/dK matches finite differences (max dev {worst:.2e})")

    # 4. eq (17) reproduces the true Jacobian of the map (9)+(22).
    A = shift_operator(complete_adj(n), 0.3)
    sw2, sb2 = 2.0, 0.0
    k = scalar_fixed_point(sw2, sb2)
    K0 = np.full((n, n), k)
    dC = dC_dK(K0)
    M = np.einsum("at,bf,tfgd->abgd", A, A, dC, optimize=True) * sw2
    w = np.ones((n, n)) * 0.5
    np.fill_diagonal(w, 1.0)
    M = M * w[None, None, :, :]

    def T(K):
        return sb2 + sw2 * (A @ C_of_K(K) @ A.T)

    # Test H as an OPERATOR, not entrywise. Eq (16) sums over ORDERED (gamma,
    # delta), so for a symmetric Delta the off-diagonal variable is visited
    # twice; the 1/2(1+delta) weight in (17) is exactly what compensates. An
    # entrywise comparison against a single-variable finite difference is
    # therefore off by 2 on the off-diagonals and tests the wrong thing.
    # What must hold -- and what eq (20) actually uses -- is
    #     (H vec(Delta))_{ab} = d/dh T(K0 + h Delta)|_{h=0}.
    worst, h = 0.0, 1e-6
    for trial in range(4):
        D = rng.standard_normal((n, n))
        D = D + D.T                                   # symmetric perturbation
        num = (T(K0 + h * D) - T(K0 - h * D)) / (2 * h)
        ana = np.einsum("abgd,gd->ab", M, D, optimize=True)
        worst = max(worst, float(np.abs(num - ana).max()))
    chk(worst < 1e-6,
        f"eq (17) acting on a symmetric perturbation equals d/dh T (max dev {worst:.2e})")

    # 5. The two independent routes must agree: the c-map slope (their
    #    chaos_condition) and the eq (20) eigenvalue test.
    worst = 0.0
    for N in (5, 7):
        for g in (0.1, 0.3):
            a = complete_graph_crit(N, g)
            b = sigma_w_sq_crit(complete_adj(N), g)
            worst = max(worst, abs(a - b) / a)
            print(f"        N={N} g={g}: c-map {a:.6f}  eq(20) {b:.6f}")
    chk(worst < 1e-5, f"c-map and eq (20) agree (max rel dev {worst:.2e})")

    # 6. Structure: depends on (g,N) only through u, hence symmetric u -> -u.
    N = 5
    a = complete_graph_crit(N, 0.7)
    b = complete_graph_crit(N, 0.9)          # u = -0.125 and +0.125 at N=5
    chk(abs(a - b) / a < 1e-9,
        f"symmetric under u -> -u (g=0.7 {a:.4f} vs g=0.9 {b:.4f})")

    # 7. Every critical value exceeds 1 (their Appendix D).
    vals = [complete_graph_crit(N, g) for N in (5, 20) for g in (0.05, 0.2, 0.5)]
    chk(all(v > 1.0 for v in vals), f"all sigma_w,crit^2 > 1 (min {min(vals):.4f})")

    print("\nSELFTEST:", "FAIL" if any(fails) else "PASS")
    return 1 if any(fails) else 0


def table():
    print("sigma_w,crit^2, complete graph, sigma_b^2 = 0, phi = erf(sqrt(pi)x/2)")
    Ns = (5, 10, 20, 100)
    print("   g    " + "".join(f"N={n:<12d}" for n in Ns))
    for g in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        row = "".join(f"{complete_graph_crit(n, g):<14.6f}" for n in Ns)
        print(f"  {g:.2f}  {row}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        sys.exit(table())
    sys.exit(selftest())
