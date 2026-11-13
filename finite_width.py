"""Exact finite-width linear boundary (Theorem 1 of the paper, 2026-09-14).

For the linear tangent recursion v -> sigma_s v W_s + sigma_n A v W_n with W entries
i.i.d. N(0, 1/F) and symmetric A, the top Lyapunov exponent is exactly
    chi_lin(F) = 1/2 log g + 1/2 (digamma(F/2) - log(F/2)),   g = sigma_s^2 + mu_max^2 sigma_n^2
(block-diagonalize in A's eigenbasis; each block is a product of i.i.d. Gaussian matrices,
Newman 1986). It vanishes at g = g_lin(F) = exp(log(F/2) - digamma(F/2)) = 1 + 1/F + O(F^-2).
This replaces the empirical interpolation (1 + 0.5632/F)^2 used before 2026-09-14.
"""
import math
from scipy.special import digamma


def gamma_F(F):
    """Finite-width penalty: chi_lin(F) - 1/2 log g."""
    return 0.5 * (float(digamma(F / 2.0)) - math.log(F / 2.0))


def g_lin(F):
    """Critical gain of the linear network at width F."""
    return math.exp(-2.0 * gamma_F(F))


def sigma_crit(F):
    """Critical self-scale at sigma_n = 0 (the old table's sigma_s*(F))."""
    return math.sqrt(g_lin(F))


def ray_boundary(F, ray_frac=0.5):
    """Linear crossing in sigma_s on the ray mu_max sigma_n = ray_frac."""
    return math.sqrt(g_lin(F) - ray_frac ** 2)
