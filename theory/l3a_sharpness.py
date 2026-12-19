#!/usr/bin/env python3
"""In what sense is the constant K/S of lemma L3a sharp? (2026-09-25; pure Python, no numpy).

The check in theory/l3a_contraction.py takes the minimum over rho of the slack (1 - r^2) - u(1 + (K/S) q rho^2), which is 0 at
rho = 0 by construction, so it shows only that the bound never fails. This script measures the slack relative to the term the
bound keeps, u (K/S) q rho^2, over rho in (0, 1): its minimum tends to 0 in proportion to q, so K/S is sharp as q -> 0 (the
window regime, q ~ F^-1/2), and not at fixed q. tanh; Gaussian expectations by Simpson's rule on [-12, 12].
"""
import math

N, A, B = 4000, -12.0, 12.0
H = (B - A) / N
XS = [A + i * H for i in range(N + 1)]
W = [(1 if i in (0, N) else (4 if i % 2 else 2)) * H / 3 * math.exp(-x * x / 2) / math.sqrt(2 * math.pi) for i, x in enumerate(XS)]


def E(fn):
    return sum(w * fn(x) for w, x in zip(W, XS))


if __name__ == "__main__":
    for q in (0.5, 0.2, 0.05, 0.02, 0.01, 0.005):
        s = math.sqrt(q)
        P = E(lambda x: math.tanh(s * x) ** 2); S = E(lambda x: math.cosh(s * x) ** -4)
        Q = E(lambda x: math.cosh(s * x) ** -4 * x * x); T = E(lambda x: math.tanh(s * x) * math.cosh(s * x) ** -2 * x)
        c = (S - Q) / q / S; rel = []
        for k in range(1, 200):
            rho = 0.005 * k; u = 1 - rho * rho
            r2 = rho * rho * T * T / (P * (rho * rho * Q + u * S)); kept = u * c * q * rho * rho
            rel.append(((1 - r2) - u * (1 + c * q * rho * rho)) / kept)
        print(f"q={q:6.3f}  K/S={c:.4f}  relative slack over rho in (0,1): min {min(rel):.4f} (min/q {min(rel) / q:.3f}), max {max(rel):.3f}")
