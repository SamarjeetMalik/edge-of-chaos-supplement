#!/usr/bin/env python3
"""T3 ratio step (2026-09-23). Given the past (state H, tangent v), is
    E[ ||phi'(Z) . u||^2 / ||u||^2 ]  <=  m_pi := sum_i m(q_i) pi_i   (pi_i = E[sum_a u_ia^2/||u||^2], expected share)
and <= m_w := sum_i m(q_i) w_i (w_i = s_i^2/sum s^2, share of expectation)?  Exact Monte Carlo over one layer's weights.
Without alignment (Cov(Z, u) = 0) the first holds with EQUALITY. Price's theorem: own-node alignment lowers the ratio,
cross-node alignment raises it. Case 1 builds a state with purely cross-node alignment; case 2 scans random states."""
import sys, math, numpy as np
xs, ws = np.polynomial.hermite_e.hermegauss(120); ws = ws / ws.sum()
dphi = lambda z: 1 / np.cosh(z) ** 2
m = lambda q: float((ws * dphi(np.sqrt(q) * xs) ** 2).sum())

def check(A, H, v, ss, sn, F, N=200000, seed=0):
    rng = np.random.default_rng(seed); n = A.shape[0]
    q = (ss ** 2 * (H ** 2).sum(1) + sn ** 2 * ((A @ H) ** 2).sum(1)) / F
    s = (ss ** 2 * (v ** 2).sum(1) + sn ** 2 * ((A @ v) ** 2).sum(1)) / F
    mq = np.array([m(x) for x in q])
    rat = np.empty(N); sh = np.zeros(n); B = 20000
    for k in range(0, N, B):
        Ws = rng.standard_normal((B, F, F)) / math.sqrt(F); Wn = rng.standard_normal((B, F, F)) / math.sqrt(F)
        Z = ss * np.einsum('nf,bfg->bng', H, Ws) + sn * np.einsum('nf,bfg->bng', A @ H, Wn)
        u = ss * np.einsum('nf,bfg->bng', v, Ws) + sn * np.einsum('nf,bfg->bng', A @ v, Wn)
        U = (u ** 2).sum((1, 2)); rat[k:k + B] = ((dphi(Z) ** 2 * u ** 2).sum((1, 2))) / U
        sh += ((u ** 2).sum(2) / U[:, None]).sum(0)
    pi = sh / N; w = s / s.sum()
    se = rat.std() / math.sqrt(N)
    return float(rat.mean()), float(se), float(mq @ pi), float(mq @ w)

if __name__ == "__main__":
    F = 6; ss, sn = 1.5, 0.5
    A = np.array([[0., 1.], [1., 0.]])
    e = np.zeros(F); e[0] = 1; f = np.zeros(F); f[1] = 1
    print("case 1: two nodes, state of node 1 along e, tangent only on node 2 along e (purely cross-node alignment)")
    for amp in (0.5, 1.0, 1.5, 2.5):
        H = np.vstack([amp * math.sqrt(F) * e, 0.3 * math.sqrt(F) * f]); v = np.vstack([0 * e, e])
        r, se, mpi, mw = check(A, H, v, ss, sn, F)
        print(f"  |H1|={amp:.1f}:  E ratio {r:.4f} +/- {se:.4f}   m_pi {mpi:.4f} ({(r-mpi)/se:+.1f} SE)   m_w {mw:.4f} ({(r-mw)/se:+.1f} SE)")
    print("  control, same states but tangent on node 1 (own-node alignment):")
    for amp in (1.0, 2.5):
        H = np.vstack([amp * math.sqrt(F) * e, 0.3 * math.sqrt(F) * f]); v = np.vstack([e, 0 * e])
        r, se, mpi, mw = check(A, H, v, ss, sn, F)
        print(f"  |H1|={amp:.1f}:  E ratio {r:.4f} +/- {se:.4f}   m_pi {mpi:.4f} ({(r-mpi)/se:+.1f} SE)   m_w {mw:.4f} ({(r-mw)/se:+.1f} SE)")
    print("case 2: random states on a 6-node path, bounded state |H| <= 1 (tanh range)")
    rng = np.random.default_rng(3); import networkx as nx
    A = nx.to_numpy_array(nx.path_graph(6)); mu = np.abs(np.linalg.eigvalsh(A)).max(); sn = 1 / (2 * mu)
    worst = (-9, None)
    for t in range(40):
        H = np.tanh(2 * rng.standard_normal((6, F))); v = rng.standard_normal((6, F)) * rng.uniform(0, 1, (6, 1))
        r, se, mpi, mw = check(A, H, v, ss, sn, F, N=40000, seed=t)
        if (r - mpi) / se > worst[0]:
            worst = ((r - mpi) / se, (r, mpi, mw, se))
    z, (r, mpi, mw, se) = worst
    print(f"  worst of 40 random states: E ratio {r:.4f} vs m_pi {mpi:.4f} ({z:+.1f} SE), m_w {mw:.4f} ({(r-mw)/se:+.1f} SE)")
