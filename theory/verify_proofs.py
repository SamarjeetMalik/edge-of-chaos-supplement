#!/usr/bin/env python3
"""R-d verification suite (2026-09-23): one numerical check per proved result, with an explicit pass rule.

Each check tests the displayed statement (or a displayed step of its proof) on instances the proof covers, independently of the
scripts that produced the paper's numbers. A FAIL means the statement or the step is wrong as written, or the check is.
Exit code 1 if anything fails.

  python theory/verify_proofs.py          fast checks (~1 min)
  python theory/verify_proofs.py --full   adds the chain checks for Theorem 3 and Propositions 5, 6 (~several min)
"""
import math, sys, time
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import digamma, erf

RNG = np.random.default_rng(20260923)
XS, WS = np.polynomial.hermite_e.hermegauss(240); WS = WS / WS.sum()
SQP = math.sqrt(math.pi) / 2
ACTS = {  # phi, phi' (scalar), vectorized phi, phi', leading correction (c, p) of psi = phi(x)/x = 1 - c|x|^p + ...
    "tanh": (math.tanh, lambda x: 1 / math.cosh(min(abs(x), 300)) ** 2, np.tanh, lambda z: 1 / np.cosh(z) ** 2, 2),
    "erf": (lambda x: erf(SQP * x), lambda x: math.exp(-math.pi * x * x / 4),
            lambda z: erf(SQP * z), lambda z: np.exp(-np.pi * z * z / 4), 2),
    "arctan": (math.atan, lambda x: 1 / (1 + x * x), np.arctan, lambda z: 1 / (1 + z * z), 2),
    "softsign": (lambda x: x / (1 + abs(x)), lambda x: 1 / (1 + abs(x)) ** 2,
                 lambda z: z / (1 + np.abs(z)), lambda z: 1 / (1 + np.abs(z)) ** 2, 1),
}
gamF = lambda F: 0.5 * (digamma(F / 2) - math.log(F / 2))
RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def gauss_E(f, q):
    """E f(sqrt(q) xi) for scalar f, by adaptive quadrature (softsign has a kink at 0)."""
    s = math.sqrt(q)
    val, _ = quad(lambda x: f(s * x) * math.exp(-x * x / 2), -40, 40, points=[0.0], limit=400, epsabs=1e-14, epsrel=1e-13)
    return val / math.sqrt(2 * math.pi)


# ---------------------------------------------------------------------------------------------- Theorem 1
def thm_exactlin():
    worst = max(abs(F * F * (gamF(F) + 1 / (2 * F))) for F in (8, 32, 128, 512, 2048))
    check("Thm 1: gamma_F = -1/(2F) + O(F^-2)", worst < 1.0, f"max F^2 |gamma_F + 1/(2F)| = {worst:.3f} over F = 8..2048")
    # quenched top exponent of the linear tangent on an irregular graph, against 1/2 log g + gamma_F
    A = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 0]], float)
    mu = np.abs(np.linalg.eigvalsh(A)).max(); F, L, ss, sn = 4, 60000, 0.9, 0.5 / mu
    g = ss ** 2 + sn ** 2 * mu ** 2
    v = RNG.standard_normal((5, F)); logs = np.empty(L)
    for l in range(L):
        v = ss * v @ (RNG.standard_normal((F, F)) / math.sqrt(F)) + sn * (A @ v) @ (RNG.standard_normal((F, F)) / math.sqrt(F))
        nv = np.linalg.norm(v); logs[l] = math.log(nv); v /= nv
    b = logs[1000:].reshape(59, -1).mean(1); est, se = b.mean(), b.std(ddof=1) / math.sqrt(b.size)
    pred = 0.5 * math.log(g) + gamF(F)
    check("Thm 1: quenched linear exponent on an irregular 5-node graph (F = 4)", abs(est - pred) < 4 * se,
          f"measured {est:+.5f} +/- {se:.5f}, predicted 1/2 log g + gamma_F = {pred:+.5f}")


# ---------------------------------------------------------------------------------------------- Theorem 2, Prop 3
def G_of_g(name, g):
    phi, dphi = ACTS[name][0], ACTS[name][1]
    qs = brentq(lambda q: g * gauss_E(lambda y: phi(y) ** 2, q) - q, 1e-14, 50.0, xtol=1e-16, rtol=1e-15)
    return g * gauss_E(lambda y: dphi(y) ** 2, qs), qs


def thm_identity():
    worst = 0.0
    for name, (phi, dphi, *_r) in ACTS.items():
        for q in (0.01, 0.3, 1.0, 3.0):
            lhs = q * gauss_E(lambda y: dphi(y) ** 2, q) - gauss_E(lambda y: phi(y) ** 2, q)
            s = math.sqrt(q)  # X = s x; psi'(X) = (X phi'(X) - phi(X)) / X^2, so X^2 psi'^2 = (X phi' - phi)^2 / X^2
            rhs = q * gauss_E(lambda y: 0.0 if y == 0 else (y * dphi(y) - phi(y)) ** 2 / (y * y), q)
            worst = max(worst, abs(lhs - rhs))
    check("Thm 2: identity q E phi'^2 - E phi^2 = q E[X^2 psi'(X)^2]", worst < 1e-10,
          f"max abs error {worst:.1e} (4 activations x 4 q, adaptive quadrature)")
    for name, kap in (("tanh", 1 / 3), ("erf", 1 / 3), ("arctan", 1 / 3), ("softsign", math.pi / 32)):
        r = lambda d: (G_of_g(name, 1 + d)[0] - 1) / d ** 2
        rich = 2 * r(0.005) - r(0.01)                 # removes the O(delta) relative correction
        check(f"Thm 2: kappa_p for {name}", abs(rich / kap - 1) < 0.02,
              f"(G-1)/(g-1)^2 extrapolated to g -> 1: {rich:.5f} vs {kap:.5f}")
    mn = min(G_of_g(n, g)[0] - 1 for n in ACTS for g in (1.05, 1.5, 3.0, 6.0))
    check("Prop [mfnull]: G(g) > 1 for g > 1", mn > 0, f"min G - 1 = {mn:.2e} over 4 activations x g in (1.05, 6)")


# ---------------------------------------------------------------------------------------------- Lemmas L3a, L3b, L3c
def moments(name, q):
    phi, dphi = ACTS[name][2], ACTS[name][3]
    z = math.sqrt(q) * XS; f, d = phi(z), dphi(z)
    return (WS * f * f).sum(), (WS * d * d * XS * XS).sum(), (WS * d * d).sum(), (WS * f * d * XS).sum()


def lem_L3a():
    worst = 1e9
    for name in ("tanh", "erf", "arctan"):
        for q in (0.01, 0.05, 0.2, 0.5, 1.0, 2.0):
            P, Q, S, T = moments(name, q); K = (S - Q) / q
            for rho in np.concatenate([np.linspace(0, 0.999, 60), [0.9999, 1.0]]):
                u = 1 - rho * rho; r2 = rho * rho * T * T / (P * (rho * rho * Q + u * S))
                worst = min(worst, (1 - r2) - u * (1 + K / S * q * rho * rho))
    check("L3a: 1 - r^2 >= (1 - rho^2)(1 + (K/S) q rho^2)", worst > -1e-12, f"min slack {worst:+.1e} (smooth activations, 6 q x 62 rho)")
    K0 = (moments("tanh", 1e-4)[2] - moments("tanh", 1e-4)[1]) / 1e-4
    check("L3a/L3b: K(0) = 12|a| (tanh, a = -1/3)", abs(K0 - 4) < 0.01, f"K(1e-4) = {K0:.4f}")


def lem_L3b_steps():
    """The displayed steps of the rewritten numerator bound: interlacing, trace, spectrum, variance."""
    bad = []; phi, dphi = np.tanh, lambda z: 1 / np.cosh(z) ** 2
    for trial in range(300):
        F = int(RNG.integers(6, 60)); q = float(RNG.uniform(0.01, 3)); x = RNG.standard_normal(F)
        z = math.sqrt(q) * x; D = np.diag(dphi(z)); X = phi(z)
        PX = np.eye(F) - np.outer(X, X) / (X @ X); Avec = PX @ D @ x; Ah = Avec / np.linalg.norm(Avec)
        PA = PX - np.outer(Ah, Ah)                                   # projection onto range(P_X^perp) minus A
        M = D @ PA @ D
        lm = np.sort(np.linalg.eigvalsh(M))[::-1]; ld = np.sort(np.diag(D) ** 2)[::-1]
        if np.max(np.abs(PA @ PA - PA)) > 1e-10 or np.linalg.matrix_rank(PA, 1e-9) != F - 2: bad.append("PA not a corank-2 projection")
        if np.any(lm[:F - 2] < ld[2:] - 1e-12): bad.append("interlacing")
        if lm[0] > 1 + 1e-12: bad.append("lambda_max(M) > 1")
        if np.trace(M) < (np.diag(D) ** 2).sum() - 2 - 1e-12: bad.append("trace bound")
        if np.trace(M @ M) > lm[0] * np.trace(M) + 1e-12: bad.append("tr M^2 <= lambda_max tr M")
        if abs(np.max(np.abs(PX @ PA - PA))) > 1e-10: bad.append("P_X P_A != P_A")
    check("L3b: corank-2 projection, interlacing lambda_k(M) >= lambda_{k+2}(D^2), lambda_max <= 1, tr M >= sum phi'^2 - 2",
          not bad, "300 random (F, q, x)" + ("" if not bad else f"; violations: {sorted(set(bad))}"))
    # Var(e^T M e) = 2 tr M^2 for Gaussian e, used for Var(R | x)
    F = 20; M = np.diag(RNG.uniform(0.2, 1, F)); M = M @ np.eye(F)
    e = RNG.standard_normal((400000, F)); T = np.einsum("ni,ij,nj->n", e, M, e)
    check("L3b: Var(e^T M e) = 2 tr M^2", abs(T.var() / (2 * np.trace(M @ M)) - 1) < 0.02, f"ratio {T.var() / (2 * np.trace(M @ M)):.4f}")
    # the lemma itself: F (E log(1 - rho'^2) - log u - (K/S) q rho^2) >= -C, C independent of F, q, rho
    worst = 9.0
    for F, n in ((32, 20000), (256, 6000)):
        for k in (0.3, 3.0):
            q = k / math.sqrt(F); P, Q, S, T_ = moments("tanh", q); c = (S - Q) / q / S
            for rho in (0.0, 0.9, 0.9999):
                u = 1 - rho * rho; x = RNG.standard_normal((n, F)); e = RNG.standard_normal((n, F))
                zeta = rho * x + math.sqrt(u) * e; zz = math.sqrt(q) * x; X = phi(zz); Y = dphi(zz) * zeta
                l = np.log1p(-(X * Y).sum(1) ** 2 / ((X * X).sum(1) * (Y * Y).sum(1)))
                worst = min(worst, F * (l.mean() - math.log(u) - c * q * rho * rho))
    check("L3b: F(E log(1-rho'^2) - log u - (K/S) q rho^2) >= -C", worst > -2.5,
          f"worst {worst:+.2f} over F in (32, 256), q in (0.3, 3)/sqrt F, rho up to 0.9999 (paper reports about -1)")


def lem_L3c():
    for F in (16, 64):
        rho, n = 0.6, 400000
        x = RNG.standard_normal((n, F)); e = RNG.standard_normal((n, F)); y = rho * x + math.sqrt(1 - rho * rho) * e
        l = np.log1p(-(x * y).sum(1) ** 2 / ((x * x).sum(1) * (y * y).sum(1))) - math.log(1 - rho * rho)
        pred = digamma((F - 1) / 2) - digamma(F / 2); se = l.std() / math.sqrt(n)
        check(f"L3c: Bartlett E log(1-rho'^2) - log(1-rho^2) = psi((F-1)/2) - psi(F/2), Gaussian pairs, F = {F}",
              abs(l.mean() - pred) < 4 * se, f"MC {l.mean():+.5f} +/- {se:.5f} vs {pred:+.5f}")
    v = 4096 * (digamma(4095 / 2) - digamma(2048))
    check("L3c: F(psi((F-1)/2) - psi(F/2)) -> -1", abs(v + 1) < 1e-3, f"{v:+.5f} at F = 4096")


# ---------------------------------------------------------------------------------------------- Props 2, 4, 9, Thm 4
def prop_bound_and_finite():
    A = np.array([[0, 1, 1, 1, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 1, 0]], float)
    mu = np.abs(np.linalg.eigvalsh(A)).max(); F = 6; ss, sn = 1.3, 0.5 / mu; g = ss ** 2 + sn ** 2 * mu ** 2
    # Prop 2 (annealed, one step, from a fixed state and tangent)
    H = np.tanh(RNG.standard_normal((6, F))); v = RNG.standard_normal((6, F)); N = 40000
    Ws = RNG.standard_normal((N, F, F)) / math.sqrt(F); Wn = RNG.standard_normal((N, F, F)) / math.sqrt(F)
    Z = ss * H @ Ws + sn * (A @ H) @ Wn; U = ss * v @ Ws + sn * (A @ v) @ Wn
    r = ((1 / np.cosh(Z) ** 2 * U) ** 2).sum((1, 2)) / (g * (v ** 2).sum()); se = r.std() / math.sqrt(N)
    check("Prop [bound]: E||v'||^2 <= g ||v||^2 (one step, irregular graph, tanh)", r.mean() <= 1 + 4 * se, f"ratio {r.mean():.4f} +/- {se:.4f}")
    # Prop 4 at sigma_b = 0.5: E[(1/(L-L0)) log(||v^L||/||v^L0||)] <= 1/2 log(g m(sigma_b^2))
    sb, L, L0, S = 0.5, 120, 20, 96; m = (WS / np.cosh(sb * XS) ** 4).sum(); bound = 0.5 * math.log(g * m); ests = []
    for s in range(S):
        H = np.ones((6, F)); v = RNG.standard_normal((6, F)); tot = 0.0
        for l in range(L):
            Ws_ = RNG.standard_normal((F, F)) / math.sqrt(F); Wn_ = RNG.standard_normal((F, F)) / math.sqrt(F)
            Z = ss * H @ Ws_ + sn * (A @ H) @ Wn_ + sb * RNG.standard_normal(F)[None, :]
            v = (1 / np.cosh(Z) ** 2) * (ss * v @ Ws_ + sn * (A @ v) @ Wn_); H = np.tanh(Z)
            nv = np.linalg.norm(v); v /= nv
            if l >= L0: tot += math.log(nv)
        ests.append(tot / (L - L0))
    ests = np.array(ests); se = ests.std(ddof=1) / math.sqrt(S)
    check("Prop [finite]: finite-depth estimator <= 1/2 log(g m(sigma_b^2)) (sigma_b = 0.5, F = 6)", ests.mean() <= bound + 3 * se,
          f"{ests.mean():+.4f} +/- {se:.4f} vs bound {bound:+.4f}")


def prop_tradeoff():
    import networkx as nx
    worst = -9.0
    for A, F in ((nx.to_numpy_array(nx.path_graph(12)), 24), (nx.to_numpy_array(nx.lollipop_graph(8, 6)), 6),
                 (nx.to_numpy_array(nx.lollipop_graph(8, 6)), 16)):
        ev, E = np.linalg.eigh(A); k = int(np.argmax(np.abs(ev))); mu = abs(ev[k]); ss, sn = 1.0, 1 / (2 * mu)
        g = ss ** 2 + sn ** 2 * mu ** 2
        for spread in (0.0, 0.2, 1.0):
            for _ in range(6):
                v = np.outer(E[:, k], RNG.standard_normal(F)) + spread * RNG.standard_normal((A.shape[0], F))
                C = (ss ** 2 * v @ v.T + sn ** 2 * (A @ v) @ (A @ v).T) / F; lam = np.clip(np.linalg.eigvalsh(C), 0, None)
                Y = RNG.chisquare(F, (40000, lam.size)); samp = np.log(Y @ lam) - math.log((v ** 2).sum())
                R = (ss ** 2 * (v ** 2).sum() + sn ** 2 * ((A @ v) ** 2).sum()) / (v ** 2).sum()
                b = 1 - g * ((E[:, k] @ v) ** 2).sum() / (R * (v ** 2).sum())
                worst = max(worst, (samp.mean() - (math.log(R) + 2 * gamF(F) + 2 * b / (F - 2))) / (samp.std() / 200))
    check("Prop [tradeoff]: D(v) <= log R(v) + 2 gamma_F + 2 b(v)/(F-2)", worst < 4, f"max z of D - bound = {worst:+.2f} (54 tangents, 3 settings)")


def thm_regular():
    """Theorem 4 on the MLP (n = 1) chain: chi <= chi_lin(F) + 1/2 log m_bar, m_bar the realized mean of phi'(Z)^2."""
    F, g, L, S = 12, 1.6, 4000, 24; chi, lm = [], []
    for s in range(S):
        y = np.tanh(RNG.standard_normal(F)); w = RNG.standard_normal(F); tl = 0.0; tm = 0.0
        for l in range(L):
            Mx = RNG.standard_normal((F, F)) * math.sqrt(g / F); z = Mx.T @ y; u = Mx.T @ w; d = 1 / np.cosh(z) ** 2
            w = d * u; nw = np.linalg.norm(w); w /= nw; y = np.tanh(z)
            if l >= 500: tl += math.log(nw); tm += (d * d).mean()
        chi.append(tl / (L - 500)); lm.append(0.5 * math.log(tm / (L - 500)))
    diff = np.array(chi) - (0.5 * math.log(g) + gamF(F)) - np.array(lm); se = diff.std(ddof=1) / math.sqrt(S)
    check("Thm 4: chi <= chi_lin(F) + 1/2 log m_bar (MLP, F = 12, g = 1.6)", diff.mean() <= 3 * se,
          f"chi - bound = {diff.mean():+.5f} +/- {se:.5f}")


def prop_bias():
    """Prop [bias] hypotheses at sigma_b = 0.3, 0.6: simple root, 0 < f'(q*) < 1, kappa < 1, sup P/P_b < 1."""
    import os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import t2_bias_expansion as T2
    for sb in (0.3, 0.6):
        g = brentq(lambda g: T2.logG(g, sb), 1 + 1e-9, 30); dlg = (T2.logG(g * 1.0001, sb) - T2.logG(g * 0.9999, sb)) / (0.0002 * g)
        q = T2.qstar(g, sb); m = T2.moments(q); h = 1e-4 * q
        f1 = (g * T2.moments(q + h)["P"] - g * T2.moments(q - h)["P"]) / (2 * h); kap = m["T"] ** 2 / (m["S"] * (m["P"] + sb * sb / g))
        lam = max(g * T2.moments(v)["P"] / (g * T2.moments(v)["P"] + sb * sb) for v in np.linspace(sb * sb, g + sb * sb, 200))
        check(f"Prop [bias] hypotheses at sigma_b = {sb}", dlg > 0 and 0 < f1 < 1 and kap < 1 and lam < 1,
              f"dlogG/dg {dlg:.3f}, f'(q*) {f1:.3f}, kappa {kap:.3f}, sup P/P_b {lam:.3f}")


def prop_bias_chain():
    """Prop [bias]: F * 2chi at the mean-field root approaches a (sigma_b = 0.3, F = 128), up to next-order terms."""
    import t2_bias_expansion as T2, reduced_chain as RC
    sb, F = 0.3, 128; g = brentq(lambda g: T2.logG(g, sb), 1 + 1e-9, 30); a = T2.coeff(g, sb)["a"]
    phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(5); C = 64
    q = np.full(C, T2.qstar(g, sb)); rho = np.zeros(C); acc = np.zeros(C); n = 0
    for l in range(62000):
        r = RC.step(q, rho, np.full(C, g), F, sb, rng, phi, dphi)
        if l >= 2000:
            acc += np.log(g * r["B"] / F); n += 1
        q, rho = r["q"], r["rho"]
    v = F * acc / n; m, se = v.mean(), v.std(ddof=1) / math.sqrt(C)
    check("Prop [bias]: F 2chi at the root vs a (sigma_b = 0.3, F = 128)", abs(m - a) < 4 * se + 0.03,
          f"{m:+.3f} +/- {se:.3f} vs a = {a:+.3f} (tolerance 4 se + 0.03 for the next-order term)")


# ---------------------------------------------------------------------------------------------- chain checks (--full)
def chain_run(F, g, steps, S, seed, burn):
    """Exact (q, rho) chain at sigma_b = 0 (tanh). Returns per-chain means of 2*chi (with the chi^2_F control variate) and of q K rho^2."""
    rng = np.random.default_rng(seed); q = np.full(S, 1 / math.sqrt(F)); rho = np.zeros(S)
    qg = np.linspace(1e-6, 1.5, 3000); Kg = np.array([(moments("tanh", v)[2] - moments("tanh", v)[1]) / v for v in qg])
    a = np.zeros(S); c = np.zeros(S); n = 0
    for l in range(steps + burn):
        x = rng.standard_normal((S, F)); e = rng.standard_normal((S, F))
        zeta = rho[:, None] * x + np.sqrt(np.clip(1 - rho * rho, 0, 1))[:, None] * e; z = np.sqrt(q)[:, None] * x
        ph = np.tanh(z); dp = 1 / np.cosh(z) ** 2
        A_ = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1)
        if l >= burn:
            a += np.log(B / (zeta * zeta).sum(1)); c += q * np.interp(q, qg, Kg) * rho ** 2; n += 1
        q = g * A_ / F; rho = np.clip(C / np.sqrt(B * A_), -1, 1)
    return math.log(g) + 2 * gamF(F) + a / n, c / n            # 2 chi per chain (control variate: E log(sum zeta^2 / F) = 2 gamma_F)


def chain_samples(F, g, steps, S, seed, burn, thin=5):
    """Exact (q, rho) chain at sigma_b = 0 (tanh); returns thinned samples of q and rho^2 (all chains pooled)."""
    rng = np.random.default_rng(seed); q = np.full(S, 1 / math.sqrt(F)); rho = np.zeros(S); Q, R = [], []
    for l in range(steps + burn):
        x = rng.standard_normal((S, F)); e = rng.standard_normal((S, F))
        zeta = rho[:, None] * x + np.sqrt(np.clip(1 - rho * rho, 0, 1))[:, None] * e; z = np.sqrt(q)[:, None] * x
        ph = np.tanh(z); dp = 1 / np.cosh(z) ** 2
        A_ = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1)
        if l >= burn and l % thin == 0:
            Q.append(q.copy()); R.append(rho * rho)
        q = g * A_ / F; rho = np.clip(C / np.sqrt(B * A_), -1, 1)
    return np.concatenate(Q), np.concatenate(R)


def nextorder_and_L4():
    """Proposition 8 [prop:nextorder] (tanh next order) and Lemma L4 (lower tail, E rho^2), on the exact chain. Consistency checks against the
    stated orders: |m1 - (nu/2 + 11 nu^2/24)| F^{3/2} <= 10; |F Var/nu / 0.25 - 1| <= F^{-1/4}; |F E Lambda - two-term| <= 3 F^{-3/4};
    L4: P(q <= m1/2) falls with x = F nu and x E rho^2 stays bounded (<= 5)."""
    xs = np.linspace(-9, 9, 81); ws = np.exp(-xs * xs / 2); ws /= ws.sum()
    def Lam(q):
        z = math.sqrt(q) * xs; sh2 = 1 / np.cosh(z) ** 2; th = np.tanh(z)
        return math.log(float((ws * sh2 ** 2).sum())) - math.log(float((ws * th ** 2).sum()) / q)
    F = 1024; glin = math.exp(-2 * gamF(F)); nu = math.sqrt(3 / F); g = glin * math.exp(nu)
    Q, _ = chain_samples(F, g, 60000, 16, 21, 3000)
    m1 = Q.mean(); V = Q.var(); qg = np.linspace(max(Q.min(), 1e-6), Q.max(), 400); lg = np.array([Lam(v) for v in qg])
    T1 = F * float(np.interp(Q, qg, lg).mean()); x = nu * math.sqrt(F); two = x * x / 3 + (x / 3 - 7 * x ** 3 / 18) / math.sqrt(F)
    e1 = abs(m1 - (nu / 2 + 11 * nu * nu / 24)) * F ** 1.5; e2 = abs(F * V / nu / 0.25 - 1); e3 = abs(T1 - two)
    check("Prop [nextorder]: E q, Var q and F E Lambda on the chain (tanh, F = 1024, s = 1)",
          e1 <= 10 and e2 <= F ** -0.25 and e3 <= 3 * F ** -0.75,
          f"|dm1| F^1.5 = {e1:.2f} (<= 10); |F Var/nu/0.25 - 1| = {e2:.3f} (<= {F ** -0.25:.3f}); |F E Lambda - two-term| = {e3:.4f} (<= {3 * F ** -0.75:.4f})")
    out = []
    for xx in (8, 16, 32):
        nu = xx / F; g = glin * math.exp(nu); Q, R = chain_samples(F, g, 40000, 16, 31 + xx, 3000)
        out.append((xx, float((Q <= Q.mean() / 2).mean()), xx * float(R.mean())))
    mono = out[0][1] >= out[1][1] >= out[2][1]; bnd = all(o[2] <= 5 for o in out)
    check("Lemma L4: P(q <= m1/2) falls with x = F nu, and x E rho^2 stays bounded (F = 1024, x = 8, 16, 32)", mono and bnd,
          "; ".join(f"x={o[0]}: P={o[1]:.2e}, x E rho^2={o[2]:.2f}" for o in out))


def prop_diffusion():
    """Proposition 7(b) [prop:diffusion]: the product law Gamma(x, c) x cosh(eta)^(1 - 2x) solves the stationary Fokker-Planck equation of the
    layer diffusion when K = 2c (and not when K != 2c: the check has teeth), and E rho^2 = 1/(2x) under it."""
    c, x = 2.0, 1.3
    def resid(K, n):
        Y = np.linspace(-6, 2.5, n); E = np.linspace(-5, 5, n); hY, hE = Y[1] - Y[0], E[1] - E[0]
        YY, EE = np.meshgrid(Y, E, indexing="ij"); t = np.tanh(EE); p = np.exp(x * YY - c * np.exp(YY)) * np.cosh(EE) ** (1 - 2 * x)
        bY, bE = x - c * np.exp(YY), 0.5 * t * (1 - K * np.exp(YY))
        dY = lambda f: np.gradient(f, hY, axis=0); dE = lambda f: np.gradient(f, hE, axis=1)
        R = -dY(bY * p) - dE(bE * p) + dY(dY(p)) + dY(dE(t * p)) + 0.5 * dE(dE(p))
        s = (slice(n // 20, -(n // 20)), slice(n // 20, -(n // 20)))
        return float(np.abs(R[s]).max() / np.abs(dY(dY(p))[s]).max())
    r1, r2, r_bad = resid(2 * c, 201), resid(2 * c, 401), resid(1.5 * c, 401)
    check("Prop [diffusion] (b): the product law solves the stationary Fokker-Planck equation iff K = 2c (x = 1.3, c = 2). Pass: the "
          "grid residual is pure discretisation error (falls ~4x when the step halves) at K = 2c, and O(1) at K = 1.5c",
          3 <= r1 / r2 <= 5 and r2 < 1e-2 and r_bad > 0.05,
          f"residual {r1:.1e} -> {r2:.1e} (ratio {r1 / r2:.2f}) at K = 2c; {r_bad:.2f} at K = 1.5c")
    errs = []
    for xx in (0.7, 1.0, 2.5):
        num, _ = quad(lambda r: r * r * (1 - r * r) ** (xx - 1.5), -1, 1); den, _ = quad(lambda r: (1 - r * r) ** (xx - 1.5), -1, 1)
        errs.append(abs(num / den - 1 / (2 * xx)))
    check("Prop [diffusion] (b): E rho^2 = 1/(2x) under density (1 - rho^2)^(x - 3/2), x = 0.7, 1, 2.5", max(errs) < 1e-7, f"max error {max(errs):.1e}")


def prop_diffusion_generator():
    """Proposition 7(a) [prop:diffusion]: one-step conditional moments of the exact chain (tanh, F = 1024, x = 1), drifts with control variates.
    Pass: every coefficient within 4 SE + 20 (1 + Q^2)/F of its limit."""
    F, x, N = 1024, 1.0, 40000; c, K = 2.0, 4.0
    g = math.exp(x / F - 2 * gamF(F)); rt = math.sqrt(F); worst = []
    for Q, rho in ((0.5, 0.0), (1.0, 0.5), (2.0, 0.9)):
        X = RNG.standard_normal((N, F)); Ee = RNG.standard_normal((N, F)); q = Q / F
        zeta = rho * X + math.sqrt(1 - rho * rho) * Ee; z = math.sqrt(q) * X; ph, dp = np.tanh(z), 1 / np.cosh(z) ** 2
        A = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1)
        dY = np.log(g * A / F / q); dr = C / np.sqrt(A * B) - rho; dW = np.log(g * B / F)
        U = np.column_stack([np.ones(N), (X * Ee).sum(1) / rt, (X * X - 1).sum(1) / rt, (Ee * Ee - 1).sum(1) / rt,
                             (X ** 4 - 3).sum(1) / rt, (X ** 3 * Ee).sum(1) / rt, (X * X * Ee * Ee - 1).sum(1) / rt])
        tol = 20 * (1 + Q * Q) / F
        for v, pred in ((dY, x - c * Q), (dr, -0.5 * rho * (1 - rho * rho) * (1 + K * Q)), (dW, x - c * Q - K * Q * rho * rho)):
            beta, *_ = np.linalg.lstsq(U, v, rcond=None); se = F * (v - U @ beta).std() / math.sqrt(N)
            worst.append(abs(F * beta[0] - pred) / (4 * se + tol))
        for v, pred in ((F * dY.var(), 2.0), (F * dr.var(), (1 - rho * rho) ** 2), (F * np.cov(dY, dr)[0, 1], rho * (1 - rho * rho))):
            worst.append(abs(v - pred) / (4 * math.sqrt(2.0 / N) * max(pred, 0.05) + tol))
    check("Prop [diffusion] (a): drifts of Y, rho, log|w|^2 and the diffusion matrix on the exact chain (tanh, F = 1024, 3 states)",
          max(worst) <= 1, f"max |error| / (4 SE + 20(1 + Q^2)/F) = {max(worst):.2f}")


def lem_L3bsharp_and_layer():
    """Lemma L3b' [lem:L3bsharp] and Theorem 5(a) [thm:layerlimit], on the exact chain (tanh).
    L3b': F E[log(1-rho'^2) - log u] >= F(psi((F-1)/2) - psi(F/2)) + 4 Q rho^2 - 4(1 + Q + Q^2)/F - 4 SE, up to rho = 1 - 1e-8, and
    the Anderson gap F E[log(1-rho'^2) - log u~'] >= -4 SE.  Theorem 5(a): c_F(x) <= min(1, 2x) + 4(1 + x^2)/F + 3 SE (F = 64)."""
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import r5_corner as RCn, reduced_chain as RC
    F = 256; worst, gapw = -1e9, 1e9
    for i, (Q, rho) in enumerate(((0.25, 0.0), (1.0, 0.5), (1.0, 0.9), (4.0, 0.999), (1.0, 1 - 1e-8))):
        r = RCn.cell((F, Q, rho, 40000, 300 + i))
        worst = max(worst, (r["pred"] - 4 * (1 + Q + Q * Q) / F - 4 * r["se_chain"]) - r["chain"])
        gapw = min(gapw, r["gap"] + 4 * r["se_gap"] + 1e-4)  # the gap is exactly 0 at rho = 0; 1e-4 absorbs float rounding
    check("L3b' [L3bsharp]: sharp drift up to the corner on the chain (F = 256, 5 states incl. rho = 1 - 1e-8), and Anderson gap >= 0",
          worst <= 0 and gapw >= 0, f"max (bound - chain) = {worst:+.4f} (<= 0); min (gap + 4 SE + 1e-4) = {gapw:+.5f} (>= 0)")
    F = 64; out = []
    for x in (0.25, 2.0):
        mus = np.array([math.log(F / 2) - digamma(F / 2) + x / F])
        cs = [F * RC.true_exponent(F, "tanh", mus, 400 * F, 800 + k, 40 * F)[1][0] for k in range(4)]
        m, se = float(np.mean(cs)), float(np.std(cs, ddof=1) / 2)
        out.append((x, m, se, min(1, 2 * x) + 4 * (1 + x * x) / F + 3 * se))
    check("Theorem [layerlimit] (a): c_F(x) <= min(1, 2x) + 4(1 + x^2)/F (chain, F = 64, x = 0.25, 2)", all(o[1] <= o[3] for o in out),
          "; ".join(f"x={o[0]}: c_F = {o[1]:.3f} +- {o[2]:.3f} (<= {o[3]:.3f})" for o in out))


def lem_localize():
    """Lemma localize [lem:localize] (R = 2, tanh, F = 256): from states outside K' = [-3, 3] x [-4, 4] in (Y, eta), no one-step draw
    lands in K = [-2, 2]^2. States: the corner (eta = 4.5, 8, 20 at Q = 1 and Q = e^3), q = 0.5, and Q = e^{-3.5}. 20000 draws each; pass = 0 hits."""
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import reduced_chain as RC
    F, R, n = 256, 2.0, 20000; phi, dphi = RC.act_fns("tanh"); g = math.exp(1.0 / F - 2 * gamF(F)); hits = []
    states = [(Q, eta) for Q in (1.0, math.exp(3)) for eta in (4.5, 8.0, 20.0)] + [(0.5 * F, 0.0), (math.exp(-3.5), 0.0)]
    for Q, eta in states:
        rho = min(math.tanh(eta), 1 - 1e-15)
        r = RC.step(np.full(n, Q / F), np.full(n, rho), np.full(n, g), F, 0.0, RNG, phi, dphi)
        Y2 = np.log(F * r["q"]); e2 = np.arctanh(np.clip(r["rho"], -1 + 1e-16, 1 - 1e-16))
        hits.append(int(((np.abs(Y2) <= R) & (np.abs(e2) <= R)).sum()))
    check("Lemma localize: no one-step jump into K from outside K' (R = 2, F = 256, 8 states incl. the corner and q = 0.5)",
          sum(hits) == 0, f"hits per state: {hits}")


def prop_critical_floor():
    """Proposition [critical] Step 3 (the corner case, corrected after the items 15-16 review): from states with u = 1 - rho^2 < c_1 q^2 the
    injection alone gives 1 - rho'^2 >= c q^2, however deep the corner. Exact chain step, tanh, F = 256, q in {1/F, 8/F, 0.1, 0.5} x
    u/q^2 in {1e-2, 1e-4, 1e-8}, 20000 draws each. Pass = min over all draws of (1 - rho'^2)/q^2 >= 0.1 (threshold set after a probe that gave
    min 0.24; disclosed)."""
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import reduced_chain as RC
    F, n = 256, 20000; phi, dphi = RC.act_fns("tanh"); g = math.exp(0.5 / F - 2 * gamF(F)); mins = []
    for q in (1 / F, 8 / F, 0.1, 0.5):
        for uf in (1e-2, 1e-4, 1e-8):
            rho = math.sqrt(1 - uf * q * q)
            r = RC.step(np.full(n, q), np.full(n, rho), np.full(n, g), F, 0.0, RNG, phi, dphi)
            mins.append(float(((1 - r["rho"] ** 2) / q ** 2).min()))
    check("Prop [critical] Step 3: corner floor 1 - rho'^2 >= c q^2 from u < c_1 q^2 (exact chain, F = 256, 12 states, threshold set post hoc; confirmed on fresh seeds 2026-09-25)",
          min(mins) >= 0.1, f"min (1 - rho'^2)/q^2 over states: {min(mins):.3f} (per state {', '.join(f'{m:.2f}' for m in mins)})")


def prop_relu():
    """Proposition [relu], key step: for ReLU the conditional expected one-step log-gain E[log((1/F) sum_{a_i>0} (rho|a_i| + sigma b_i)^2)]
    (conditioned on K >= 1) is independent of the tangent direction rho up to O(F^{-2}), and equals the chi^2 value
    -log 2 - 5/(2F) + O(F^{-2}). Monte Carlo at F = 64 for rho in {0, 0.5, 0.9, 1}, 4e5 draws each (common random numbers).
    Pass: max_rho |F(m(rho) - m(0))| <= 8/F, and |F(m(0) + log 2) + P(F)| <= 0.05 with P(64) = 2.56696 the exact chi^2 value."""
    F, N = 64, 400000; rng = np.random.default_rng(20260926)
    a = rng.standard_normal((N, F)); b = rng.standard_normal((N, F)); act = a > 0; keep = act.any(1)
    ms = {}
    for rho in (0.0, 0.5, 0.9, 1.0):
        sig = math.sqrt(1 - rho * rho); Y = np.where(act, (rho * np.abs(a) + sig * b) ** 2, 0.0)
        ms[rho] = float(np.mean(np.log(Y.sum(1)[keep] / F)))
    dev = max(abs(F * (ms[r] - ms[0.0])) for r in ms); P = 2.56696
    check("Prop [relu]: the one-step ReLU log-gain is direction-independent to O(F^-2) and equals -log 2 - P(F)/F (F = 64)",
          dev <= 8 / F and abs(F * (ms[0.0] + math.log(2)) + P) <= 0.05,
          f"max_rho F|m(rho) - m(0)| = {dev:.4f} (<= {8/F:.3f}); F(m(0) + log 2) = {F*(ms[0.0]+math.log(2)):.4f} vs -{P}")


def prop_critical():
    """Proposition [critical] (x = 1/2): 1 - C/log F <= c_F(1/2) <= 1 + C/F. The proof's C is not explicit; this checks consistency with
    C = 3 on both sides at F = 64, 256 (the constant was chosen after the exploratory R6 run, theory/r6_monotone.py; disclosed)."""
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import reduced_chain as RC
    out = []
    for F in (64, 256):
        mus = np.array([math.log(F / 2) - digamma(F / 2) + 0.5 / F])
        cs = [F * RC.true_exponent(F, "tanh", mus, 800 * F, 1300 + k, 50 * F)[1][0] for k in range(6)]
        m = float(np.mean(cs)); out.append((F, m, (1 - m) * math.log(F), m <= 1 + 3 / F + 3 * float(np.std(cs, ddof=1)) / math.sqrt(6)))
    check("Prop [critical]: c_F(1/2) consistent with 1 - 3/log F <= c_F <= 1 + 3/F (chain, F = 64, 256; C chosen post hoc, disclosed; confirmed on fresh seeds 2026-09-25)",
          all(o[2] <= 3 and o[3] for o in out), "; ".join(f"F={o[0]}: c_F(1/2) = {o[1]:.3f}, (1 - c) log F = {o[2]:.2f}" for o in out))


def full_checks():
    F = 256; glin = math.exp(-2 * gamF(F)); burn = int(60 * math.sqrt(F))
    res = {}
    for s in (0.6, 1.4):
        g = glin * math.exp(s * math.sqrt(3 / F)); two_chi, _ = chain_run(F, g, 12000, 16, 7 + int(10 * s), burn)
        res[s] = (F * two_chi.mean(), F * two_chi.std(ddof=1) / 4)
    ok = res[0.6][0] + 3 * res[0.6][1] < 0 < res[1.4][0] - 3 * res[1.4][1]
    check("Thm 3: 2F chi changes sign inside nu sqrt(F/3) in (0.6, 1.4) at F = 256 (chain crossing reported at 1.04)", ok,
          f"2F chi = {res[0.6][0]:+.2f} +/- {res[0.6][1]:.2f} at 0.6, {res[1.4][0]:+.2f} +/- {res[1.4][1]:.2f} at 1.4 "
          f"(leading order -0.64, +0.96)")
    F = 1024; glin = math.exp(-2 * gamF(F)); g = glin * math.exp(math.sqrt(3 / F))
    _, cost = chain_run(F, g, 20000, 8, 11, int(60 * math.sqrt(F))); v = F * cost; se = v.std(ddof=1) / math.sqrt(v.size)
    check("Prop [cost]: F E_pi[q K(q) rho^2] at the crossing, F = 1024 (paper: 0.835, tending to 1)", abs(v.mean() - 0.835) < max(4 * se, 0.05),
          f"{v.mean():.3f} +/- {se:.3f}")
    nu = 0.5 * math.sqrt(3 / F); g = glin * math.exp(nu)
    _, cost = chain_run(F, g, 12000, 8, 13, int(60 * math.sqrt(F))); v = F * cost; se = v.std(ddof=1) / math.sqrt(v.size)
    check("Prop [consequence]: F E_pi[q K rho^2] = O(1) inside the band, at most the stated chain maximum 1.05 (nu sqrt(F/3) = 0.5, F = 1024)",
          v.mean() - 3 * se <= 1.05, f"{v.mean():.3f} +/- {se:.3f}")


def lem_L1_corner():
    """L1(d) and Prop [bias] step (2): no atom at rho' = +-1, and the sigma_b > 0 ceiling on rho'^2 (added after the R-g review)."""
    from scipy.special import erf as _erf
    acts = {"tanh": (np.tanh, lambda y: 1 / np.cosh(y) ** 2),
            "erf": (lambda y: _erf(math.sqrt(math.pi) * y / 2), lambda y: np.exp(-math.pi * y * y / 4)),
            "arctan": (np.arctan, lambda y: 1 / (1 + y * y)),
            "softsign": (lambda y: y / (1 + np.abs(y)), lambda y: 1 / (1 + np.abs(y)) ** 2)}
    y = np.linspace(1e-3, 8.0, 20001); worst = -np.inf
    for f, df in acts.values():
        h = y * df(y) / f(y); worst = max(worst, float(np.diff(h).max()))
    check("L1(d): h(y) = y phi'(y)/phi(y) strictly decreasing on (0, 8] (so its level sets are null) for 4 activations",
          worst < 0, f"max increment {worst:.2e}")
    rng = np.random.default_rng(5); F, g, sb = 32, 1.5, 0.3; ceil = 1.0 / (1.0 + sb * sb / g); mx = 0.0
    for q in (sb * sb, 0.2, 1.0, g + sb * sb):
        for rho in (-1.0, -0.5, 0.0, 0.9, 1.0):
            x = rng.standard_normal((4000, F)); e = rng.standard_normal((4000, F)); z = math.sqrt(q) * x
            zeta = rho * x + math.sqrt(max(1 - rho * rho, 0.0)) * e; ph = np.tanh(z); dp = 1 / np.cosh(z) ** 2
            A = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1)
            mx = max(mx, float((C * C / (B * (A + F * sb * sb / g))).max()))
    check("Prop [bias] (2): rho'^2 <= sup phi^2 / (sup phi^2 + sigma_b^2/g) < 1 after any step (tanh, sigma_b = 0.3, incl. rho = +-1)",
          mx <= ceil, f"max rho'^2 = {mx:.4f} vs ceiling {ceil:.4f}")

    def step(q, rho, n, F, g, sb):
        x = rng.standard_normal((n, F)); e = rng.standard_normal((n, F)); z = np.sqrt(q)[:, None] * x
        zeta = rho[:, None] * x + np.sqrt(np.clip(1 - rho * rho, 0, 1))[:, None] * e
        ph = np.tanh(z); dp = 1 / np.cosh(z) ** 2
        A = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1)
        return g * A / F + sb * sb, C / np.sqrt(B * (A + F * sb * sb / g))
    F, g, n = 16, 1.2, 20000; sgn, lo2, lo1 = 1.0, np.inf, np.inf
    for q0 in (0.02, 0.3, 1.1):
        for r0 in (-1.0, 1.0):
            q1, r1 = step(np.full(n, q0), np.full(n, r0), n, F, g, 0.0)
            sgn = min(sgn, float((np.sign(r1) == np.sign(r0)).mean())); lo2 = min(lo2, float((np.abs(r1) <= 0.999).mean()))
        for r0 in (-0.5, 0.0, 0.5):
            q1, r1 = step(np.full(n, q0), np.full(n, r0), n, F, g, 0.0)
            lo1 = min(lo1, float(((q1 > 0.01) & (q1 < 1.2) & (np.abs(r1) < 0.7)).mean()))
    check("L1(b): one step from rho = +-1 keeps the sign of rho (why one step cannot suffice; tanh, F = 16)", sgn == 1.0,
          f"fraction with sign(rho') = sign(rho): {sgn:.4f}")
    check("L1(b) step 2: from rho = +-1, P(|rho'| <= 1 - eta) > 0 (eta = 1e-3), all starts q in {0.02, 0.3, 1.1}; "
          "pass = clearly resolved above 0 (> 0.01, i.e. >= 200 of 20000 draws)", lo2 > 0.01,
          f"min probability {lo2:.3f}")
    check("L1(b) step 1 at moderate eta (|rho| <= 1/2): one step puts mass on a fixed rectangle, all starts "
          "(the constant c(eta) of the proof shrinks fast as eta -> 0 and is not testable by sampling)", lo1 > 0.01,
          f"min P(s, [0.01, 1.2] x [-0.7, 0.7]) = {lo1:.3f}")
    q1, r1 = step(np.full(n, 0.5), np.full(n, 1.0), n, F, g, 0.3)
    gap = float((r1 * r1 - (1 - 0.09 / q1)).max())
    check("Prop [bias] (2): reachable set rho'^2 < 1 - sigma_b^2/q' (exact, tanh, sigma_b = 0.3, from rho = 1)", gap < 0, f"max excess {gap:.2e}")

if __name__ == "__main__":
    t0 = time.time()
    for f in (thm_exactlin, thm_identity, lem_L1_corner, lem_L3a, lem_L3b_steps, lem_L3c, prop_bound_and_finite, prop_tradeoff, thm_regular, prop_bias, prop_diffusion, prop_relu):
        f()
    if "--full" in sys.argv:
        full_checks(); prop_bias_chain(); nextorder_and_L4(); prop_diffusion_generator(); lem_L3bsharp_and_layer(); lem_localize(); prop_critical(); prop_critical_floor()
    nf = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - nf}/{len(RESULTS)} passed in {time.time() - t0:.0f} s" + ("" if nf == 0 else f"; {nf} FAILED"))
    sys.exit(1 if nf else 0)
