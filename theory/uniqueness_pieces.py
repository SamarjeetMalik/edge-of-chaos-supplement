#!/usr/bin/env python3
"""Numerical look at the two pieces of the uniqueness proof (written 2026-11-14, before any run of this script).  NOT a proof and not a
registered prediction; it is reported whatever it shows.

The uniqueness proof (Appendix C.9) splits the field exactly as G_F(s) = Q_F(s) - c_rho(s) (Lemma U2) and proves
  Theorem U11:  the q-part Q_F increases:  Q_F(s') - Q_F(s) >= (2s/3 - C F^{-1/8}) (s' - s),
  Theorem U18:  the alignment cost is nearly constant:  |c_rho(s') - c_rho(s)| <= C F^{-1/4} (s' - s),
for s0 <= s < s' <= s1 and F >= F1, with constants that are not explicit.  This script estimates both pieces on the exact (q, rho) chain
(sigma_b = 0, tanh) at F = 64 ... 4096 and asks whether the two scaled quantities that the theorems bound stay bounded as F grows.

Estimators (same chain as theory/verify_proofs.py::chain_run, common random numbers across the gain grid):
  with a = mean log(B / sum zeta^2) and a0 = the same with an independent zeta0 in place of the aligned zeta (so rho = 0),
  and E log(sum zeta^2 / F) = 2 gamma_F as control variate,
    G_F   = F * 2 chi        = F (log g + 2 gamma_F + a)
    Q_F   = F pi_g(h0 - d)   = F (log g + 2 gamma_F + a0)        (pi_g(d) = -log g, Lemma U2)
    c_rho = F pi_g(h0 - h)   = F (a0 - a)
  so that G_F = Q_F - c_rho holds exactly for the estimates.

Grid s = nu sqrt(F) in [0.4, 2.4], step 0.1 (21 points).  At every grid point the slope of each piece is the least-squares slope over five
consecutive points (window 0.4); its standard error is taken over chains.  What is reported, fixed here before running, for each F:
  (1) D_Q(F)   = max over window centres s in [0.6, 2.2] of (2s/3 - slope of Q_F); and D_Q F^{1/8};
  (2) A_c(F)   = max over the same centres of |slope of c_rho|; and A_c F^{1/4};
  (3) min over centres of the slope of G_F, and the number of the 20 grid increments of G_F that are positive.
Reading: the theorems are "consistent with the numbers" if D_Q F^{1/8} and A_c F^{1/4} do not grow with F over 64..4096 (they may fall: the
bounds are upper bounds), and the slope of G_F stays positive.  Growth with F, or a negative slope of G_F, is reported as such.

  python theory/uniqueness_pieces.py F        one width; writes theory_out/uniqueness_pieces_F{F}.json
  python theory/uniqueness_pieces.py --merge  collects the widths into theory_out/uniqueness_pieces.json and prints the summary
"""
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from verify_proofs import moments, gamF

S_GRID = np.round(np.arange(0.4, 2.4001, 0.1), 2)
CFG = {64: (8000, 64), 128: (8000, 64), 256: (12000, 64), 512: (12000, 64), 1024: (16000, 64), 2048: (14000, 48), 4096: (12000, 32)}   # steps, chains
SEED = 2031
OUT = os.path.join(os.path.dirname(__file__), "..", "theory_out")


def chain_pieces(F, g, steps, S, seed, burn):
    """Per-chain estimates of (G_F, Q_F, c_rho) at gain g on the exact chain."""
    rng = np.random.default_rng(seed); q = np.full(S, 1 / math.sqrt(F)); rho = np.zeros(S)
    a = np.zeros(S); a0 = np.zeros(S); n = 0
    for l in range(steps + burn):
        x = rng.standard_normal((S, F)); e = rng.standard_normal((S, F)); z0 = rng.standard_normal((S, F))      # z0: independent zeta for rho = 0
        zeta = rho[:, None] * x + np.sqrt(np.clip(1 - rho * rho, 0, 1))[:, None] * e; z = np.sqrt(q)[:, None] * x
        ph = np.tanh(z); dp = 1 / np.cosh(z) ** 2
        A_ = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1); B0 = (dp * dp * z0 * z0).sum(1)
        if l >= burn:
            a += np.log(B / (zeta * zeta).sum(1)); a0 += np.log(B0 / (z0 * z0).sum(1)); n += 1
        q = g * A_ / F; rho = np.clip(C / np.sqrt(B * A_), -1, 1)
    a /= n; a0 /= n; lg = math.log(g) + 2 * gamF(F)
    return F * (lg + a), F * (lg + a0), F * (a0 - a)


def run(F):
    steps, S = CFG[F]; glin = math.exp(-2 * gamF(F)); burn = int(60 * math.sqrt(F)); G, Q, Cr = [], [], []
    for s in S_GRID:
        g_, q_, c_ = chain_pieces(F, glin * math.exp(s / math.sqrt(F)), steps, S, SEED, burn)
        G.append(g_); Q.append(q_); Cr.append(c_)
        print(f"F={F:5d} s={s:4.2f}  G {g_.mean():+.4f}  Q {q_.mean():+.4f}  c_rho {c_.mean():+.4f}", flush=True)
    json.dump(dict(F=F, steps=steps, chains=S, seed=SEED, s=[float(x) for x in S_GRID], G=np.array(G).tolist(), Q=np.array(Q).tolist(), c=np.array(Cr).tolist()),
              open(os.path.join(OUT, f"uniqueness_pieces_F{F}.json"), "w"))


def window_slopes(s, V, w=2):
    """Least-squares slope over 2w+1 consecutive grid points, per chain: returns centres and array (centres, chains)."""
    cs, sl = [], []
    for k in range(w, len(s) - w):
        t = s[k - w:k + w + 1] - s[k - w:k + w + 1].mean(); y = V[k - w:k + w + 1]
        sl.append((t[:, None] * y).sum(0) / (t * t).sum()); cs.append(s[k])
    return np.array(cs), np.array(sl)


def summarize(d):
    F = d["F"]; s = np.array(d["s"]); G, Q, C = (np.array(d[k]) for k in ("G", "Q", "c")); S = G.shape[1]
    cs, sG = window_slopes(s, G); _, sQ = window_slopes(s, Q); _, sC = window_slopes(s, C)
    use = (cs >= 0.6 - 1e-9) & (cs <= 2.2 + 1e-9)
    dQ = (2 * cs[:, None] / 3 - sQ).mean(1)[use]; aC = np.abs(sC.mean(1))[use]; gmin = sG.mean(1)[use]
    dG = np.diff(G.mean(1)); se = lambda X: X.std(1, ddof=1) / math.sqrt(S)
    return dict(F=F, chains=S, steps=d["steps"], D_Q=float(dQ.max()), D_Q_F18=float(dQ.max() * F ** 0.125), A_c=float(aC.max()), A_c_F14=float(aC.max() * F ** 0.25),
                min_slope_G=float(gmin.min()), positive_increments_G=int((dG > 0).sum()), increments=len(dG),
                se_slope_Q_median=float(np.median(se(sQ))), se_slope_c_median=float(np.median(se(sC))),
                curve=[[float(c), float(a), float(b), float(e)] for c, a, b, e in zip(cs, sG.mean(1), sQ.mean(1), sC.mean(1))])


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        R = [summarize(json.load(open(p))) for p in sorted(glob.glob(os.path.join(OUT, "uniqueness_pieces_F*.json")), key=lambda p: int(p.split("_F")[-1][:-5]))]
        print(f"{'F':>5}  {'D_Q':>8} {'D_Q F^1/8':>10}   {'A_c':>8} {'A_c F^1/4':>10}   {'min slope G':>11}  {'G incr > 0':>10}   se(slope Q), se(slope c)")
        for r in R:
            print(f"{r['F']:5d}  {r['D_Q']:+8.4f} {r['D_Q_F18']:10.4f}   {r['A_c']:8.4f} {r['A_c_F14']:10.4f}   {r['min_slope_G']:+11.4f}  {r['positive_increments_G']:>4d}/{r['increments']:<4d}   "
                  f"{r['se_slope_Q_median']:.4f}, {r['se_slope_c_median']:.4f}")
        json.dump(dict(note="numerical look at the two pieces of the uniqueness proof; not a proof; reported whatever it shows", results=R),
                  open(os.path.join(OUT, "uniqueness_pieces.json"), "w"), indent=1)
    else:
        run(int(sys.argv[1]))
