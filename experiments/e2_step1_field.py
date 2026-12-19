#!/usr/bin/env python3
"""E2 step 1 (exploratory): location of the zero set of the chi* field in the box-counting appendix's setting.

Graph 'close' (mu_max = 4.478), F = 6, L = 160, sigma_b = 0, the paper's estimator
(log_paper/bias_gated_fractality.tangent_growth_grid). Sweeps g along the graph-active ray sigma_n = 1/(2 mu)
(so g = sigma_s^2 + 1/4) and reports the averaged chi field with its SE. Reference loci: C_lin (g = 1, the
appendix's analytic target) and C_lin(F) (g = g_lin(6) = e^{-2 gamma_F}, Theorem 1).

Output: theory_out/e2_step1_field.json
"""
import os, sys, json, math, numpy as np
from scipy.special import digamma
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "log_paper"))
import linear_boundary as lb
from bias_gated_fractality import tangent_growth_grid

pairs = lb.load_repo_pairs(); label, (A, _a, _b) = next(iter(pairs.items())); mu = lb.mu_max(A)
F, L = 6, 160
glin = math.exp(-(digamma(F / 2) - math.log(F / 2)))
gs = np.concatenate([np.linspace(0.80, 1.40, 25), np.linspace(1.45, 3.0, 12)])
ss = np.sqrt(gs - 0.25); sn = np.array([1 / (2 * mu)])
reals = np.array([tangent_growth_grid(A, ss, sn, 0.0, L, F, seed=s)[:, 0] for s in range(64)])   # 64 realizations
m = reals.mean(0); se = reals.std(0, ddof=1) / math.sqrt(len(reals))
print(f"graph={label} mu={mu:.3f} F={F} L={L}  C_lin: g=1   C_lin(F): g={glin:.4f}   64 realizations")
for g, a, b in zip(gs, m, se):
    tag = "  <- C_lin" if abs(g - 1) < 0.013 else ("  <- C_lin(F)" if abs(g - glin) < 0.013 else "")
    print(f"  g={g:.3f}  chi={a:+.5f} +/- {b:.5f}  {'POS' if a - 2 * b > 0 else 'neg' if a + 2 * b < 0 else ' ~0'}{tag}")
json.dump(dict(label=label, mu=mu, F=F, L=L, glin=glin, g=gs.tolist(), chi=m.tolist(), se=se.tolist()),
          open(os.path.join(ROOT, "theory_out", "e2_step1_field.json"), "w"), indent=1)
