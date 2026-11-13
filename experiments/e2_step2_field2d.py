#!/usr/bin/env python3
"""E2 step 2 (EXPLORATORY, 2026-09-19): what does the box-counting appendix's S = 1024 level set consist of?
Averaged chi field over the appendix's exact window (graph 'close', F = 6, L = 160, 96 x 96, sigma_s in
[0.02, 1.8], sigma_n in [0, 1.6/mu]), 1024 realizations with a per-cell SE. The level set is extracted with the
appendix's own sign_boundary and box_count_dimension. Each boundary pixel is then classified: RESOLVED if some
4-neighbour has the opposite sign with both cells more than 2 SE from zero, otherwise UNRESOLVED (noise in a
near-zero band). Pixels are also located by g = sigma_s^2 + mu^2 sigma_n^2 against C_lin (g = 1) and
C_lin(F) (g = g_lin(6))."""
import os, sys, json, math, numpy as np
from scipy.special import digamma
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "log_paper"))
import linear_boundary as lb
from bias_gated_fractality import tangent_growth_grid
from fractal_frontier import box_count_dimension, sign_boundary

pairs = lb.load_repo_pairs(); label, (A, _a, _b) = next(iter(pairs.items())); mu = lb.mu_max(A)
ss = np.linspace(0.02, 1.8, 96); sn = np.linspace(0.0, 1.6 / mu, 96)
F, L, S = 6, 160, 1024
n = 0; mean = np.zeros((96, 96)); m2 = np.zeros((96, 96))
for r in range(S):
    f = tangent_growth_grid(A, ss, sn, 0.0, L, F, seed=10_000 + r)
    n += 1; d = f - mean; mean += d / n; m2 += d * (f - mean)
se = np.sqrt(m2 / (n - 1) / n)
np.savez(os.path.join(ROOT, "theory_out", "e2_step2_field2d.npz"), mean=mean, se=se, ss=ss, sn=sn)

glin = math.exp(-(digamma(F / 2) - math.log(F / 2)))
SS, SN = np.meshgrid(ss, sn, indexing="ij"); G = SS ** 2 + mu ** 2 * SN ** 2
bd = sign_boundary(mean)
D = box_count_dimension(bd)
res = []
pos = mean > 0; strong = np.abs(mean) > 2 * se
for i, j in zip(*np.nonzero(bd)):
    ok = False
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = i + di, j + dj
        if 0 <= a < 96 and 0 <= b < 96 and pos[a, b] != pos[i, j] and strong[a, b] and strong[i, j]:
            ok = True
    res.append((ok, G[i, j]))
res = np.array(res, dtype=float) if res else np.zeros((0, 2))
nres = int(res[:, 0].sum()) if len(res) else 0
print(f"graph={label} mu={mu:.3f} F={F} L={L} S={S}")
print(f"field: max chi {mean.max():+.4f} at g={G.flat[mean.argmax()]:.3f}; cells with chi > 2SE: {int((mean > 2 * se).sum())} of {mean.size}")
print(f"level set at S={S}: {int(bd.sum())} px, D = {D if not isinstance(D, tuple) else D[0]}  (appendix reported 92 px, D = 1.167)")
print(f"  resolved sign changes: {nres} px   unresolved (noise near zero): {len(res) - nres} px")
if len(res):
    for name, lo, hi in (("near C_lin (0.9<g<1.1)", 0.9, 1.1), (f"near C_lin(F) ({glin-0.1:.2f}<g<{glin+0.1:.2f})", glin - 0.1, glin + 0.1),
                         ("g > 2", 2.0, 99)):
        sel = (res[:, 1] > lo) & (res[:, 1] < hi)
        print(f"  {name:32s}: {int(sel.sum())} px, of which resolved {int(res[sel, 0].sum())}")
    print(f"  g range of boundary px: {res[:, 1].min():.2f} .. {res[:, 1].max():.2f}")
json.dump(dict(px=int(bd.sum()), D=(D if not isinstance(D, tuple) else D[0]), resolved=nres,
               unresolved=int(len(res) - nres), max_chi=float(mean.max()),
               n_pos_2se=int((mean > 2 * se).sum()), glin=glin, mu=mu),
          open(os.path.join(ROOT, "theory_out", "e2_step2_summary.json"), "w"), indent=1, default=float)
