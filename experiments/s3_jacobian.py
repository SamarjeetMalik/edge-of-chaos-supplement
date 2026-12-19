#!/usr/bin/env python3
"""S3 (exploratory Stage A, not registered; to be registered only if the exploratory curve shows the effect,
PLAN_2028_SCORE_v2.md).

Does the depth-L input-output Jacobian of a random tanh MLP at initialization change character at x = F nu = 1/2,
where Theorem 5 / Proposition 8 put the switch between rho^2 -> 1 (x < 1/2) and E rho^2 = 1/(2x) (x > 1/2)?

Per (F, x, seed): a forward burn-in of 50F layers from a random input, then L = 2F further layers during which we
propagate
  (a) one random tangent v (mean rho^2 = cos^2(v, h) over the L layers),
  (b) the full Jacobian M = prod D_l W_l (F x F, renormalized each layer), recording at l in {F/4, F/2, F, 2F} the
      stable rank ||M||_F^2 / ||M||_2^2 and cos^2 between the top left singular vector of M and the state h.

Usage: python experiments/s3_jacobian.py [--procs 180]; output theory_out/s3_jacobian.json
"""
import json, math, os, sys
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FS, XS, SEEDS, SEED0 = (64, 256), (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0), 16, 910000


def run(a):
    F, x, seed = a
    rng = np.random.default_rng(seed)
    g = math.exp(x / F - (digamma(F / 2) - math.log(F / 2)))
    sd = math.sqrt(g / F)
    h = rng.standard_normal(F)
    for _ in range(50 * F):
        h = np.tanh(sd * rng.standard_normal((F, F)) @ h)
    v = rng.standard_normal(F); M = np.eye(F); L = 2 * F; marks = {F // 4, F // 2, F, 2 * F}; rho2 = []; rec = {}
    for l in range(1, L + 1):
        W = sd * rng.standard_normal((F, F)); z = W @ h; d = 1 - np.tanh(z) ** 2
        h = np.tanh(z); v = d * (W @ v); v /= np.linalg.norm(v); M = d[:, None] * (W @ M); M /= np.linalg.norm(M)
        rho2.append(float((v @ h) ** 2 / (h @ h)))
        if l in marks:
            U, S, _ = np.linalg.svd(M)
            rec[l] = dict(srank=float((S ** 2).sum() / S[0] ** 2), top_align=float((U[:, 0] @ h) ** 2 / (h @ h)))
    return dict(F=F, x=x, seed=seed, rho2=float(np.mean(rho2)), q=float(h @ h / F), rec={str(k): v for k, v in rec.items()})


if __name__ == "__main__":
    from multiprocessing import get_context
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    tasks = [(F, x, SEED0 + 1000 * FS.index(F) + 50 * i + k) for F in FS for i, x in enumerate(XS) for k in range(SEEDS)]
    with get_context("fork").Pool(procs) as P:
        R = P.map(run, tasks, chunksize=1)
    json.dump(R, open(os.path.join(ROOT, "theory_out", "s3_jacobian.json"), "w"), indent=1)
    for F in FS:
        print(f"--- F = {F}  (theory: E rho^2 -> 1 for x < 1/2, 1/(2x) for x > 1/2)")
        for x in XS:
            rs = [r for r in R if r["F"] == F and r["x"] == x]
            r2 = np.array([r["rho2"] for r in rs])
            line = f"x={x:4.1f}: rho2 {r2.mean():.3f}+-{r2.std(ddof=1)/4:.3f} (th {min(1, 1/(2*x)):.3f}) Fq {F*np.mean([r['q'] for r in rs]):.3f} |"
            for l in (F // 4, F // 2, F, 2 * F):
                sr = np.array([r["rec"][str(l)]["srank"] for r in rs]); ta = np.array([r["rec"][str(l)]["top_align"] for r in rs])
                line += f" l={l}: srank {sr.mean():6.2f} align {ta.mean():.3f} |"
            print(line, flush=True)
