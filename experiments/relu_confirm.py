#!/usr/bin/env python3
"""Registered confirmation of the ReLU edge shift (pre-registration: experiments/PREREG_relu_confirm.md).
Held-out widths F = 24 and F = 1024 (the exploratory run used 8, 16, ..., 512). Same estimator as experiments/relu_edge.py:
log g_x = -2chi(1) exactly by homogeneity; 2chi(1) = time average of log(||D W v||^2/||v||^2), W_ij ~ N(0, 1/F), sigma_b = 0, state and
tangent renormalized each layer. Fresh seeds.
Arms: F = 24: 16 seeds x 400000 layers; F = 1024: 180 seeds x 20000 layers; burn-in 2000 layers each.
Usage: python experiments/relu_confirm.py run [--procs 180] | analyze"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ARMS = {24: (16, 400000), 1024: (180, 20000)}
PRED = {24: 2.69609, 1024: 2.50400}      # exact fixed-direction values, computed and committed before the run
SEED0 = 5550000
OUT = os.path.join(ROOT, "theory_out", "relu_confirm.json")


def one(a):
    F, seed, L = a
    rng = np.random.default_rng(seed); burn = 2000
    h = rng.standard_normal(F); v = rng.standard_normal(F); acc = 0.0; n = 0
    for l in range(burn + L):
        W = rng.standard_normal((F, F)) / math.sqrt(F)
        z = W @ h; d = z > 0
        if not d.any():
            continue
        h = np.where(d, z, 0.0); h /= np.linalg.norm(h)
        v2 = np.where(d, W @ v, 0.0); n2 = v2 @ v2
        if l >= burn:
            acc += math.log(n2); n += 1
        v = v2 / math.sqrt(n2)
    return F, seed, acc / n


def run(procs):
    from multiprocessing import get_context
    tasks = [(F, SEED0 + 10000 * i + k, L) for i, (F, (S, L)) in enumerate(ARMS.items()) for k in range(S)]
    tasks.sort(key=lambda t: -t[0])
    with get_context("fork").Pool(procs) as P:
        R = P.map(one, tasks, chunksize=1)
    json.dump([list(r) for r in R], open(OUT, "w"))
    print("stored", len(R), "runs")


def analyze():
    """Registered rule: per width, 95% CI of F(log g_x - log 2) (mean over seeds +- 1.96 SE).
    SUPPORTED if both CIs lie within +-3% of PRED; REFUTED if either CI lies entirely outside +-6% of PRED; otherwise INCONCLUSIVE."""
    R = json.load(open(OUT)); res = {}; ok = []; bad = []
    for F in ARMS:
        c = np.array([r[2] for r in R if r[0] == F]); m = F * (-c.mean() - math.log(2)); se = F * c.std(ddof=1) / math.sqrt(len(c))
        lo, hi = m - 1.96 * se, m + 1.96 * se; p = PRED[F]
        ok.append(lo >= 0.97 * p and hi <= 1.03 * p); bad.append(hi < 0.94 * p or lo > 1.06 * p)
        res[F] = dict(measured=m, se=se, ci=[lo, hi], predicted=p, rel_err=(m - p) / p)
        print(f"F={F:5d}: F(log g_x - log 2) = {m:.4f} +- {se:.4f}  CI [{lo:.4f}, {hi:.4f}]  predicted {p:.4f}  rel.err {100*(m-p)/p:+.2f}%")
    V = "SUPPORTED" if all(ok) else ("REFUTED" if any(bad) else "INCONCLUSIVE")
    print("verdict", V); res["verdict"] = V
    json.dump(res, open(os.path.join(ROOT, "theory_out", "relu_confirm_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    run(procs) if mode == "run" else analyze()
