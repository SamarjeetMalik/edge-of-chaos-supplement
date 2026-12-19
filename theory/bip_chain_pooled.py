#!/usr/bin/env python3
"""Post hoc (2026-09-24): the bipartite exact-chain C_q, pooled.

The paper's bipartite chain displacements (1.67, 0.92, 0.42% at F = 256, 512, 1024; 0.22% at 2048) average per-seed first
sign changes over 8 seeds (reduced_chain.true_mode --bip). The E-f audit showed that estimator is biased low on flat fields,
and the bipartite field is flat (Theorem 3(i): 2F chi = F nu^2/3 + o(1) across the window). This reruns the same chain with
the same grid, L and burn-in: the first 8 seeds are true_mode's, so the per-seed statistic reproduces the stored values, and
24 more give 32. Reports both the per-seed mean (as printed) and the pooled crossing (mean field first) with a bootstrap
over seeds.
Usage: python theory/bip_chain_pooled.py [--procs 32]  -> theory_out/bip_chain_pooled.json
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import reduced_chain as RC
import finite_width as FWL

FS = (256, 512, 1024, 2048)
SEEDS = list(RC.SEEDS[:8]) + [5000 + k for k in range(24)]


def grid(F):
    kp = RC.kappa(2); pred = 1.0 / F + 1.0 / math.sqrt(kp * F)
    return 1.0 / F + (pred - 1.0 / F) * np.linspace(0.02, 1.0, 16)


def job(a):
    F, seed = a
    L = int(min(4e5, max(2e4, 60 * F))); burn = int(40 * math.sqrt(F) + 2000)
    return RC.true_exponent(F, "tanh", grid(F), L, seed, burn, bip=True)[0]


def disp(mu, F):
    return 100 * (math.sqrt(math.exp(mu) - 0.25) / FWL.ray_boundary(F) - 1)


def main(procs):
    with Pool(procs) as P:
        res = P.map(job, [(F, s) for F in FS for s in SEEDS])
    out = {}; rng = np.random.default_rng(0)
    for i, F in enumerate(FS):
        Y = np.array(res[i * len(SEEDS):(i + 1) * len(SEEDS)]); mus = grid(F)
        per8 = [disp(RC.first_cross_interp(mus, y), F) for y in Y[:8]]
        pooled = disp(RC.first_cross_interp(mus, Y.mean(0)), F)
        bs = [RC.first_cross_interp(mus, Y[rng.integers(0, len(Y), len(Y))].mean(0)) for _ in range(2000)]
        bs = np.array([disp(b, F) for b in bs if np.isfinite(b)])
        multi = int(sum((np.diff(np.sign(y)) != 0).sum() > 1 for y in Y))
        out[F] = dict(per_seed_mean_8=float(np.nanmean(per8)), pooled=pooled, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      seeds_multi_cross=multi, n=len(Y), curve=Y.mean(0).tolist(), curve_se=(Y.std(0, ddof=1) / math.sqrt(len(Y))).tolist())
        print(f"F={F:5d}: per-seed first-crossing mean (8 seeds, as printed) {out[F]['per_seed_mean_8']:.3f}%   pooled (32) {pooled:.3f}% "
              f"[{out[F]['ci'][0]:.3f}, {out[F]['ci'][1]:.3f}]   seeds with >1 sign change {multi}/{len(Y)}", flush=True)
    x = np.log(FS); print("slope, pooled:", float(np.polyfit(x, np.log([out[F]["pooled"] for F in FS]), 1)[0]),
                          " per-seed:", float(np.polyfit(x, np.log([out[F]["per_seed_mean_8"] for F in FS]), 1)[0]))
    json.dump(out, open(os.path.join(ROOT, "theory_out", "bip_chain_pooled.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 32)
