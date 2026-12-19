#!/usr/bin/env python3
"""Registered power follow-up of the ReLU check at F = 1024 (pre-registration: experiments/PREREG_relu_power.md).
Identical estimator and rule to experiments/relu_confirm.py; only the sample size and the seeds change: 200 fresh seeds x 63000 layers
(3.5x the first run's 3.6M layers). Usage: python experiments/relu_power.py run [--procs 200] | analyze"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import relu_confirm as RC
F, SEEDS, L, SEED0 = 1024, 200, 63000, 6660000
PRED = 2.50400
OUT = os.path.join(ROOT, "theory_out", "relu_power.json")


def run(procs):
    from multiprocessing import get_context
    with get_context("fork").Pool(procs) as P:
        R = P.map(RC.one, [(F, SEED0 + k, L) for k in range(SEEDS)], chunksize=1)
    json.dump([list(r) for r in R], open(OUT, "w")); print("stored", len(R), "runs")


def analyze():
    R = json.load(open(OUT)); c = np.array([r[2] for r in R])
    m = F * (-c.mean() - math.log(2)); se = F * c.std(ddof=1) / math.sqrt(len(c)); lo, hi = m - 1.96 * se, m + 1.96 * se
    V = "SUPPORTED" if (lo >= 0.97 * PRED and hi <= 1.03 * PRED) else ("REFUTED" if (hi < 0.94 * PRED or lo > 1.06 * PRED) else "INCONCLUSIVE")
    print(f"F={F}: F(log g_x - log 2) = {m:.4f} +- {se:.4f}  CI [{lo:.4f}, {hi:.4f}]  predicted {PRED:.4f}  rel.err {100*(m-PRED)/PRED:+.2f}%  "
          f"CI rel [{100*(lo-PRED)/PRED:+.2f}%, {100*(hi-PRED)/PRED:+.2f}%]\nverdict {V}")
    json.dump(dict(measured=m, se=se, ci=[lo, hi], predicted=PRED, verdict=V), open(os.path.join(ROOT, "theory_out", "relu_power_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    run(procs) if mode == "run" else analyze()
