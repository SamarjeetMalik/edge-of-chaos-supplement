#!/usr/bin/env python3
"""E2-box, pre-registered in experiments/PREREG_e2_boxcount.md. Two windows, nested budgets, the appendix's own pipeline."""
import os, sys, json, math, numpy as np
from multiprocessing import Pool
from functools import partial
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "log_paper"))
import linear_boundary as lb
from bias_gated_fractality import tangent_growth_grid
from fractal_frontier import box_count_dimension, sign_boundary

A = next(iter(lb.load_repo_pairs().values()))[0]; MU = lb.mu_max(A)
SN = np.linspace(0.0, 1.6 / MU, 96)
WINDOWS = {"W1": np.linspace(0.02, 1.80, 96), "W2": np.linspace(0.954, 2.734, 96)}
SEEDS = list(range(20000, 20512)); BUDGETS = (1, 8, 32, 128, 512)

def one(seed, ss):
    return tangent_growth_grid(A, ss, SN, 0.0, 160, 6, seed=seed)

def resolved_frac(bd, m, se):
    pos, strong = m > 0, np.abs(m) > 2 * se
    idx = list(zip(*np.nonzero(bd)))
    if not idx:
        return 0.0, 0
    r = 0
    for i, j in idx:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < 96 and 0 <= b < 96 and pos[a, b] != pos[i, j] and strong[a, b] and strong[i, j]:
                r += 1; break
    return r / len(idx), len(idx)

def D(bd):
    d = box_count_dimension(bd); return float(d[0] if isinstance(d, tuple) else d)

def main():
    out = {}
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for w, ss in WINDOWS.items():
            R = np.array(pool.map(partial(one, ss=ss), SEEDS))
            rows = {}
            for S in BUDGETS:
                m = R[:S].mean(0); se = R[:S].std(0, ddof=1) / math.sqrt(S) if S > 1 else np.full(m.shape, np.inf)
                bd = sign_boundary(m); fr, px = resolved_frac(bd, m, se)
                rows[S] = dict(px=px, D=(D(bd) if px >= 8 else None), resolved=fr)
                print(f"{w} S={S:4d}  px={px:5d}  D={rows[S]['D'] if rows[S]['D'] is None else round(rows[S]['D'],3)}  resolved={fr:.2f}", flush=True)
            out[w] = rows
    w1, w2 = out["W1"], out["W2"]
    H1 = w1[512]["px"] < 0.10 * max(w1[8]["px"], 1) and w1[512]["resolved"] <= 0.05
    H2 = (w2[128]["resolved"] >= 0.80 and w2[512]["resolved"] >= 0.80 and w2[128]["D"] is not None and w2[512]["D"] is not None
          and abs(w2[512]["D"] - w2[128]["D"]) < 0.05)
    fail = (w1[512]["resolved"] > 0.5 and w1[512]["px"] >= 0.10 * max(w1[8]["px"], 1)) or w2[512]["resolved"] < 0.5
    verdict = "SUPPORTED" if (H1 and H2) else ("FALSIFIED" if fail else "INCONCLUSIVE")
    print(f"H1 {H1}  H2 {H2}  ->  {verdict}")
    json.dump(dict(rows=out, H1=H1, H2=H2, verdict=verdict), open(os.path.join(ROOT, "theory_out", "e2_boxcount.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
