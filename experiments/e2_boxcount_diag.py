#!/usr/bin/env python3
"""E2 box-counting diagnostic (post hoc, 2026-09-23; the registered verdict FALSIFIED stands): contents of W2 at S = 512.
Classifies every cell as clearly positive (> +2SE), clearly negative (< -2SE) or ambiguous, measures the width of the
ambiguous band along sigma_s at each sigma_n row, and estimates the budget S at which that band would shrink to one grid
cell (the band width scales with SE, i.e. as S^-1/2). Writes theory_out/e2_boxcount_diag.json.
"""
import os, sys, math, json, numpy as np
from multiprocessing import Pool
from functools import partial
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2_boxcount as B
def main():
    out = {}
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for w in ("W1", "W2"):
            ss = B.WINDOWS[w]; R = np.array(pool.map(partial(B.one, ss=ss), B.SEEDS))
            m = R.mean(0); se = R.std(0, ddof=1) / math.sqrt(len(R)); h = ss[1] - ss[0]
            pos, neg = m > 2 * se, m < -2 * se; amb = ~(pos | neg)
            widths = []
            for j in range(96):
                col_pos = np.nonzero(pos[:, j])[0]; col_neg = np.nonzero(neg[:, j])[0]
                if len(col_pos) and len(col_neg):
                    widths.append(abs(col_pos.min() - col_neg.max()) * h)
            wmed = float(np.median(widths)) if widths else float("nan")
            S_need = 512 * (wmed / h) ** 2 if widths else float("nan")
            out[w] = dict(pos=int(pos.sum()), neg=int(neg.sum()), amb=int(amb.sum()), rows_with_both=len(widths),
                          band_median=wmed, grid=h, S_to_one_cell=S_need, max_chi=float(m.max()), min_chi=float(m.min()))
            print(f"{w}: cells +{int(pos.sum())}  -{int(neg.sum())}  ambiguous {int(amb.sum())} of 9216 | rows with a signed crossing "
                  f"{len(widths)}/96 | median ambiguous band {wmed:.3f} in sigma_s = {wmed/h if widths else float('nan'):.1f} cells | "
                  f"S to shrink it to 1 cell ~ {S_need:.3g} | chi range [{m.min():+.3f}, {m.max():+.4f}]", flush=True)
    json.dump(out, open(os.path.join(B.ROOT, "theory_out", "e2_boxcount_diag.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
