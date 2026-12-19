#!/usr/bin/env python3
"""E2 step 4 (2026-09-19): converge the F = 6 corpus crossings. Rule, fixed before running:
  double S from 512 (realizations 0..S-1, so every run extends the previous one) until the averaged field has
  exactly one sign change on the ray, capped at S = 4096. The crossing is that sign change, linearly
  interpolated between the two grid points. The first grid point more than +2 SE above zero is reported beside it.
The 11 graphs with a single sign change at S = 512 (step 3) are settled there by the same rule; only the other
6 require more realizations. Same estimator and ray as sweep3 G1 (sigma_n = 0.5/mu,
sigma_s = linspace(0.02, 3, 240), L = 160, F = 6).
"""
import os, sys, json, math, numpy as np
from multiprocessing import Pool
from functools import partial
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "sweeps"), ROOT, os.path.join(ROOT, "log_paper")):
    sys.path.insert(0, p)
import sweep2 as f2
from sweep import graph_zoo

def interp_cross(ss, g):
    i = np.where(np.diff(np.sign(g)) != 0)[0]
    return [float(ss[k] - g[k] * (ss[k + 1] - ss[k]) / (g[k + 1] - g[k])) for k in i]

def main():
    prev = json.load(open(os.path.join(ROOT, "theory_out", "e2_step3_corpus_crossings.json")))
    ss = np.linspace(0.02, 3.0, 240); L, F = 160, 6
    out = {}
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for lab, A in graph_zoo():
            mu = float(np.max(np.linalg.eigvalsh(A))); sn = np.array([0.5 / mu])
            f = partial(f2._f, A=A, ss=ss, sn=sn, L=L, F=F, name="tanh", init="ones")
            R = np.array(pool.map(f, range(512)))[:, :, 0]; S = 512
            while True:
                g = R.mean(0); se = R.std(0, ddof=1) / math.sqrt(S); c = interp_cross(ss, g)
                if len(c) == 1 or S >= 4096:
                    break
                R = np.concatenate([R, np.array(pool.map(f, range(S, 2 * S)))[:, :, 0]]); S *= 2
            pos = np.where(g > 2 * se)[0]
            out[lab] = dict(S=S, n_changes=len(c), crossing=(c[0] if c else None), all_crossings=c,
                            first_pos_2se=(float(ss[pos[0]]) if len(pos) else None), first32=prev[lab]["first32"])
            print(f"{lab:14s} S={S:5d}  sign changes {len(c)}  crossing {out[lab]['crossing']:.4f}  "
                  f"(+2SE at {out[lab]['first_pos_2se']:.4f})   S=32 had {prev[lab]['first32']}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e2_step4_converged.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
