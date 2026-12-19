#!/usr/bin/env python3
"""E2 step 3 (exploratory, 2026-09-19): are the F = 6 corpus crossings behind the main text's '26-72%'
noise-triggered first sign changes?

Reruns sweep3 G1 exactly (the same estimator sweep2.mean_field and realization indices, the same ray
sigma_n = 0.5/mu, sigma_s = linspace(0.02, 3.0, 240), L = 160, F = 6), but with realizations 0..511 instead of
0..31. The first 32 are the original, so the S = 32 crossings must reproduce the stored ones (checked first).
Per graph it reports: the S = 32 first crossing; the S = 512 field at that point (mean +/- SE); the number of
sign changes at S = 32 and at S = 512; the S = 512 first crossing; and the first sigma_s where the S = 512
field is above +2 SE."""
import os, sys, json, math, numpy as np
from multiprocessing import Pool
from functools import partial
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sweeps")); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "log_paper"))
import sweep2 as f2
from sweep import graph_zoo

def main():
    stored = {r["graph"]: r for r in json.load(open(os.path.join(ROOT, "sweeps/data/sweep3.json")))["G1"]["rows"]}
    ss = np.linspace(0.02, 3.0, 240); L, F, S = 160, 6, 512
    out = {}
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for lab, A in graph_zoo():
            mu = float(np.max(np.linalg.eigvalsh(A))); sn = np.array([0.5 / mu])
            R = np.array(pool.map(partial(f2._f, A=A, ss=ss, sn=sn, L=L, F=F, name="tanh", init="ones"), range(S)))[:, :, 0]
            g32, g512 = R[:32].mean(0), R.mean(0); se = R.std(0, ddof=1) / math.sqrt(S)
            c32, c512 = f2.crossings(ss, g32), f2.crossings(ss, g512)
            repro = c32[:3] == stored[lab]["tanh_crossings"][:3]
            first32 = c32[0] if c32 else None
            k = int(np.argmin(abs(ss - first32))) if first32 else None
            pos = np.where(g512 > 2 * se)[0]
            out[lab] = dict(repro=repro, first32=first32, n32=len(c32), n512=len(c512),
                            first512=(c512[0] if c512 else None),
                            at_first32=(float(g512[k]), float(se[k])) if k is not None else None,
                            first_resolved_pos=(float(ss[pos[0]]) if len(pos) else None))
            a = out[lab]["at_first32"]
            print(f"{lab:14s} repro={'ok' if repro else 'NO'}  S32 first {first32}  ({len(c32)} changes) | "
                  f"S512 field there {a[0]:+.4f}±{a[1]:.4f} | S512: {len(c512)} changes, first {out[lab]['first512']}, "
                  f"first >+2SE at {out[lab]['first_resolved_pos']}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e2_step3_corpus_crossings.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
