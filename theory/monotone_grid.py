#!/usr/bin/env python3
"""Revision diagnostic (written 2026-11-12, before any run of this script): is the exact chain's exponent monotone in the gain
across the critical window?  It is NOT a proof of uniqueness and not a registered prediction; it is reported whatever it shows.

Exact (q, rho) chain at sigma_b = 0 (tanh), the chain of theory/verify_proofs.py::chain_run.  Field 2F chi*_F(g) on the grid
s = nu sqrt(F) in [0.4, 2.4], step 0.05 (41 points, 40 increments), at F = 64, 256, 1024, 4096.  The seed is the same at every g
(common random numbers), so each chain gives a paired increment between neighbouring grid points; the standard error of an
increment is taken over chains.  Seed 2026, different from the 1234 of continuity_grid.py, so this is a fresh replication.

What is reported, fixed here before running:
  (1) the number of the 40 increments whose chain-mean is positive, and the number positive by more than 2 standard errors;
  (2) the smallest increment and its z-score;
  (3) the number of sign changes of the chain-mean field;
  (4) the mean slope over [1.2, 2.2] against the leading-order value (2/3) * 1.7 = 1.133 per unit s.
Reading: "monotone on the grid" if all 40 increments are positive; "resolved" if all exceed 2 standard errors.  Any failure is
reported as such.

  python theory/monotone_grid.py F        one width; writes theory_out/monotone_grid_F{F}.json
  python theory/monotone_grid.py --merge  collects the widths into theory_out/monotone_grid.json and prints the summary
"""
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from verify_proofs import chain_run, gamF

S_GRID = np.round(np.arange(0.4, 2.4001, 0.05), 2)
CFG = {64: (8000, 64), 256: (12000, 64), 1024: (16000, 64), 4096: (12000, 32)}   # steps, chains
SEED = 2026
OUT = os.path.join(os.path.dirname(__file__), "..", "theory_out")


def run(F):
    steps, S = CFG[F]; glin = math.exp(-2 * gamF(F)); burn = int(60 * math.sqrt(F)); V = []
    for s in S_GRID:
        two_chi, _ = chain_run(F, glin * math.exp(s / math.sqrt(F)), steps, S, SEED, burn)
        V.append(F * two_chi); print(f"F={F:5d} s={s:4.2f}  2F chi = {V[-1].mean():+.4f} +/- {V[-1].std(ddof=1) / math.sqrt(S):.4f}", flush=True)
    V = np.array(V)                                                    # (41, S)
    json.dump(dict(F=F, steps=steps, chains=S, seed=SEED, s=[float(x) for x in S_GRID], per_chain=V.tolist()),
              open(os.path.join(OUT, f"monotone_grid_F{F}.json"), "w"))


def summarize(d):
    V = np.array(d["per_chain"]); S = V.shape[1]; s = np.array(d["s"]); m = V.mean(1)
    D = np.diff(V, axis=0); dm = D.mean(1); dse = D.std(1, ddof=1) / math.sqrt(S); z = dm / dse
    i = int(np.argmin(dm)); a, b = int(np.argmin(abs(s - 1.2))), int(np.argmin(abs(s - 2.2)))
    return dict(F=d["F"], chains=S, steps=d["steps"], increments=len(dm), positive=int((dm > 0).sum()), positive_2se=int((z > 2).sum()),
                min_increment=float(dm[i]), min_increment_at=[float(s[i]), float(s[i + 1])], min_increment_z=float(z[i]), min_z=float(z.min()),
                sign_changes=[[float(s[k]), float(s[k + 1])] for k in range(len(m) - 1) if np.sign(m[k]) != np.sign(m[k + 1])],
                slope_1p2_2p2=float((m[b] - m[a]) / (s[b] - s[a])), slope_leading=2 * 1.7 / 3,
                field=[[float(x), float(y), float(e)] for x, y, e in zip(s, m, V.std(1, ddof=1) / math.sqrt(S))])


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        R = [summarize(json.load(open(p))) for p in sorted(glob.glob(os.path.join(OUT, "monotone_grid_F*.json")), key=lambda p: int(p.split("_F")[-1][:-5]))]
        for r in R:
            print(f"F={r['F']:5d}: {r['positive']}/{r['increments']} increments positive, {r['positive_2se']} by > 2 se; smallest {r['min_increment']:+.4f} "
                  f"at s in {r['min_increment_at']} (z = {r['min_increment_z']:.1f}); min z {r['min_z']:.1f}; sign changes {r['sign_changes']}; "
                  f"slope {r['slope_1p2_2p2']:.3f} (leading {r['slope_leading']:.3f})")
        json.dump(dict(note="diagnostic only; not a proof of uniqueness; reported whatever it shows", results=R),
                  open(os.path.join(OUT, "monotone_grid.json"), "w"), indent=1)
    else:
        run(int(sys.argv[1]))
