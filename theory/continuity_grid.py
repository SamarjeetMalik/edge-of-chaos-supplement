#!/usr/bin/env python3
"""Rebuttal workstream A (2026-11-07): DIAGNOSTIC for Lemma [cont] / Corollary [exists]. It is not evidence of continuity or uniqueness.

Exact (q, rho) chain at sigma_b = 0 (tanh). 2F chi*_F(g) on a fine grid s = nu sqrt(F) in [0.4, 2.4]. The seeds are the same at
every g (common random numbers), so the plotted field is a smooth function of g whenever the chain's stationary law is. Reports
the field, its standard error over chains, and every sign change of the chain-mean field.

  python theory/continuity_grid.py            F = 64, 256 (~10 min)
  python theory/continuity_grid.py --big      adds F = 1024
Output: theory_out/continuity_grid.json
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from verify_proofs import chain_run, gamF

S_GRID = np.round(np.arange(0.4, 2.41, 0.1), 2)
CFG = {64: (8000, 32), 256: (12000, 16), 1024: (16000, 8)}   # steps, chains


def field(F):
    steps, S = CFG[F]; glin = math.exp(-2 * gamF(F)); burn = int(60 * math.sqrt(F)); rows = []
    for s in S_GRID:
        two_chi, _ = chain_run(F, glin * math.exp(s / math.sqrt(F)), steps, S, 1234, burn)   # same seed at every g
        v = F * two_chi
        rows.append(dict(s=float(s), mean=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(S)), leading=float(s * s / 3 - 1)))
        print(f"F={F:5d} s={s:4.2f}  2F chi = {rows[-1]['mean']:+.3f} +/- {rows[-1]['se']:.3f}   (s^2/3 - 1 = {rows[-1]['leading']:+.3f})", flush=True)
    m = [r["mean"] for r in rows]
    changes = [(rows[i]["s"], rows[i + 1]["s"]) for i in range(len(m) - 1) if np.sign(m[i]) != np.sign(m[i + 1])]
    return dict(F=F, steps=steps, chains=S, rows=rows, sign_changes=changes)


if __name__ == "__main__":
    Fs = [64, 256] + ([1024] if "--big" in sys.argv else [])
    out = [field(F) for F in Fs]
    for o in out:
        print(f"F={o['F']}: sign changes of the chain-mean field between s-grid points {o['sign_changes']} (prediction: one, near sqrt3 = 1.732)")
    p = os.path.join(os.path.dirname(__file__), "..", "theory_out", "continuity_grid.json")
    with open(p, "w") as f:
        json.dump(dict(note="diagnostic only; proves neither continuity nor uniqueness", results=out), f, indent=1)
    print("wrote", os.path.normpath(p))
