#!/usr/bin/env python3
"""Exponent across the whole critical window, from the exact (q, rho) chain (2026-09-18).

EXPLORATORY, NOT PRE-REGISTERED. Run once on 2026-09-18 to check whether the theory predicts the null
training result of the initialization grid (paper, "The crossing is a diagnostic"). Any paper claim built on
it needs its own registered test.

Question. Theorem (window) gives 2F chi* = s^2/3 - 1 + o(1) for s = nu sqrt(F) in [s0, s1], s0 > 0, with
nu = log g - log g_lin(F). Between the linearized edge C_lin(F) (s = 0) and the quenched crossing C_q
(s = sqrt 3), how negative does the exponent get? If |2F chi*| <= 1 + o(1) throughout, a network initialized
anywhere between the two loci loses at most L/(2F) nats of log-gain against one at C_q: the flat root that
makes the LOCATION error large (F^-1/2) makes the CONSEQUENCE small (1/(2F) per layer) until L ~ 2F.

Observed on 2026-09-18 (4 seeds, tanh, sigma_b = 0): the chain follows s^2/3 - 1 for s >= 0.25, never goes
below -0.96, and at s = 0 exactly returns ~0 (the state variance vanishes at the linear threshold, which is
why the theorem needs s0 > 0; a boundary layer of width s ~ 0.1 connects the two).

Usage: python theory/window_sweep.py -> theory_out/window_sweep.json
"""
import json, os, sys
import numpy as np
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory"))
import reduced_chain as RC  # noqa: E402

S = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, np.sqrt(3), 2.0])

def main():
    out = dict(s=S.tolist(), law=(S * S / 3 - 1).tolist(), act="tanh", sigma_b=0.0, seeds=RC.SEEDS[:4], rows={})
    for F in (64, 256, 1024):
        mus = (np.log(F / 2) - digamma(F / 2)) + S / np.sqrt(F)
        L = 40000 if F < 1024 else 20000
        v = np.array([F * RC.true_exponent(F, "tanh", mus, L=L, seed=s, burn=4000)[0] for s in RC.SEEDS[:4]])
        m, se = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
        out["rows"][F] = dict(L=L, mean=m.tolist(), se=se.tolist(), min_mean=float(m.min()))
        print(f"F={F:5d} " + " ".join(f"{x:+.2f}" for x in m) + f"   min {m.min():+.2f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "window_sweep.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
