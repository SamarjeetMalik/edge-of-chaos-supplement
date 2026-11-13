#!/usr/bin/env python3
"""Confirmatory re-runs of the two verify_proofs checks whose thresholds were set after seeing data (registration:
theory/PREREG_confirm_checks.md). Same code paths and pass rules as verify_proofs.prop_critical and prop_critical_floor; only the random
seeds differ (fresh, never used before). Usage: python theory/confirm_checks.py"""
import math, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_proofs as VP
import reduced_chain as RC
from scipy.special import digamma

SEED_C1, SEED_C2 = 530000, 20270101


def c1_critical():
    out = []
    for F in (64, 256):
        mus = np.array([math.log(F / 2) - digamma(F / 2) + 0.5 / F])
        cs = [F * RC.true_exponent(F, "tanh", mus, 800 * F, SEED_C1 + 100 * F + k, 50 * F)[1][0] for k in range(6)]
        m = float(np.mean(cs)); se = float(np.std(cs, ddof=1)) / math.sqrt(6)
        out.append((F, m, se, (1 - m) * math.log(F), m <= 1 + 3 / F + 3 * se))
    ok = all(o[3] <= 3 and o[4] for o in out)
    VP.check("CONFIRM C1 Prop [critical]: 1 - 3/log F <= c_F(1/2) <= 1 + 3/F, fresh seeds (F = 64, 256)", ok,
             "; ".join(f"F={o[0]}: c_F = {o[1]:.3f} +- {o[2]:.3f}, (1 - c) log F = {o[3]:.2f}" for o in out))


def c2_floor():
    rng = np.random.default_rng(SEED_C2)
    F, n = 256, 20000; phi, dphi = RC.act_fns("tanh"); g = math.exp(0.5 / F - 2 * VP.gamF(F)); mins = []
    for q in (1 / F, 8 / F, 0.1, 0.5):
        for uf in (1e-2, 1e-4, 1e-8):
            rho = math.sqrt(1 - uf * q * q)
            r = RC.step(np.full(n, q), np.full(n, rho), np.full(n, g), F, 0.0, rng, phi, dphi)
            mins.append(float(((1 - r["rho"] ** 2) / q ** 2).min()))
    VP.check("CONFIRM C2 Prop [critical] Step 3: corner floor min (1 - rho'^2)/q^2 >= 0.1, fresh seed (F = 256, 12 states)", min(mins) >= 0.1,
             f"min {min(mins):.3f} (per state {', '.join(f'{m:.2f}' for m in mins)})")


if __name__ == "__main__":
    c1_critical(); c2_floor()
    nf = sum(not ok for _, ok, _ in VP.RESULTS)
    print(f"{len(VP.RESULTS) - nf}/{len(VP.RESULTS)} confirmatory checks passed")
