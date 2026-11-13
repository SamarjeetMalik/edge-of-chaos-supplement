#!/usr/bin/env python3
"""Revision diagnostic (written 2026-11-13, before any run of this script): at which small widths does the exact chain's
exponent change sign at all?  Corollary 2 gives a zero for every F >= F_0 with F_0 not explicit; this scan asks where the zero
appears numerically.  It is NOT a proof and not a registered prediction; it is reported whatever it shows.

Exact (q, rho) chain at sigma_b = 0 (tanh), the chain of theory/verify_proofs.py::chain_run.  Widths F = 4, 6, 8, 10, 12, 16, 24,
32.  Gains: 40 points, equally spaced in log g, from the exact linearized boundary g_lin(F) to g = 9 (sigma_s = 3, the range of the
network sweeps in the paper).  20000 steps after a burn-in of 2000, 32 chains, seed 2027, the same seed at every gain.

What is reported, fixed here before running, for each width:
  (1) the number of grid points whose chain-mean exponent is below -2 standard errors, above +2 standard errors, or neither;
  (2) "CROSSES" if some grid point is below -2 SE and a later one is above +2 SE; then the first grid interval over which the
      chain-mean changes sign, as a percentage above g_lin(F);
  (3) "NEGATIVE THROUGHOUT" if every grid point is below -2 SE;
  (4) otherwise "UNRESOLVED".
No width, gain range, seed or length is changed after the first run; any later variant is labelled as such.

  python theory/small_width_scan.py        runs all widths; writes theory_out/small_width_scan.json and prints the summary
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from verify_proofs import chain_run, gamF

WIDTHS = (4, 6, 8, 10, 12, 16, 24, 32)
NG, GMAX, STEPS, BURN, S, SEED = 40, 9.0, 20000, 2000, 32, 2027
OUT = os.path.join(os.path.dirname(__file__), "..", "theory_out")


def main():
    res = {}
    for F in WIDTHS:
        glin = math.exp(-2 * gamF(F)); gs = np.exp(np.linspace(math.log(glin), math.log(GMAX), NG)); m, se = [], []
        for g in gs:
            two_chi, _ = chain_run(F, float(g), STEPS, S, SEED, BURN)
            m.append(float(two_chi.mean())); se.append(float(two_chi.std(ddof=1) / math.sqrt(S)))
        m, se = np.array(m), np.array(se); z = m / se
        neg, pos = int((z < -2).sum()), int((z > 2).sum()); und = NG - neg - pos
        first_neg = np.where(z < -2)[0]; cross = None
        crosses = bool(len(first_neg) and (z[first_neg[0]:] > 2).any())
        if crosses:
            k = int(np.where((m[:-1] < 0) & (m[1:] >= 0))[0][0])
            cross = [100 * (gs[k] / glin - 1), 100 * (gs[k + 1] / glin - 1)]
        verdict = "CROSSES" if crosses else ("NEGATIVE THROUGHOUT" if neg == NG else "UNRESOLVED")
        res[str(F)] = dict(F=F, g_lin=glin, g=gs.tolist(), two_chi=m.tolist(), se=se.tolist(), below=neg, above=pos, neither=und,
                           verdict=verdict, first_sign_change_pct_above_glin=cross, max_two_chi=float(m.max()), g_at_max=float(gs[int(m.argmax())]))
        tail = f"; first sign change between +{cross[0]:.1f}% and +{cross[1]:.1f}% above g_lin" if cross else f"; max 2chi = {m.max():+.4f} at g = {gs[int(m.argmax())]:.2f}"
        print(f"F={F:3d}  g_lin={glin:.4f}  below/above/neither = {neg}/{pos}/{und}  -> {verdict}{tail}", flush=True)
    json.dump(dict(config=dict(widths=WIDTHS, n_gains=NG, g_max=GMAX, steps=STEPS, burn=BURN, chains=S, seed=SEED), widths=res),
              open(os.path.join(OUT, "small_width_scan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
