#!/usr/bin/env python3
"""Direct test of the critical-window EQUATION (not just its crossing), 2026-09-15.

Theorem (Appendix app:window): in the window, 2F*chi = F*nu^2/3 - 1 + o(1)
with nu = log g - log g_lin(F). This script evaluates the residual

    Y_F(nu) = 2F*chi(nu) - [F*nu^2/3 - 1]

on a grid of nu*sqrt(F) in [0.4, 2.4] for tanh (the smooth-class branch), using the same
variance-reduced chain estimator, L and burn-in as reduced_chain.true_mode. The theorem
predicts Y_F -> 0 uniformly in the window as F grows.

Writes theory_out/window_residual.json. Runtime ~5 min CPU.
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory"))
import reduced_chain as RC  # noqa: E402
import e1_width  # noqa: E402

def main():
    out = {}
    for F in (64, 256, 1024):
        x = np.linspace(0.4, 2.4, 14)
        mus = 1.0 / F + x / math.sqrt(F)                 # nu = x/sqrt(F)
        L = int(min(4e5, max(2e4, 60 * F)))
        burn = int(40 * math.sqrt(F) + 2000)
        Y, Yse = [], []
        for b in e1_width.SEEDS[:8]:
            y, _, _ = RC.true_exponent(F, "tanh", mus, L, b, burn, bip=False)
            # true_exponent returns 2*chi (its docstring), so 2F*chi = F*y. Until 2026-09-18 this read
            # 2*F*y = 4F*chi, which made the stored residual equal the law itself away from the
            # crossing and was misreported as an x-dependent O(1) limit (Appendix app:window).
            res = F * y - (F * (mus - 1.0 / F) ** 2 / 3 - 1.0)
            Y.append(res)
        Y = np.array(Y)
        Ym = Y.mean(0); Ys = Y.std(0, ddof=1) / math.sqrt(Y.shape[0])
        out[str(F)] = dict(F=F, x=x.tolist(), nu=(x / math.sqrt(F)).tolist(),
                           Y_mean=Ym.tolist(), Y_se=Ys.tolist(), L=L, burn=burn, seeds=8)
        print(f"F={F:5d}  max|Y| = {np.abs(Ym).max():.3f}  at x=2.4: {Ym[-1]:+.3f} ± {Ys[-1]:.3f}", flush=True)
    p = os.path.join(ROOT, "theory_out", "window_residual.json")
    json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    main()
