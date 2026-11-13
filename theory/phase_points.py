#!/usr/bin/env python3
"""Figure data (not a test): 2F chi on the exact chain across the boundary layer, the band and the window, F = 256, tanh.
Same estimator, burn-in and window as the E3b chain reference (experiments/e3b_layer.py chain_ref), on a wider grid of x = F nu.
Output: theory_out/phase_points.json. Usage: python theory/phase_points.py [--procs 32]"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import e3_layer as E3
F, SEEDS, SEED0 = 256, 32, 770000
XS = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16, math.sqrt(3 * F), 40]


def one(seed):
    import reduced_chain as RC
    phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(seed); G = len(XS)
    g = E3.glin(F) * np.exp(np.asarray(XS) / F); q = np.full(G, g.mean()); rho = np.zeros(G)
    burn, L = E3.CFG["BURNU"] * F, E3.CFG["TU"] * F; lg = np.zeros(G)
    for l in range(burn + L):
        r = RC.step(q, rho, g, F, 0.0, rng, phi, dphi)
        if l >= burn:
            lg += np.log(g * r["B"] / F)
        q, rho = r["q"], r["rho"]
    return (F * lg / L).tolist()


if __name__ == "__main__":
    from multiprocessing import get_context
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 32
    with get_context("fork").Pool(procs) as P:
        R = np.array(P.map(one, [SEED0 + k for k in range(SEEDS)]))
    out = dict(F=F, x=XS, mean=R.mean(0).tolist(), se=(R.std(0, ddof=1) / math.sqrt(SEEDS)).tolist(), seeds=SEEDS)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "phase_points.json"), "w"), indent=1)
    for x, m, s in zip(XS, out["mean"], out["se"]):
        print(f"x = {x:7.3f}  2F chi = {m:+.3f} +/- {s:.3f}   layer -min(1,2x) = {-min(1, 2 * x):+.3f}   window x^2/3F - 1 = {x * x / (3 * F) - 1:+.3f}")
