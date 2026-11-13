#!/usr/bin/env python3
"""E4: the hub-graph residual at larger width (pre-registration: experiments/PREREG_e4_hub_residual.md).

E2's post hoc depth check (e2_posthoc.py) found converged displacements on two hub graphs about 1.4x an ER control at F = 128-256.
E4 tests, on 18 hub graphs and 6 ER controls, whether that gap closes as F grows.
Estimator: ed_reimpl.chi_graph (independent Benettin, tanh, sigma_b = 0, node-uniform input, graph-active ray), common random numbers
across the gain grid, 32 fields per cell, L = 1600 with burn-in 400 (converged per E2: L = 1600 and 6400 agreed), s in [0, 6] (25 points).
Pooled crossing: first sign change of the field mean; bootstrap over fields (and over graphs for family means).
Usage: python experiments/e4_hub.py graphs | time | run [--procs 180] | analyze
"""
import json, math, os, sys
import numpy as np
import networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import e2_corpus as E2

OUT = os.path.join(ROOT, "theory_out", "e4_hub")
WIDTHS = (64, 128, 256, 512)
S_GRID = np.linspace(0.0, 6.0, 25)
FIELDS, L, SEED0 = 32, 1600, 91000
HUB, CTRL, SIZES, GSEEDS = ("ba2", "ba3", "plc"), ("er6",), (128, 256), (11, 12, 13)
SPOT = (3200, 512)            # depth spot check: L = 3200 at F = 512 on one graph per family


def corpus():
    out = {}
    for fam in HUB + CTRL:
        for n in SIZES:
            for sd in GSEEDS:
                G = E2.make(fam, n, seed=sd)
                assert nx.is_connected(G) and not nx.is_bipartite(G)
                out[f"{fam}-n{n}-s{sd}"] = (fam, nx.to_numpy_array(G, nodelist=sorted(G.nodes())))
    return out


def stats(A):
    w, U = np.linalg.eigh(A); i = np.argmax(np.abs(w)); v = U[:, i]
    other = np.delete(np.abs(w), i)
    return dict(n=int(A.shape[0]), gap=float(other.max() / abs(w[i])), pi4=float((v ** 4).sum()),
                r6=float((v ** 6).sum() / (v ** 4).sum() ** 2), hub=float(A.sum(1).max() / A.sum(1).mean()))


def cross(m):
    for i in range(len(S_GRID) - 1):
        if m[i] < 0 <= m[i + 1]:
            return float(S_GRID[i] - m[i] * (S_GRID[i + 1] - S_GRID[i]) / (m[i + 1] - m[i]))
    return float("nan")


_C = {}


def _field(a):
    name, F, Ld, k = a
    import ed_reimpl as E
    if not _C:
        _C.update(corpus())
    E.LBURN = Ld // 4
    gs = [E.glin(F) * math.exp(s * math.sqrt(3 / F)) for s in S_GRID]
    return name, F, Ld, k, (E.chi_graph((_C[name][1], gs, F, Ld, 0.0, "tanh", SEED0 + k)) * 2 * F).tolist()


def cells():
    C = corpus(); c = [(n, F, L) for F in sorted(WIDTHS, reverse=True) for n in sorted(C, key=lambda z: -C[z][1].shape[0])]
    c += [(f"{fam}-n256-s{GSEEDS[0]}", SPOT[1], SPOT[0]) for fam in HUB + CTRL]
    return c


def run(procs):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    todo = [c for c in cells() if not os.path.exists(os.path.join(OUT, f"{c[0]}_F{c[1]}_L{c[2]}.npz"))]
    tasks = [(n, F, Ld, k) for n, F, Ld in todo for k in range(FIELDS)]; got = {}
    with get_context("fork").Pool(procs) as P:
        for n, F, Ld, k, y in P.imap_unordered(_field, tasks, chunksize=1):
            got.setdefault((n, F, Ld), {})[k] = y
            if len(got[(n, F, Ld)]) == FIELDS:
                np.savez(os.path.join(OUT, f"{n}_F{F}_L{Ld}.npz"), fields=np.array([got[(n, F, Ld)][j] for j in range(FIELDS)]))
                print(f"stored {n} F={F} L={Ld}", flush=True); del got[(n, F, Ld)]


def analyze():
    """Registered analysis: see PREREG_e4_hub_residual.md."""
    C = corpus(); rng = np.random.default_rng(0); B = 2000
    Y = {(n, F): np.load(os.path.join(OUT, f"{n}_F{F}_L{L}.npz"))["fields"] for n in C for F in WIDTHS}
    def delta(n, F, idx=None):
        f = Y[(n, F)] if idx is None else Y[(n, F)][idx]
        return cross(f.mean(0)) * math.sqrt(3 / F)
    hubs = [n for n in C if C[n][0] in HUB]; ctrls = [n for n in C if C[n][0] in CTRL]
    def ratio(F, boot):
        if not boot:
            h = [delta(n, F) for n in hubs]; c = [delta(n, F) for n in ctrls]
        else:
            hp = rng.choice(hubs, len(hubs)); cp = rng.choice(ctrls, len(ctrls))
            h = [delta(n, F, rng.integers(0, FIELDS, FIELDS)) for n in hp]; c = [delta(n, F, rng.integers(0, FIELDS, FIELDS)) for n in cp]
        return np.nanmean(h) / np.nanmean(c)
    out = {"ratio": {}, "stats": {n: stats(C[n][1]) for n in C}}
    for F in WIDTHS:
        pt = ratio(F, False); bs = np.array([ratio(F, True) for _ in range(B)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); out["ratio"][F] = [float(pt), float(lo), float(hi)]
        print(f"F={F:4d}: hub/ER displacement ratio {pt:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    lo, hi = out["ratio"][512][1:]
    H1 = bool(0.9 <= lo and hi <= 1.1); H2 = bool(lo > 1.2)
    d = np.array([ratio(512, True) - ratio(128, True) for _ in range(B)]); dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
    H3 = bool(dhi < 0)
    V = "CLOSES" if H1 else ("PERSISTS" if H2 else "INCONCLUSIVE")
    # depth spot check: L = 3200 vs L = 1600 at F = 512
    spot = {}
    for fam in HUB + CTRL:
        n = f"{fam}-n256-s{GSEEDS[0]}"
        a = cross(np.load(os.path.join(OUT, f"{n}_F512_L{SPOT[0]}.npz"))["fields"].mean(0)) * math.sqrt(3 / 512)
        spot[n] = [delta(n, 512), a]
    depth_ok = all(abs(a - b) <= 0.1 * b for b, a in spot.values() if np.isfinite(a) and np.isfinite(b))
    # predictors (reported, not in the verdict): Spearman of per-graph excess over the ER mean vs r6 and pi4
    from scipy.stats import spearmanr
    pred = {}
    for F in (256, 512):
        cm = np.nanmean([delta(n, F) for n in ctrls])
        ex = [delta(n, F) / cm - 1 for n in hubs + ctrls]
        pred[F] = {k: float(spearmanr([out["stats"][n][k] for n in hubs + ctrls], ex).correlation) for k in ("r6", "pi4", "hub", "gap")}
    out.update(H1=H1, H2=H2, H3=[float(d.mean()), float(dlo), float(dhi), H3], verdict=V, depth_spot=spot, depth_ok=bool(depth_ok),
               predictors=pred)
    print(f"verdict {V}; trend (ratio512 - ratio128) CI [{dlo:+.3f}, {dhi:+.3f}] -> H3 {H3}; depth spot ok = {depth_ok}")
    print("predictors (Spearman with excess):", pred)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e4_hub_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "graphs":
        C = corpus()
        for n in sorted(C):
            print(n, stats(C[n][1]))
    elif mode == "time":
        import time, ed_reimpl as E
        C = corpus(); E.LBURN = 0
        for F in (256, 512):
            nm = f"ba2-n256-s{GSEEDS[0]}"; gs = [E.glin(F)] * len(S_GRID)
            t = time.time(); E.chi_graph((C[nm][1], gs, F, 10, 0.0, "tanh", 1)); dt = (time.time() - t) / 10
            print(f"{nm} F={F}: {dt * 1e3:.0f} ms/layer -> one field at L = {L}: {dt * L / 3600:.2f} h; "
                  f"L = {SPOT[0]}: {dt * SPOT[0] / 3600:.2f} h")
    elif mode == "run":
        run(procs)
    else:
        analyze()
