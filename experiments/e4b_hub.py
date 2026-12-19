#!/usr/bin/env python3
"""E4b: the hub-graph residual at F = 512 with converged depth (pre-registration: experiments/PREREG_e4b_hub_residual.md).
Differences from E4 (e4_hub.py), all fixed before running:
  * new graph instances: generator seeds (21, 22, 23), same families and sizes (18 hub graphs + 6 ER controls);
  * F in {256, 512} only, at L = 3200 (burn-in L/4), 32 fields per cell;
  * depth check: L = 6400 at F = 512 on one graph per family (4 graphs), within 10% of L = 3200 on ALL four, else depth-limited.
Estimator, s-grid, pooled crossing, ratio and bootstrap are E4's, unchanged.
Usage: python experiments/e4b_hub.py graphs | run [--procs 180] | analyze"""
import json, math, os, sys
import numpy as np
import networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import e2_corpus as E2
import e4_hub as E4

OUT = os.path.join(ROOT, "theory_out", "e4b_hub")
WIDTHS = (256, 512)
S_GRID = E4.S_GRID
FIELDS, L, SEED0 = 32, 3200, 191000
HUB, CTRL, SIZES, GSEEDS = E4.HUB, E4.CTRL, E4.SIZES, (21, 22, 23)
SPOT = (6400, 512)


def corpus():
    out = {}
    for fam in HUB + CTRL:
        for n in SIZES:
            for sd in GSEEDS:
                G = E2.make(fam, n, seed=sd)
                assert nx.is_connected(G) and not nx.is_bipartite(G), (fam, n, sd)
                out[f"{fam}-n{n}-s{sd}"] = (fam, nx.to_numpy_array(G, nodelist=sorted(G.nodes())))
    return out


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
    """Registered analysis: see PREREG_e4b_hub_residual.md."""
    C = corpus(); rng = np.random.default_rng(0); B = 2000
    Y = {(n, F): np.load(os.path.join(OUT, f"{n}_F{F}_L{L}.npz"))["fields"] for n in C for F in WIDTHS}
    def delta(n, F, idx=None):
        f = Y[(n, F)] if idx is None else Y[(n, F)][idx]
        return E4.cross(f.mean(0)) * math.sqrt(3 / F)
    hubs = [n for n in C if C[n][0] in HUB]; ctrls = [n for n in C if C[n][0] in CTRL]
    def ratio(F, boot):
        if not boot:
            h = [delta(n, F) for n in hubs]; c = [delta(n, F) for n in ctrls]
        else:
            hp = rng.choice(hubs, len(hubs)); cp = rng.choice(ctrls, len(ctrls))
            h = [delta(n, F, rng.integers(0, FIELDS, FIELDS)) for n in hp]; c = [delta(n, F, rng.integers(0, FIELDS, FIELDS)) for n in cp]
        return np.nanmean(h) / np.nanmean(c)
    out = {"ratio": {}, "stats": {n: E4.stats(C[n][1]) for n in C}}
    for F in WIDTHS:
        pt = ratio(F, False); bs = np.array([ratio(F, True) for _ in range(B)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); out["ratio"][F] = [float(pt), float(lo), float(hi)]
        print(f"F={F:4d}: hub/ER displacement ratio {pt:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    lo, hi = out["ratio"][512][1:]
    H1 = bool(0.9 <= lo and hi <= 1.1); H2 = bool(lo > 1.2)
    d = np.array([ratio(512, True) - ratio(256, True) for _ in range(B)]); dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
    H3 = bool(dhi < 0)
    spot = {}
    for fam in HUB + CTRL:
        n = f"{fam}-n256-s{GSEEDS[0]}"
        a = E4.cross(np.load(os.path.join(OUT, f"{n}_F512_L{SPOT[0]}.npz"))["fields"].mean(0)) * math.sqrt(3 / 512)
        spot[n] = [delta(n, 512), a]
    depth_ok = all(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 0.1 * b for b, a in spot.values())
    V = ("CLOSES" if H1 else ("PERSISTS" if H2 else "INCONCLUSIVE")) if depth_ok else "DEPTH-LIMITED (F = 512 withdrawn)"
    from scipy.stats import spearmanr
    pred = {}
    for F in WIDTHS:
        cm = np.nanmean([delta(n, F) for n in ctrls])
        ex = [delta(n, F) / cm - 1 for n in hubs + ctrls]
        pred[F] = {k: float(spearmanr([out["stats"][n][k] for n in hubs + ctrls], ex).correlation) for k in ("r6", "pi4", "hub", "gap")}
    out.update(H1=H1, H2=H2, H3=[float(d.mean()), float(dlo), float(dhi), H3], verdict=V, depth_spot=spot, depth_ok=bool(depth_ok),
               predictors=pred)
    print(f"verdict {V}; trend (ratio512 - ratio256) CI [{dlo:+.3f}, {dhi:+.3f}] -> H3 {H3}; depth ok = {depth_ok}; spot {spot}")
    print("predictors (Spearman with excess):", pred)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e4b_hub_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "graphs":
        for n, (fam, A) in corpus().items():
            print(n, E4.stats(A))
    elif mode == "run":
        run(procs)
    else:
        analyze()
