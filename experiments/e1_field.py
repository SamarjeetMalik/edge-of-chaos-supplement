#!/usr/bin/env python3
"""E1: a field-level bipartite test (pre-registration: experiments/PREREG_e1_bipartite_field.md).

Statistic: B = the mean over s in BAND of F * 2chi-hat, with s = nu sqrt(F/3) and nu = log g - log g_lin(F). The network uses
ed_reimpl.chi_graph (the independent Benettin estimator; graph-active ray; node-uniform input; tanh; sigma_b = 0) with
L = 4e4 averaged layers after a 5000-layer burn-in, 192 groups, and common random numbers across the 5 gains within a group.
Predictions come from the exact chain (reduced_chain.true_exponent, bip = True / False), which is exact in law for regular
graphs.
Usage: python experiments/e1_field.py graphs | chain [--procs 64] | run [--procs 200] | analyze
"""
import json, math, os, sys
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "theory"))
BAND = (0.30, 0.45, 0.60, 0.75, 0.90)
WIDTHS = (128, 256, 512)
GROUPS, LAVG, BURN, SEED0 = 192, 40000, 5000, 50000
CHAIN_SEEDS, CHAIN_L = 64, 40000
OUT = os.path.join(ROOT, "theory_out", "e1_field")
PAIRS = (("R1", "Q5", "rr5-n32"), ("R2", "dc-rr3-n16", "rr3-n32"), ("R3", "dc-rr4-n16", "rr4-n32"), ("I1", "tree-n32", "tree-n32+tri"))


def _first_nonbip(d, n, seed):
    s = seed
    while True:
        G = nx.random_regular_graph(d, n, seed=s)
        if nx.is_connected(G) and not nx.is_bipartite(G):
            return G, s
        s += 1


def graphs():
    """Deterministic constructions; seeds are the first at or above the registered one giving the required property."""
    out = {}
    out["Q5"] = nx.hypercube_graph(5)
    out["rr5-n32"], s1 = _first_nonbip(5, 32, 11)
    G3, s4 = _first_nonbip(3, 16, 7)
    out["dc-rr3-n16"] = nx.tensor_product(G3, nx.complete_graph(2))
    out["rr3-n32"], s5 = _first_nonbip(3, 32, 7)
    G, s2 = _first_nonbip(4, 16, 5)
    out["dc-rr4-n16"] = nx.tensor_product(G, nx.complete_graph(2))
    out["rr4-n32"], s3 = _first_nonbip(4, 32, 5)
    T = nx.random_labeled_tree(32, seed=3) if hasattr(nx, "random_labeled_tree") else nx.random_tree(32, seed=3)
    c = max(T.nodes(), key=lambda v: (T.degree(v), -v)); a, b = sorted(T.neighbors(c))[:2]
    Tt = T.copy(); Tt.add_edge(a, b)
    out["tree-n32"], out["tree-n32+tri"] = T, Tt
    info = dict(seeds=dict(rr5=s1, rr3_16=s4, rr3_32=s5, rr4_16=s2, rr4_32=s3), triangle=(int(a), int(b), int(c)))
    return {k: nx.to_numpy_array(G, nodelist=sorted(G.nodes())) for k, G in out.items()}, info


def gains(F):
    import ed_reimpl as E
    return [E.glin(F) * math.exp(s * math.sqrt(3 / F)) for s in BAND]


def _chain(a):
    F, bip, seed = a
    import reduced_chain as RC
    return RC.true_exponent(F, "tanh", np.log(gains(F)), CHAIN_L, seed, BURN, bip=bip)[0] * F


def chain(procs):
    from multiprocessing import Pool
    with Pool(procs) as P:
        res = P.map(_chain, [(F, bip, 900 + k) for F in WIDTHS for bip in (True, False) for k in range(CHAIN_SEEDS)])
    out, i = {}, 0
    for F in WIDTHS:
        for bip in (True, False):
            Y = np.array(res[i:i + CHAIN_SEEDS]); i += CHAIN_SEEDS; b = Y.mean(1)
            out[f"{'bip' if bip else 'std'}_F{F}"] = dict(B=float(b.mean()), se=float(b.std(ddof=1) / math.sqrt(len(b))),
                                                        curve=Y.mean(0).tolist())
            print(f"chain {'bip' if bip else 'std'} F={F}: B = {b.mean():+.4f} +/- {b.std(ddof=1) / math.sqrt(len(b)):.4f}   "
                  "curve " + " ".join(f"{v:+.3f}" for v in Y.mean(0)), flush=True)
    for F in WIDTHS:
        print(f"chain gap F={F}: {out[f'bip_F{F}']['B'] - out[f'std_F{F}']['B']:+.4f}")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e1_field_chain.json"), "w"), indent=1)


def _net(a):
    name, F, k = a
    import ed_reimpl as E
    E.LBURN = BURN
    A = graphs()[0][name]
    return name, F, k, (E.chi_graph((A, gains(F), F, LAVG + BURN, 0.0, "tanh", SEED0 + k)) * 2 * F).tolist()


def run(procs):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    names = [n for _, b, s in PAIRS for n in (b, s)]
    todo = [(n, F) for F in sorted(WIDTHS, reverse=True) for n in names if not os.path.exists(os.path.join(OUT, f"{n}_F{F}.npz"))]
    tasks = [(n, F, k) for n, F in todo for k in range(GROUPS)]
    got = {c: {} for c in todo}
    with get_context("fork").Pool(procs) as P:
        for n, F, k, y in P.imap_unordered(_net, tasks, chunksize=1):
            got[(n, F)][k] = y
            if len(got[(n, F)]) == GROUPS:
                np.savez(os.path.join(OUT, f"{n}_F{F}.npz"), fields=np.array([got[(n, F)][j] for j in range(GROUPS)]), band=BAND)
                print(f"stored {n} F={F}", flush=True)                       # no outcome printed while running
                del got[(n, F)]


def analyze():
    ch = json.load(open(os.path.join(ROOT, "theory_out", "e1_field_chain.json"))); rng = np.random.default_rng(0)
    B = lambda n, F: np.load(os.path.join(OUT, f"{n}_F{F}.npz"))["fields"].mean(1)
    res, r1, r2, r3 = {}, True, True, None
    for pid, b, s in PAIRS:
        for F in WIDTHS:
            xb, xs = B(b, F), B(s, F); seb, ses = xb.std(ddof=1) / math.sqrt(len(xb)), xs.std(ddof=1) / math.sqrt(len(xs))
            boots = np.array([xb[rng.integers(0, len(xb), len(xb))].mean() - xs[rng.integers(0, len(xs), len(xs))].mean() for _ in range(4000)])
            lo, hi = np.percentile(boots, [2.5, 97.5]); row = dict(Bb=float(xb.mean()), seb=float(seb), Bs=float(xs.mean()), ses=float(ses),
                                                                   gap=float(xb.mean() - xs.mean()), ci=[float(lo), float(hi)])
            if pid != "I1":
                cb, cs = ch[f"bip_F{F}"]["B"], ch[f"std_F{F}"]["B"]
                ok1 = abs(xb.mean() - cb) <= 3 * seb + 0.05 and abs(xs.mean() - cs) <= 3 * ses + 0.05
                row.update(chain_b=cb, chain_s=cs, rule1=bool(ok1), rule2=bool(lo > 0.5)); r1 &= ok1; r2 &= lo > 0.5
            elif F == 512:
                r3 = bool(lo > 0 or hi < 0)
            res[f"{pid}_F{F}"] = row
            print(f"{pid} F={F}: B_bip {xb.mean():+.3f}+/-{seb:.3f}  B_non {xs.mean():+.3f}+/-{ses:.3f}  gap {xb.mean() - xs.mean():+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}]" + (f"  chain {row['chain_b']:+.3f} / {row['chain_s']:+.3f}  rule1 {row['rule1']} rule2 {row['rule2']}"
                                               if pid != "I1" else ""))
    ref512 = all(res[f"{p}_F512"]["ci"][0] > 0.5 for p, _, _ in PAIRS[:3])
    V = "SUPPORTED" if r1 and r2 else ("REFUTED" if not ref512 else "INCONCLUSIVE")
    print(f"verdict {V} (rule 1 {r1}, rule 2 {r2}); rule 3 (irregular, F = 512, secondary): {r3}")
    json.dump(dict(rows=res, verdict=V, rule1=bool(r1), rule2=bool(r2), rule3=r3), open(os.path.join(ROOT, "theory_out", "e1_field_analysis.json"), "w"),
              indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "graphs":
        G, info = graphs(); print(info)
        for k, A in G.items():
            Gx = nx.from_numpy_array(A); ev = np.linalg.eigvalsh(A)
            print(f"{k:14s} n={len(A):3d} degrees {sorted(set(int(d) for d in A.sum(1)))} bipartite {nx.is_bipartite(Gx)} connected {nx.is_connected(Gx)} "
                  f"mu_max {ev.max():.3f} mu_min {ev.min():.3f}  bottom-block deficit (1 - mu_min^2/mu_max^2)/4 = {(1 - ev.min() ** 2 / ev.max() ** 2) / 4:.4f}")
    else:
        {"chain": lambda: chain(procs), "run": lambda: run(procs), "analyze": analyze}[mode]()
