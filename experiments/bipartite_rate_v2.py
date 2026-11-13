#!/usr/bin/env python3
"""Bipartite rate test (pre-registered: experiments/PREREG_bipartite_rate_v2.md). CUDA float64.

Usage: python experiments/bipartite_rate.py GRAPH F --device cuda:0   (GRAPH: Q4 | rr4-n16)
       python experiments/bipartite_rate.py --analyze
"""
import argparse, json, os, sys
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
from gpu_field import run  # noqa: E402

EXTRA = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89] + EXTRA
GRAPHS = {"Q4": nx.hypercube_graph(4), "rr4-n16": nx.random_regular_graph(4, 16, seed=7)}
PRED = {("Q4", 256): 1.67, ("Q4", 512): 0.92, ("Q4", 1024): 0.42,
        ("rr4-n16", 256): 7.65, ("rr4-n16", 512): 5.32, ("rr4-n16", 1024): 3.71}
WIDTHS = (256, 512, 1024)
OUT = os.path.join(ROOT, "iclr_out", "bipartite_rate_v2.jsonl")

def slope_ci(rows, rng, n=10000):
    """Bootstrap the log-log slope over seed groups.

    DEVIATION from PREREG_bipartite_rate_v2.md, forced and recorded: the pre-registration said the
    groups would be resampled *jointly* across widths, which presumes every width resolves the same 32
    groups. A narrow grid does not always bracket every group's crossing (28-32 of 32 resolved here), so
    joint resampling is undefined and each width is resampled independently instead. That widens the
    interval slightly; it does not move the point estimate."""
    Fs = np.array(sorted(rows)); base = np.log(Fs)
    cols = [np.asarray(rows[F], float) for F in Fs]
    pt = np.polyfit(base, np.log([c.mean() for c in cols]), 1)[0]
    out = []
    for _ in range(n):
        m = np.array([c[rng.integers(0, c.size, c.size)].mean() for c in cols])
        if (m > 0).all():
            out.append(np.polyfit(base, np.log(m), 1)[0])
    return float(pt), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def analyze():
    R = [json.loads(l) for l in open(OUT)]
    per = {}
    for r in R:
        d = 100 * (np.array(r["crossing_groups"]) / r["baseline"] - 1)
        per.setdefault(r["graph"], {})[r["F"]] = d[np.isfinite(d)]
    for g, d in per.items():
        for F, v in d.items():
            if len(v) < 24:
                print(f"VOID: {g} F={F} resolved only {len(v)}/32 groups"); return
    if any(len(per.get(g, {})) < len(WIDTHS) for g in GRAPHS):
        print("incomplete:", {g: sorted(per.get(g, {})) for g in GRAPHS}); return
    rng = np.random.default_rng(0); res = {}
    for g in ("Q4", "rr4-n16"):
        s, lo, hi = slope_ci(per[g], rng)
        res[g] = dict(slope=s, lo=lo, hi=hi,
                      per_width={int(F): [float(v.mean()), len(v)] for F, v in sorted(per[g].items())})
        print(f"{g:9s} slope {s:+.2f} [{lo:+.2f}, {hi:+.2f}]   " +
              "  ".join(f"F={F}: {v.mean():.2f}%" for F, v in sorted(per[g].items())))
    b, nb = res["Q4"], res["rr4-n16"]
    if b["hi"] < -0.5 and b["hi"] < nb["lo"]:
        v = "SUPPORTED"
    elif (b["lo"] <= -0.5 <= b["hi"]) or not (b["hi"] < nb["lo"] or nb["hi"] < b["lo"]):
        v = "REFUTED"
    else:
        v = "INCONCLUSIVE"
    print("VERDICT:", v)
    res["verdict"] = v
    json.dump(res, open(os.path.join(ROOT, "iclr_out", "bipartite_rate_v2_verdict.json"), "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("graph", nargs="?"); ap.add_argument("F", nargs="?", type=int)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze()
    else:
        G = GRAPHS[a.graph]
        hi = 1.0 + 4.0 * PRED[(a.graph, a.F)] / 100.0        # resolution matched to the expected signal
        run(a.graph, np.asarray(nx.to_numpy_array(G, nodelist=sorted(G.nodes()))), a.F, 2560, 4, 32,
            0.995, hi, 48, "tanh", a.device, OUT, SEEDS)
