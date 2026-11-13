#!/usr/bin/env python3
"""T3 Perron test; pre-registration experiments/PREREG_t3_perron.md. Estimator: t3_weighted_probe.run, unchanged."""
import os, sys, json, math, numpy as np, networkx as nx
from multiprocessing import Pool
from functools import partial
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory")); sys.path.insert(0, ROOT)
from t3_weighted_probe import run

NAMES = ["star-n16", "star-n40", "doublestar-24-24", "ENZYMES-g5", "NCI1-g2", "ba-n48-m1", "randtree-n48"]
SEEDS = list(range(5000, 5512)); Z = 2.73

def main():
    corpus = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    graphs = [(n, nx.to_numpy_array(nx.from_graph6_bytes(corpus[n]["g6"].encode()))) for n in NAMES]
    graphs.append(("star-n64", nx.to_numpy_array(nx.star_graph(63))))
    out, verdict = [], "SUPPORTED"
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for name, A in graphs:
            ev, V = np.linalg.eigh(A); k = int(np.argmax(np.abs(ev))); mu = abs(ev[k]); e = V[:, k] ** 2
            f = partial(run, A=A, sn=1 / (2 * mu), L=160, F=6)
            R = pool.map(partial(f, act="tanh"), SEEDS); Rl = pool.map(partial(f, act="identity"), SEEDS)
            base = np.array([r[0] for r in R]) - np.array([r[0] for r in Rl])
            m = np.mean([r[1] for r in R], 0); w = np.mean([r[2] for r in R], 0)
            row = dict(graph=name, n=int(A.shape[0]), hub_mass=float(e.max()))
            for kname, val in (("perron", (e * m).sum()), ("tangent", (w * m).sum()), ("uniform", m.mean())):
                s = base - 0.5 * math.log(val); mm, se = float(s.mean()), float(s.std(ddof=1) / math.sqrt(len(s)))
                row[kname] = dict(mean=mm, se=se, lo=mm - Z * se, hi=mm + Z * se)
            p = row["perron"]; status = "VIOLATED" if p["lo"] > 0 else ("tight" if p["hi"] >= 0 else "holds")
            if status == "VIOLATED":
                verdict = "FALSIFIED"
            row["status"] = status; out.append(row)
            print(f"{name:18s} n={row['n']:3d} hub e^2={row['hub_mass']:.3f}  perron {p['mean']:+.4f} [{p['lo']:+.4f},{p['hi']:+.4f}] {status:8s}"
                  f" | tangent {row['tangent']['mean']:+.4f}  uniform {row['uniform']['mean']:+.4f}", flush=True)
    print("VERDICT:", verdict)
    json.dump(dict(rows=out, verdict=verdict), open(os.path.join(ROOT, "theory_out", "t3_perron_test.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
