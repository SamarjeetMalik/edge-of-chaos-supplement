#!/usr/bin/env python3
"""E2 step 6 (2026-09-19): converge the 65-graph E8 corpus crossings and re-run E8's OWN regression on them.
POST HOC by construction: the E8 pre-registered verdict (FAIL, R^2 = 0.179 for r against a 0.60 gate) stands
whatever this finds. The question is only whether noise-biased targets drove it.

Estimator: e8_spread._one (growth_field, sat = 1, H0 = ones, sigma_b = 0), graph-active ray
sigma_n = 1/(2 mu), sigma_s = linspace(0.3, 3.0, 100), F = 6, L = 160. It starts from E8's own 64
realizations (seeds base*7919 + r, 8 bases x 8) and first checks that their 8 group first-crossings reproduce
the stored crossing. The rule is the same as step 4, fixed before running: add realizations, doubling S, until
the pooled field changes sign EXACTLY ONCE, capped at 4096; the crossing is that change, interpolated. A graph
with no sign change at the cap is recorded as non-crossing. The regression is e8_spread.regress, unchanged."""
import os, sys, json, math, numpy as np
from multiprocessing import Pool
from functools import partial
import networkx as nx
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "experiments"), ROOT, os.path.join(ROOT, "log_paper"), os.path.join(ROOT, "sweeps")):
    sys.path.insert(0, p)
import e8_spread as E8

def fc(ss, y):
    i = np.where(np.diff(np.sign(y)) != 0)[0]
    return [float(ss[k] - y[k] * (ss[k + 1] - ss[k]) / (y[k + 1] - y[k])) for k in i]

def main():
    corpus = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    stored = {r["graph"]: r for r in json.load(open(os.path.join(ROOT, "e8_out", "e8_spread.json")))["rows"]}
    ss = np.linspace(0.3, 3.0, 100); F, L = 6, 160
    out, rows = {}, []
    with Pool(max(2, os.cpu_count() - 2)) as pool:
        for name, g in corpus.items():
            if name not in stored:
                continue
            A = nx.to_numpy_array(nx.from_graph6_bytes(g["g6"].encode()))
            mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = np.array([1.0 / (2.0 * mu)])
            f = partial(E8._one, A=A, ss=ss, sn=sn, L=L, F=F)
            orig = [b * 7919 + r for b in E8.SEEDS for r in range(8)]
            R = np.array(pool.map(f, orig))[:, :, 0]
            grp = []
            for k in range(8):
                c = E8.crossings(ss, R[8 * k: 8 * k + 8].mean(0)); grp.append(c[0] if c else float("nan"))
            repro = np.nanmean(grp) if np.isfinite(grp).any() else float("nan")
            st = stored[name]["crossing"]
            ok = (not np.isfinite(st) and not np.isfinite(repro)) or abs(repro - st) < 1e-9
            S, nxt = 64, 0
            while True:
                c = fc(ss, R.mean(0))
                if len(c) == 1 or S >= 4096:
                    break
                extra = [10_000_000 + nxt + i for i in range(S)]; nxt += S
                R = np.concatenate([R, np.array(pool.map(f, extra))[:, :, 0]]); S *= 2
            conv = c[0] if len(c) == 1 else (c[0] if c else float("nan"))
            out[name] = dict(repro_ok=bool(ok), stored=st, converged=conv, S=S, n_changes=len(c))
            row = dict(stored[name]); row["crossing"] = conv
            rows.append(row)
            print(f"{name:24s} repro={'ok' if ok else 'NO'} stored {st:.4f}  converged {conv:.4f}  (S={S}, {len(c)} change(s))", flush=True)
    reg = E8.regress(rows)
    json.dump(dict(graphs=out, regression_converged=reg), open(os.path.join(ROOT, "theory_out", "e2_step6_e8_converged.json"), "w"),
              indent=1, default=float)
    print("\nE8 regression on converged targets (POST HOC):")
    print({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()}) for k, v in reg.items()})

if __name__ == "__main__":
    main()
