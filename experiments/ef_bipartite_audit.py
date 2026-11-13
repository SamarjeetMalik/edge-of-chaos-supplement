#!/usr/bin/env python3
"""E-f: first-sign-change audit of the confirmed bipartite tests (pre-registered: experiments/PREREG_ef_bipartite_audit.md).
Re-runs each graph with the registered settings on CUDA, storing all 128 single-realization fields, then compares the
paper-style statistic (mean over groups of each group's first sign change) with the pooled one.

Usage: python experiments/ef_bipartite_audit.py run GRAPH [GRAPH ...] --device cuda:7
       python experiments/ef_bipartite_audit.py analyze
"""
import argparse, json, math, os, sys, time
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
from gpu_field import gpu_field, first_cross_interp, boot  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
         157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
F, L, S = 512, 2560, 4
REG, IRR = (0.98, 1.15, 48), (0.98, 1.22, 64)
STORED = {"Q4": "bipartite_v3.jsonl", "C16": "bipartite_v3.jsonl", "rr4-n16": "bipartite_followup_v2.jsonl",
          "C15": "bipartite_followup_v2.jsonl", "NCI1-g2": "bipartite_irregular.jsonl", "NCI1-g1": "bipartite_irregular.jsonl",
          "PTC_MR-g1": "bipartite_irregular.jsonl", "MUTAG-g2": "bipartite_irregular.jsonl"}


def graph(name):
    if name == "Q4": return nx.hypercube_graph(4), REG
    if name == "C16": return nx.cycle_graph(16), REG
    if name == "C15": return nx.cycle_graph(15), REG
    if name == "rr4-n16": return nx.random_regular_graph(4, 16, seed=7), REG
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    return nx.from_graph6_bytes(G[name]["g6"].encode()), IRR


def run(name, device):
    import finite_width as FWL
    G, (lo, hi, npts) = graph(name)
    A = np.asarray(nx.to_numpy_array(G, nodelist=sorted(G.nodes())))
    mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 1.0 / (2 * mu)
    base = FWL.ray_boundary(F); ss = np.linspace(lo * base, hi * base, npts)
    t = time.time()
    fields = np.array([[gpu_field(A, ss, sn, L, F, b * 7919 + r, act="tanh", device=device) for r in range(S)] for b in SEEDS])
    np.savez(os.path.join(ROOT, "theory_out", f"ef_audit_{name}.npz"), fields=fields, ss=ss, base=base, secs=time.time() - t)
    print(f"{name}: {fields.shape} fields in {time.time() - t:.0f} s", flush=True)   # no outcome printed while running


def sign_changes(y):
    return int((np.diff(np.sign(y)) != 0).sum())


def stats(name):
    d = np.load(os.path.join(ROOT, "theory_out", f"ef_audit_{name}.npz"))
    fl, ss, base = d["fields"], d["ss"], float(d["base"])
    grp = fl.mean(1)                                                    # (32, npts)
    per = np.array([first_cross_interp(ss, y) for y in grp])
    paper = boot(100 * (per / base - 1))
    stored = next(json.loads(l) for l in open(os.path.join(ROOT, "iclr_out", STORED[name])) if json.loads(l).get("graph") == name)
    sp = np.array(stored["crossing_groups"], float)
    both = np.isfinite(sp) & np.isfinite(per)
    repro = float(np.max(np.abs(per[both] / sp[both] - 1))) if both.any() else float("nan")
    pooled_field = grp.mean(0); pc = 100 * (first_cross_interp(ss, pooled_field) / base - 1)
    rng = np.random.default_rng(0); bs = []
    for _ in range(4000):
        y = grp[rng.integers(0, 32, 32)].mean(0); c = first_cross_interp(ss, y)
        if np.isfinite(c): bs.append(100 * (c / base - 1))
    return dict(graph=name, paper=paper, stored=[stored["disp_pct"], stored["lo"], stored["hi"]], repro_max_rel=repro,
                stored_platform=stored.get("platform"), group_sign_changes=[sign_changes(y) for y in grp],
                pooled=[float(pc), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                pooled_sign_changes=sign_changes(pooled_field), boot_finite=len(bs))


def analyze():
    R = {n: stats(n) for n in STORED if os.path.exists(os.path.join(ROOT, "theory_out", f"ef_audit_{n}.npz"))}
    for r in R.values():
        m = np.array(r["group_sign_changes"])
        print(f"{r['graph']:10s} paper-style {r['paper'][0]:5.2f} [{r['paper'][1]:.2f}, {r['paper'][2]:.2f}]  stored {r['stored'][0]:5.2f}"
              f"  repro {r['repro_max_rel']:.1e}  groups >1 sign change: {(m > 1).sum()}/32 (max {m.max()})"
              f"  | pooled {r['pooled'][0]:5.2f} [{r['pooled'][1]:.2f}, {r['pooled'][2]:.2f}], {r['pooled_sign_changes']} sign change(s)")
    if len(R) < 8:
        print("incomplete:", [n for n in STORED if n not in R]); return
    P = {n: r["pooled"] for n, r in R.items()}
    inside = lambda x, ci: ci[1] <= x <= ci[2]
    # v3 qualitative and quantitative
    if any(inside(P[b][0], P[p]) for b, p in (("Q4", "rr4-n16"), ("C16", "C15"))): v3q = "FALSIFIED"
    elif all(P[b][2] < 2.66 for b in ("Q4", "C16")) and all(P[p][1] > 2.66 for p in ("rr4-n16", "C15")): v3q = "SUPPORTED"
    else: v3q = "INCONCLUSIVE"
    v3n = "SUPPORTED" if all(inside(0.92, P[b]) for b in ("Q4", "C16")) else "REFUTED"
    irr = []
    for b, p in (("NCI1-g2", "NCI1-g1"), ("PTC_MR-g1", "MUTAG-g2")):
        irr.append("REFUTED" if inside(P[b][0], P[p]) else
                   "SUPPORTED" if P[b][2] < P[p][0] and P[b][0] <= 0.5 * P[p][0] else "INCONCLUSIVE")
    irrv = "REFUTED" if "REFUTED" in irr else "SUPPORTED" if all(x == "SUPPORTED" for x in irr) else "INCONCLUSIVE"
    changed = [k for k, old, new in (("v3 qualitative", "SUPPORTED", v3q), ("v3 quantitative", "REFUTED", v3n),
                                      ("irregular", "SUPPORTED", irrv)) if old != new]
    moved = [n for n, r in R.items() if not inside(r["pooled"][0], r["paper"]) or r["pooled_sign_changes"] != 1]
    outcome = "VERDICT CHANGED" if changed else ("ESTIMATES MOVED" if moved else "CLEAN")
    print(f"\nv3 qualitative {v3q} (was SUPPORTED) | v3 quantitative {v3n} (was REFUTED) | irregular {irrv} {irr} (was SUPPORTED)")
    print(f"OUTCOME: {outcome}" + (f"; changed: {changed}" if changed else "") + (f"; moved: {moved}" if moved else ""))
    json.dump(dict(rows=R, v3_qualitative=v3q, v3_quantitative=v3n, irregular=irrv, irregular_pairs=irr,
                   outcome=outcome, changed=changed, moved=moved),
              open(os.path.join(ROOT, "theory_out", "ef_audit_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyze"]); ap.add_argument("graphs", nargs="*")
    ap.add_argument("--device", default="cuda:7")
    a = ap.parse_args()
    if a.mode == "run":
        for g in a.graphs:
            run(g, a.device)
    else:
        analyze()
