#!/usr/bin/env python3
"""E-g: first-sign-change audit of the zero-bias width study (pre-registered: experiments/PREREG_eg_width_audit.md).
Re-runs every cell of the MLP, 8-graph and corpus width studies on CUDA with the stored settings, storing all fields, and
compares the paper-style statistic (mean over groups of each group's first crossing) with the pooled one.

Usage: python experiments/eg_width_audit.py selftest --device cuda:0
       python experiments/eg_width_audit.py run {mlp,graphs8,corpus} --device cuda:0
       python experiments/eg_width_audit.py analyze
"""
import argparse, json, math, os, sys, time
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
import gpu_field as GF                                       # noqa: E402
from gpu_field import gpu_field, first_cross_interp, boot    # noqa: E402
import finite_width as FWL                                   # noqa: E402

GF.ACTS["linear"] = (lambda Z, t: Z, lambda Z, t, H: t.ones_like(Z))   # identity activation for the linear controls
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
OUT = os.path.join(ROOT, "theory_out", "eg_audit")
CQ = {16: 50.2, 48: 20.7, 128: 11.4, 256: 7.7, 512: 5.3, 1024: 3.7, 2048: 2.6}   # Table 1, exact chain


def corpus_graph(name):
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    return nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode()))


def mid_cross(ss, y):                                       # e1_width.crossings: midpoint of the first interval
    i = np.where(np.diff(np.sign(y)) != 0)[0]
    return float(0.5 * (ss[i[0]] + ss[i[0] + 1])) if i.size else float("nan")


def cells(arm):
    if arm == "mlp":
        for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "scaling_mlp.jsonl"))):
            yield dict(arm=arm, graph="mlp", A=np.array([[2.0]]), act=r["act"], F=r["F"], L=r["L"], S=r["S"],
                       grid=("rel", *r["grid"]), stored=r)
    elif arm == "graphs8":
        for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "scaling_graphs.jsonl"))):
            A = (nx.to_numpy_array(nx.random_regular_graph(4, 32, seed=7)) if r["graph"] == "rr4-n32" else corpus_graph(r["graph"]))
            yield dict(arm=arm, graph=r["graph"], A=A, act=r["act"], F=r["F"], L=r["L"], S=r["S"], grid=("rel", *r["grid"]), stored=r)
    elif arm == "corpus":
        d = json.load(open(os.path.join(ROOT, "e1_out", "e1_width.json")))
        for r in d["rows"]:
            if r["act"] == "tanh" and r["F"] in (16, 48, 128, 256):
                yield dict(arm=arm, graph=r["graph"], A=corpus_graph(r["graph"]), act="tanh", F=r["F"], L=d["L"], S=d["S"],
                           grid=("abs", 0.3, 3.0, d["res"]), stored=r)


def grid(c):
    kind, lo, hi, n = c["grid"]
    base = FWL.ray_boundary(c["F"])
    return (np.linspace(lo * base, hi * base, n) if kind == "rel" else np.linspace(lo, hi, n)), base


def fields(c, device):
    ss, _ = grid(c); mu = float(np.abs(np.linalg.eigvalsh(c["A"])).max()); sn = 1.0 / (2 * mu)
    return np.array([[gpu_field(c["A"], ss, sn, c["L"], c["F"], b * 7919 + r, act=c["act"], device=device) for r in range(c["S"])]
                     for b in SEEDS])


def path(c):
    return os.path.join(OUT, f"{c['arm']}_{c['graph']}_{c['act']}_F{c['F']}_L{c['L']}.npz")


def run(arm, device):
    os.makedirs(OUT, exist_ok=True)
    for c in cells(arm):
        if os.path.exists(path(c)):
            continue
        t = time.time(); fl = fields(c, device); ss, base = grid(c)
        np.savez(path(c), fields=fl, ss=ss, base=base, secs=time.time() - t)
        print(f"{arm} {c['graph']} {c['act']} F={c['F']} L={c['L']}: {fl.shape} in {time.time() - t:.0f} s", flush=True)


def selftest(device):
    """The field routine used here must reproduce E-f's stored Q4 group-42 first crossing bit-exactly."""
    A = np.asarray(nx.to_numpy_array(nx.hypercube_graph(4), nodelist=sorted(nx.hypercube_graph(4).nodes())))
    base = FWL.ray_boundary(512); ss = np.linspace(0.98 * base, 1.15 * base, 48); sn = 1.0 / (2 * float(np.abs(np.linalg.eigvalsh(A)).max()))
    fld = np.mean([gpu_field(A, ss, sn, 2560, 512, 42 * 7919 + r, act="tanh", device=device) for r in range(4)], axis=0)
    got = first_cross_interp(ss, fld)
    want = next(json.loads(l) for l in open(os.path.join(ROOT, "iclr_out", "bipartite_v3.jsonl")) if json.loads(l)["graph"] == "Q4")["crossing_groups"][0]
    ok = got == want
    print(f"selftest: {got!r} vs stored {want!r} -> {'PASS' if ok else 'FAIL'}")
    lin = gpu_field(np.array([[2.0]]), np.array([0.8, 0.95]), 0.25, 60, 16, 1, act="linear", device=device)
    print(f"linear branch smoke: {lin}")
    sys.exit(0 if ok else 1)


def stats(c):
    d = np.load(path(c)); fl, ss, base = d["fields"], d["ss"], float(d["base"])
    loc = mid_cross if c["arm"] == "corpus" else first_cross_interp
    grp = fl.mean(1); per = np.array([loc(ss, y) for y in grp])
    pct = lambda x: 100 * (x / base - 1)
    paper = boot(pct(per))
    pooled = pct(loc(ss, grp.mean(0)))
    rng = np.random.default_rng(0); bs = [loc(ss, grp[rng.integers(0, len(grp), len(grp))].mean(0)) for _ in range(4000)]
    bs = pct(np.array([b for b in bs if np.isfinite(b)]))
    st = c["stored"]; stored = st.get("disp_pct", pct(st["crossing"]) if "crossing" in st else None)
    nsc = [int((np.diff(np.sign(y)) != 0).sum()) for y in grp]
    return dict(arm=c["arm"], graph=c["graph"], act=c["act"], F=c["F"], L=c["L"], stored=stored, paper=paper,
                pooled=[float(pooled), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs.size else [float(pooled)] * 3,
                groups_multi=int(sum(n > 1 for n in nsc)), max_changes=int(max(nsc)))


def analyze():
    R = [stats(c) for arm in ("mlp", "graphs8", "corpus") for c in cells(arm) if os.path.exists(path(c))]
    for r in R:
        if r["arm"] != "corpus":
            print(f"{r['arm']:7s} {r['graph']:14s} {r['act']:6s} F={r['F']:5d} L={r['L']:5d} stored {r['stored']:6.2f} | paper-style "
                  f"{r['paper'][0]:6.2f} [{r['paper'][1]:.2f},{r['paper'][2]:.2f}] | groups>1: {r['groups_multi']}/8 | pooled "
                  f"{r['pooled'][0]:6.2f} [{r['pooled'][1]:.2f},{r['pooled'][2]:.2f}]")
    V = {}
    lin = [r for r in R if r["act"] == "linear"]
    V["linear_void"] = [f"{r['arm']}:{r['graph']}:F{r['F']}" for r in lin if abs(r["pooled"][0]) > 0.5]
    # (ii) and (iii): MLP
    M = {(r["F"], r["L"]): r for r in R if r["arm"] == "mlp" and r["act"] == "tanh"}
    if M:
        deep = [M[(F, 2560)] for F in (16, 48, 128, 256, 512, 1024) if (F, 2560) in M]
        V["ii_pooled_contains_Cq"] = sum(r["pooled"][1] <= CQ[r["F"]] <= r["pooled"][2] for r in deep)
        V["ii_paper_contains_Cq"] = sum(r["paper"][1] <= CQ[r["F"]] <= r["paper"][2] for r in deep)
        V["ii_pooled_below_Cq"] = sum(r["pooled"][0] < CQ[r["F"]] for r in deep)
        V["ii_stands"] = V["ii_pooled_below_Cq"] >= 4
        V["iii_violations"] = [F for F in (16, 48, 128, 256, 512, 1024)
                               if (F, 160) in M and (F, 2560) in M and M[(F, 2560)]["pooled"][2] < M[(F, 160)]["pooled"][1]]
        V["iii_stands"] = not V["iii_violations"]
        for r in deep:
            print(f"  MLP L=2560 F={r['F']:5d}: C_q {CQ[r['F']]:5.1f} | paper-style {r['paper'][0]:5.2f} | pooled {r['pooled'][0]:5.2f} "
                  f"[{r['pooled'][1]:.2f},{r['pooled'][2]:.2f}]")
    # (i) and (iv): corpus
    C = [r for r in R if r["arm"] == "corpus"]
    if len(C) == 96:
        widths = [16, 48, 128, 256]; graphs = sorted({r["graph"] for r in C})
        D = {k: np.full((len(graphs), 4), np.nan) for k in ("pooled", "paper")}
        for r in C:
            D["pooled"][graphs.index(r["graph"]), widths.index(r["F"])] = r["pooled"][0]
            D["paper"][graphs.index(r["graph"]), widths.index(r["F"])] = r["paper"][0]
        lx = np.log(widths); rng = np.random.default_rng(0)
        for k in ("paper", "pooled"):
            X = D[k]
            if not np.isfinite(X).all():
                V[f"i_{k}"] = "unresolved cells"; continue
            pt = float(np.polyfit(lx, np.log(X.mean(0)), 1)[0])
            bsl = [np.polyfit(lx, np.log(X[i].mean(0)), 1)[0] for i in rng.integers(0, len(graphs), (10000, len(graphs)))]
            V[f"i_{k}"] = [pt, float(np.percentile(bsl, 2.5)), float(np.percentile(bsl, 97.5))]
            V[f"means_{k}"] = X.mean(0).tolist()
            print(f"  corpus {k:6s}: means " + " ".join(f"F{F}:{m:.2f}" for F, m in zip(widths, X.mean(0)))
                  + f" | exponent {pt:+.3f} [{V[f'i_{k}'][1]:+.3f}, {V[f'i_{k}'][2]:+.3f}]")
        e = V.get("i_pooled")
        if isinstance(e, list):
            V["i_stands"] = e[1] <= -0.5 <= e[2] and not (e[1] <= -1 <= e[2]); V["i_moved"] = abs(e[0] + 0.54) > 0.05
            import width_models as WM
            X = D["pooled"]; se = np.array([np.std([X[i, j].mean() for i in rng.integers(0, len(graphs), (2000, len(graphs)))])
                                            for j in range(4)])
            fits = WM.fit(np.array(widths, float), X.mean(0), se, np.array([WM.closure(F) for F in widths]))
            w = {k: fits[k]["wsse"] for k in ("F^-1/2", "F^-1", "F^-1/3", "1/logF")}
            V["iv_wsse"] = w; V["iv_stands"] = all(w[k] >= 3 * w["F^-1/2"] for k in ("F^-1", "F^-1/3", "1/logF"))
            print("  laws (weighted SSE, pooled): " + ", ".join(f"{k} {v:.1f}" for k, v in w.items()))
    stands = [V.get(k) for k in ("i_stands", "ii_stands", "iii_stands", "iv_stands")]
    outside = [f"{r['arm']}:{r['graph']}:F{r['F']}:L{r['L']}" for r in R if r["act"] == "tanh"
               and not (r["paper"][1] <= r["pooled"][0] <= r["paper"][2])]
    if V["linear_void"]:
        outcome = "VOID (linear control) for " + ", ".join(V["linear_void"])
    elif None in stands:
        outcome = "INCOMPLETE"
    elif not all(stands):
        outcome = "CLAIM CHANGED"
    elif outside or V.get("i_moved"):
        outcome = "ESTIMATES MOVED"
    else:
        outcome = "CLEAN"
    V["pooled_outside_paper_ci"] = outside; V["outcome"] = outcome
    print(f"\n(i) {V.get('i_stands')} moved={V.get('i_moved')} | (ii) {V.get('ii_stands')} (pooled contains C_q in "
          f"{V.get('ii_pooled_contains_Cq')}/6, paper-style {V.get('ii_paper_contains_Cq')}/6) | (iii) {V.get('iii_stands')} | "
          f"(iv) {V.get('iv_stands')}\npooled outside paper-style CI: {len(outside)} cells\nOUTCOME: {outcome}")
    json.dump(dict(rows=R, verdicts=V), open(os.path.join(ROOT, "theory_out", "eg_audit_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "run", "analyze"]); ap.add_argument("arm", nargs="?")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"selftest": lambda: selftest(a.device), "run": lambda: run(a.arm, a.device), "analyze": analyze}[a.mode]()
