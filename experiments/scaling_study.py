#!/usr/bin/env python3
"""Width x depth scaling study with MLP and linear controls (2026-09-14, review round 4).

Pre-registered questions (written before any run of this script):
  Q1  Does the displacement persist, vanish, or plateau as F -> 1024 (MLP: 2048)?
  Q2  At fixed F, does it depend on depth L (160, 640, 2560)?  A finite-depth transient
      would shrink with L; a real exponent offset would not.
  Q3  At matched F, L, is an irregular graph displaced more or less than an MLP of the same
      gain family (graph-active ray)?  Regular graphs with node-uniform input reduce exactly
      to that MLP, so "graph-coupled" is only meaningful as a difference from it.
  Q4  (added 2026-09-14 after the 8-graph F=1024 results came in ABOVE the MLP and the closure,
      and BEFORE this extension ran): at large width do irregular graphs converge to the MLP law,
      or decay more slowly? Mode "graphs2": four small TU graphs, F in {256, 1024, 2048} at
      L = 160, F = 1024 at L = 640 on two of them, linear control at F = 2048. Rule: a large-width
      graph excess is reported if, at F = 2048, the 4-graph mean's bootstrap CI lies above the MLP
      value at the same (F, L); a depth artifact is reported if the L = 640 values fall to the MLP.
  Q5  (added 2026-09-14 after ENZYMES-g7 read 2.3 / 4.5 / 5.9% at F = 256 / 1024 / 2048, i.e.
      RISING with width, and before this mode ran): is that node heterogeneity or the estimator?
      Mode "graphs3": a random 4-regular graph on 16 nodes (same size, node-uniform state, Theorem 2
      applies) at F = 1024 and 2048, and ENZYMES-g7 at F = 2048, L = 640. Rule: if rr4-n16 stays
      within the MLP interval while ENZYMES-g7 does not, attribute the large-width excess to node
      heterogeneity; if ENZYMES-g7 at L = 640 falls to the MLP value, attribute it to finite depth.
  Q6  (EXPLORATORY-DERIVED, added 2026-09-14 after seeing Spearman(F=1024 displacement, spectral
      gap) = -0.81 over 10 graphs, and before this mode ran): small spectral gap -> slow convergence
      of the tangent into the top eigenmode -> a finite-depth negative bias in the L = 160 estimate,
      which the double root amplifies at large F (crossing shift ~ sqrt(bias)). Mode "graphs4":
      NCI1-g2 (gap 0.07) and PROTEINS-g0 (gap 0.02) at F = 1024, L = 640. Rule: the hypothesis is
      supported if both fall by more than their L = 160 CI half-width toward the MLP value (3.1%);
      refuted if either stays within its L = 160 interval.
Decision rules: a displacement is "resolved" if the 95% bootstrap CI over seed groups lies
above 0; Q3 "graph effect" if the graph-minus-MLP CI excludes 0.

Estimator: the paper's (e1_width.growth_field_act, second-half log-norm average,
H0 = 1), 8 seed groups x S fields, each group's averaged curve located by LINEAR
INTERPOLATION of its first sign change on a narrow grid sigma_s in [lo, hi] x baseline(F)
with n points (the e1 grid step 0.027 was as large as the F=256 displacement itself).
Baseline: exact finite-width linear boundary sqrt(exp(log(F/2) - digamma(F/2)) - 1/4).

Usage:
  python experiments/scaling_study.py mlp     -> iclr_out/scaling_mlp.jsonl
  python experiments/scaling_study.py graphs  -> iclr_out/scaling_graphs.jsonl
"""
import json, math, os, sys, time
import numpy as np
import networkx as nx
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "sweeps"), os.path.join(ROOT, "log_paper"), os.path.join(ROOT, "experiments")):
    sys.path.insert(0, p)
from e1_width import growth_field_act, SEEDS  # noqa: E402

def fw_exact(F):
    return math.sqrt(math.exp(math.log(F / 2) - digamma(F / 2)) - 0.25)

def first_cross_interp(ss, y):
    s = np.sign(y); idx = np.where(np.diff(s) != 0)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return float(ss[i] - y[i] * (ss[i + 1] - ss[i]) / (y[i + 1] - y[i]))

def boot(v, n=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return float("nan"), float("nan"), float("nan")
    m = v[np.random.default_rng(seed).integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def field(A, act, F, L, S, lo, hi, npts):
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())
    sn = np.array([1.0 / (2.0 * mu)])
    base = fw_exact(F)
    ss = np.linspace(lo * base, hi * base, npts)
    per = []
    for b in SEEDS:
        fld = np.mean([growth_field_act(A, ss, sn, L, F, b * 7919 + r, act=act if act != "linear" else "tanh")[:, 0]
                       if act != "linear" else linear_field(A, ss, sn, L, F, b * 7919 + r)
                       for r in range(S)], axis=0)
        per.append(first_cross_interp(ss, fld))
    per = np.array(per)
    disp = 100 * (per / base - 1)
    m, l, h = boot(disp)
    return dict(F=F, L=L, S=S, act=act, baseline=base, grid=[lo, hi, npts],
                crossing_groups=per.tolist(), disp_pct=m, lo=l, hi=h,
                groups=int(np.isfinite(per).sum()))

def linear_field(A, ss, sn, L, F, seed):
    from verify import growth_field
    return growth_field(A, ss, sn, L, F, seed, sat=None)[:, 0]

def corpus_graph(name):
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    return nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode()))

def run(tag, jobs):
    out = os.path.join(ROOT, "iclr_out", f"scaling_{tag}.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line); done.add((r["graph"], r["act"], r["F"], r["L"]))
    for (gname, A, act, F, L, S, lo, hi, npts) in jobs:
        if (gname, act, F, L) in done:
            continue
        t = time.time()
        r = field(A, act, F, L, S, lo, hi, npts); r["graph"] = gname; r["secs"] = time.time() - t
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"{gname:14s} {act:6s} F={F:5d} L={L:5d} disp {r['disp_pct']:+6.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}] "
              f"groups {r['groups']}/8  {r['secs']:.0f}s", flush=True)

def main():
    mode = sys.argv[1]
    if mode == "mlp":
        A = np.array([[2.0]])
        jobs = []
        for L in (160, 640, 2560):                      # depth study first (Q2)
            for F in (16, 48, 128, 256, 512, 1024):
                hi = 1.8 if F <= 48 else 1.35
                jobs.append(("mlp", A, "tanh", F, L, 8, 0.97, hi, 64))
                if L == 160 or F in (256, 1024):
                    jobs.append(("mlp", A, "linear", F, L, 8, 0.95, 1.05, 64))
        # Note (2026-11-12, revision): this line read "4, 0.97, 1.25" in the submitted supplement, but the stored
        # F = 2048 cell of iclr_out/scaling_mlp.jsonl was produced with S = 8 and a grid ending at 1.35 (its "S"
        # and "grid" fields say so). The line now matches the stored cell and reproduces it exactly; with the old
        # values it gives 2.68% [1.94, 3.55] against the stored 2.73% [2.00, 3.80]. Two registered linear-control
        # cells that the first run never reached (MLP F = 1024, L = 2560; IMDB-BINARY-g5 F = 1024) were run for
        # the revision and appended to the stored files; they carry an "added" field.
        jobs.append(("mlp", A, "tanh", 2048, 160, 8, 0.97, 1.35, 64))   # widest point last
        run("mlp", jobs)
    elif mode == "graphs":
        names = ["DD-g3", "IMDB-BINARY-g5", "PROTEINS-g0", "NCI1-g2", "ENZYMES-g7", "ba-n48-m1", "bintree-n63", "randtree-n48"]
        rr = nx.to_numpy_array(nx.random_regular_graph(4, 32, seed=7))
        jobs = [("rr4-n32", rr, "tanh", F, 160, 4, 0.97, 1.5, 40) for F in (16, 256)]
        for F in (16, 256, 1024):
            for n in names:
                jobs.append((n, corpus_graph(n), "tanh", F, 160, 4, 0.97, 1.8 if F == 16 else 1.5, 40))
        for n in names[:2]:
            for F in (256, 1024):
                jobs.append((n, corpus_graph(n), "linear", F, 160, 4, 0.95, 1.05, 40))
        run("graphs", jobs)
    elif mode == "graphs2":
        small = ["ENZYMES-g7", "IMDB-MULTI-g5", "PTC_MR-g1", "NCI1-g2"]
        jobs = []
        for n in small:
            for F in (256, 1024, 2048):
                if F == 1024 and n in ("ENZYMES-g7", "NCI1-g2"):
                    continue  # already in scaling_graphs.jsonl
                jobs.append((n, corpus_graph(n), "tanh", F, 160, 4, 0.97, 1.4, 40))
        for n in small[:2]:
            jobs.append((n, corpus_graph(n), "tanh", 1024, 640, 4, 0.97, 1.4, 40))
        jobs.append(("ENZYMES-g7", corpus_graph("ENZYMES-g7"), "linear", 2048, 160, 4, 0.95, 1.05, 40))
        run("graphs2", jobs)
    elif mode == "graphs3":
        rr16 = nx.to_numpy_array(nx.random_regular_graph(4, 16, seed=7))
        jobs = [("rr4-n16", rr16, "tanh", F, 160, 4, 0.97, 1.4, 40) for F in (256, 1024, 2048)]
        jobs.append(("ENZYMES-g7", corpus_graph("ENZYMES-g7"), "tanh", 2048, 640, 4, 0.97, 1.4, 40))
        run("graphs3", jobs)
    elif mode == "graphs4":
        jobs = [(n, corpus_graph(n), "tanh", 1024, 640, 4, 0.97, 1.4, 40) for n in ("NCI1-g2", "PROTEINS-g0")]
        run("graphs4", jobs)

if __name__ == "__main__":
    main()
