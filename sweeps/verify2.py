#!/usr/bin/env python3
"""
Are the crossing / no-crossing determinations statistically significant?

Every binary "crossing / NONE" call so far was made on a single point estimate of
max chi* with NO error bar -- while the resolvability analysis separately showed
that 95-97% of the level set is unresolved at one standard error. The values that
retired the mechanism claim (softsign -0.018 vs arctan +0.017) sit well inside
that band. So the refutation may be an artifact of insufficient power, not a
result.

This run puts bootstrap CIs on max chi* for the cells that decided each claim:

  V1  ACTIVATIONS  tanh / sublinear / softsign / arctan / erf at F=6 on the
                   graph-active ray. If their CIs overlap, the activation
                   comparison is INCONCLUSIVE and the mechanism claim was
                   retired on insufficient evidence.
  V2  WIDTH        F=4 vs F=6. Does the phase-map threshold survive CIs?
  V3  GRAPHS       three graphs from G1. Are the 17/17 crossings significant,
                   or is max chi* indistinguishable from zero?

A crossing is called SIGNIFICANT only if the CI for max chi* excludes zero.

Usage:  python verify2.py --out verify2.json [--procs 72]
"""
import argparse, importlib.util, json, os, sys, types
from functools import partial
from multiprocessing import Pool

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if ("matplotlib" not in sys.modules
        and importlib.util.find_spec("matplotlib") is None):
    _m = types.ModuleType("matplotlib"); _m.use = lambda *a, **k: None
    _p = types.ModuleType("matplotlib.pyplot")
    _p.style = types.SimpleNamespace(use=lambda *a, **k: None)
    _m.pyplot = _p
    sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = _m, _p

import linear_boundary as lb
from sweep import graph_zoo
from sweep2 import _f

RAY, CONIC = 0.5, float(np.sqrt(0.75))


def boot(v, n_boot=10000, seed=0):
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def max_chi(pool, A, mu, L, F, S, name, groups=8, res=240):
    """max over the ray of chi*, one value per seed-group -> bootstrap CI."""
    ss = np.linspace(0.02, 3.0, res)
    sn = np.array([RAY / mu])
    vals, xs = [], []
    for g in range(groups):
        f = partial(_f, A=A, ss=ss, sn=sn, L=L, F=F, name=name, init="ones")
        fld = np.mean(pool.map(f, range(g * S, (g + 1) * S)), axis=0)[:, 0]
        vals.append(float(fld.max()))
        cr = np.where(np.diff(np.sign(fld)) != 0)[0]
        xs.append(float(ss[cr[0]]) if cr.size else np.nan)
    m, lo, hi = boot(vals)
    n_cross = int(np.sum(~np.isnan(xs)))
    return dict(chi_max=m, lo=lo, hi=hi, significant=bool(lo > 0.0),
                groups_with_crossing=n_cross, groups=groups,
                first_crossing=float(np.nanmean(xs)) if n_cross else None,
                per_group=vals)


def report(tag, d):
    sig = "SIGNIFICANT" if d["significant"] else "not significant"
    print(f"  {tag:22s} max chi* = {d['chi_max']:+.4f} "
          f"[{d['lo']:+.4f},{d['hi']:+.4f}]  {sig:15s} "
          f"crossing in {d['groups_with_crossing']}/{d['groups']} groups",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="verify2.json")
    ap.add_argument("--procs", type=int, default=72)
    a = ap.parse_args()
    pool = Pool(a.procs)
    A = next(iter(lb.load_repo_pairs().values()))[0]
    mu = float(np.max(np.linalg.eigvalsh(A)))
    out = {}

    print(f"verify2: ray sigma_n = {RAY}/mu, conic at {CONIC:.4f}, "
          f"8 seed-groups x S=32, bootstrap CIs\n", flush=True)

    print("V1  activations at F=6 -- does the mechanism comparison survive CIs?",
          flush=True)
    v1 = {}
    for name in ["tanh", "sublinear", "softsign", "arctan", "erf", "linear"]:
        v1[name] = max_chi(pool, A, mu, 160, 6, 32, name)
        report(name, v1[name])
    pairs = [("softsign", "arctan"), ("tanh", "softsign"), ("erf", "sublinear")]
    concl = []
    for x, y in pairs:
        ov = not (v1[x]["hi"] < v1[y]["lo"] or v1[y]["hi"] < v1[x]["lo"])
        concl.append(dict(pair=[x, y], overlap=ov))
        print(f"    {x} vs {y}: CIs {'OVERLAP -> indistinguishable' if ov else 'DISJOINT -> real difference'}",
              flush=True)
    out["V1"] = dict(rows=v1, comparisons=concl)

    print("\nV2  width threshold -- F=4 vs F=6", flush=True)
    v2 = {}
    for F in [4, 6, 8]:
        v2[F] = max_chi(pool, A, mu, 160, F, 32, "tanh")
        report(f"F={F}", v2[F])
    out["V2"] = v2

    print("\nV3  are the 17/17 graph crossings significant?", flush=True)
    v3 = {}
    for lab, Ag in [g for g in graph_zoo() if g[0] in
                    ("repo-close", "ER-n32", "IMDB-BINARY-1")]:
        m = float(np.max(np.linalg.eigvalsh(Ag)))
        v3[lab] = max_chi(pool, Ag, m, 160, 6, 32, "tanh")
        report(lab, v3[lab])
    out["V3"] = v3

    pool.close(); pool.join()
    n_sig = sum(1 for d in list(v1.values()) + list(v2.values()) + list(v3.values())
                if d["significant"])
    n_tot = len(v1) + len(v2) + len(v3)
    out["summary"] = f"{n_sig}/{n_tot} cells have max chi* significantly above zero"
    print(f"\n-> {out['summary']}", flush=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
