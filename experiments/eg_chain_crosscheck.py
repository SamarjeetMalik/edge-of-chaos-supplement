#!/usr/bin/env python3
"""E-g cross-check (exploratory, planned in PREREG_eg_width_audit.md's companion plan): the MLP width-study cells run through the
exact two-state chain with the paper's estimator (theory/reduced_chain.paper_field, crn=True), 8 groups x 8 realizations, grid as
stored. Paper-style (mean of per-group first crossings) against pooled (crossing of the mean field). If the chain shows the same
paper-style shortfall as the network, the shortfall is the estimator's, not a network-vs-chain difference.
Usage: python experiments/eg_chain_crosscheck.py [--procs 48]   -> theory_out/eg_chain_crosscheck.json"""
import argparse, json, math, os, sys
from functools import partial
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory")); sys.path.insert(0, ROOT)
import reduced_chain as RC      # noqa: E402
import finite_width as FWL      # noqa: E402

CQ = {16: 50.2, 48: 20.7, 128: 11.4, 256: 7.7, 512: 5.3, 1024: 3.7, 2048: 2.6}


def one(seed, ss, F, L):
    return RC.paper_field(ss, F, L, 1, seed, "tanh", sb=0.0, crn=True)


def main(procs):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "iclr_out", "scaling_mlp.jsonl"))]
    out = {}
    with Pool(procs) as pool:
        for r in rows:
            if r["act"] != "tanh" or r["F"] > 1024:
                continue
            F, L = r["F"], r["L"]; base = FWL.ray_boundary(F); lo, hi, n = r["grid"]
            ss = np.linspace(lo * base, hi * base, n)
            R = np.array(pool.map(partial(one, ss=ss, F=F, L=L), [b * 7919 + k for b in RC.SEEDS for k in range(8)]))
            grp = R.reshape(8, 8, -1).mean(1); pct = lambda x: 100 * (x / base - 1)
            first = np.array([RC.first_cross_interp(ss, y) for y in grp])
            nch = [int((np.diff(np.sign(y)) != 0).sum()) for y in grp]
            row = dict(F=F, L=L, network_stored=r["disp_pct"], chain_paper=float(np.nanmean(pct(first))),
                       chain_pooled=float(pct(RC.first_cross_interp(ss, grp.mean(0)))), Cq=CQ[F], groups_multi=sum(c > 1 for c in nch))
            out[f"F{F}_L{L}"] = row
            print(f"F={F:5d} L={L:5d}  network(stored) {row['network_stored']:6.2f} | chain paper-style {row['chain_paper']:6.2f} "
                  f"pooled {row['chain_pooled']:6.2f} | C_q {CQ[F]:5.1f} | chain groups >1 change {row['groups_multi']}/8", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "eg_chain_crosscheck.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=48)
    main(ap.parse_args().procs)
