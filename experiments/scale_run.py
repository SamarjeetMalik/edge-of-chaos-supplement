#!/usr/bin/env python3
"""R30: the scale run. Registered in experiments/PREREG_scale.md on 2026-08-31.

Two corners are genuinely empty rather than merely unreported: F = 64 exists nowhere
above n = 32, and nothing at all exists above n = 97. This fills both.

CONFIRMATION, NOT DISCOVERY. analyze_by_size.py already showed from data on disk that
the displacement does not shrink with graph size over the range the corpus covers
(n >= 48 gives +30.0% at F=16 and +6.7% at F=256, against +30.6% and +6.8% pooled).
S1-S3 are registered before this ran; S2 failing low is a real scope limit on the
headline and gets reported as one.

CPU, NOT GPU, and the reason is scientific. The Q0 gate asserts bit-identical agreement
with the reference implementation (max|delta| = 0.000e+00). GPU BLAS uses a different
reduction order, so the gate would degrade to "agrees to ~1e-12", and that wording is
load-bearing in body.tex, appendix.tex and aidisclosure.tex. float32 was never a
candidate: this project has measured chi^L-amplified float32 error of 2.4 against a
float64 truth of 1e-9, three separate times.

NOTHING IS PORTED. The estimator, the field and the reference are imported verbatim from
the attached sources. A hand-copy risks an ulp of drift, and an ulp voids Q0.

PROVENANCE OF THIS FILE AND OF iclr_out/scale_run/cells.jsonl (added 2026-11-11).
Everything above this paragraph is the registered run script's own header, unchanged.
The first hosted session (84-cell grid) finished 4 cells in its 12 h limit; the
amendment of 2026-09-02 then reduced the grid to the 28 cells below. That reduced grid
was first run to completion on 2026-11-09, on 8 CPU cores, and the 28 records in
iclr_out/scale_run/cells.jsonl are the output of that run, unedited. The submitted
version of the paper did not report it.
This file differs from the script that produced those records in three places only:
  (1) _find_src() reads the sources from this directory tree instead of searching a
      mounted source bundle;
  (2) the output directory is $SCALE_OUT (default iclr_out/scale_run_rerun, so a rerun
      cannot overwrite the stored records);
  (3) the worker count is $SCALE_PROCS (default: the CPU count). Each cell seeds
      itself, so the worker count does not enter any number.
The source bundle of that run was the 2026-08-31 copy of the imported modules. They are
byte-identical to the files shipped here except induced_boundary.py, which was edited
on 2026-09-14 in three functions (sigma_s_on_ray_fw, predict_table2, report_table2).
A static call-graph check shows none of the three is reachable from the two names this
run imports from that module (ACTIVATIONS, g_critical). See PREREG_INDEX.md at the
supplement root for what has and has not been re-run from this file.
The displacement in each record is measured against the fitted finite-width linear
boundary sqrt((1 + 0.5632/F)^2 - 1/4) (the `lin` field, FW_A in r1_convergence.py),
as registered. Against the exact g_lin(F) of finite_width.py every displacement at
F = 64 would be larger by about 0.15 percentage points.
"""
import json
import os
import sys
import time

# Threads pinned BEFORE numpy loads. The hosted session gave ~4 vCPU and oversubscription
# hurts more there than on a 32-core box; every worker is single-threaded by design.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np                                          # noqa: E402
import networkx as nx                                       # noqa: E402
from multiprocessing import Pool                            # noqa: E402

def _find_src():
    """Locate the sources in this tree: experiments/ (this directory) holds the two
    runners, and the corpus is e8_out/e8_corpus.json at the root."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    corpus = os.path.join(root, "e8_out", "e8_corpus.json")
    if not (os.path.exists(os.path.join(here, "e1_width.py")) and os.path.exists(corpus)):
        raise SystemExit("sources not found: need e1_width.py next to this file and %s" % corpus)
    return here, corpus


SRC, CORPUS = _find_src()
sys.path.insert(0, SRC)

from e1_width import q0                                 # noqa: E402
from r1_convergence import _job, SEEDS                  # noqa: E402

OUT = os.environ.get("SCALE_OUT", os.path.join(os.path.dirname(SRC), "iclr_out", "scale_run_rerun"))
os.makedirs(OUT, exist_ok=True)
CKPT = os.path.join(OUT, "cells.jsonl")

# NARROWED 2026-09-02, recorded in PREREG_scale_amendment.md BEFORE this run.
# The 84-cell grid completed 4 cells in a 12 h session. F = 64 is the corner the
# registration exists for: S1 is a claim at F = 64, S2 predicts the large-n band at
# F = 64, and S3 does not depend on width. F = 128 and F = 256 were supporting
# breadth and are already reported on n >= 48 (+10.1% and +6.7%).
WIDTHS = [64]
ACTS = ["tanh", "erf"]
L, S = 160, 32                   # registered; S = 32 is not negotiable down
N_LO, N_HI = 48, 97              # the corpus band
N_BIG_LO, N_BIG_HI = 100, 200    # the band that has never been measured
PROCS = max(1, int(os.environ.get("SCALE_PROCS", os.cpu_count() or 4)))


def synthetic():
    """Six families at n in [100, 200], generated in-script so no dataset is needed.

    star and wheel are the S3 CONTROL, not filler: the registration predicts they lose
    the crossing while trees, BA, WS and ER retain it, because what removes a crossing
    is degree concentration and not size.
    """
    out = []
    mk = [("ba-n120-m3", nx.barabasi_albert_graph(120, 3, seed=42)),
          ("ws-n150-k6", nx.watts_strogatz_graph(150, 6, 0.1, seed=42)),
          ("er-n120-p05", nx.erdos_renyi_graph(120, 0.05, seed=42)),
          ("randtree-n160", nx.random_labeled_tree(160, seed=42)),
          ("star-n120", nx.star_graph(119)),
          ("wheel-n120", nx.wheel_graph(120))]
    for name, G in mk:
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        A = nx.to_numpy_array(G)
        mu = float(np.abs(np.linalg.eigvalsh(A)).max())
        g6 = nx.to_graph6_bytes(G, header=False).strip().decode()
        out.append(dict(graph=name, g6=g6, n=G.number_of_nodes(), mu_max=mu,
                        r=float(np.mean([d for _, d in G.degree()]) / mu)))
    return out


def main():
    t0 = time.time()

    # ---- Q0 first. If this is not exactly zero, no number below is usable. -------
    A0 = nx.to_numpy_array(nx.cycle_graph(8))
    dev = q0(A0, 6)
    print("Q0 bit-identity vs reference: %.3e  -> %s" % (dev, "PASS" if dev == 0.0 else "FAIL"),
          flush=True)
    assert dev == 0.0, "Q0 failed; run is void"

    corpus = json.load(open(CORPUS))["graphs"]
    band = [g for g in corpus if N_LO <= int(g["n"]) <= N_HI]
    band.sort(key=lambda g: float(g["mu_max"]))
    idx = np.linspace(0, len(band) - 1, min(8, len(band))).round().astype(int)
    picked = [band[i] for i in sorted(set(idx))]
    big = synthetic()

    graphs = [dict(graph=g["graph"], g6=g["g6"], n=int(g["n"]),
                   mu_max=float(g["mu_max"])) for g in picked] + \
             [dict(graph=g["graph"], g6=g["g6"], n=g["n"], mu_max=g["mu_max"]) for g in big]

    print("\ngraphs: %d from the corpus at n in [%d,%d], %d synthetic at n in [%d,%d]"
          % (len(picked), N_LO, N_HI, len(big), N_BIG_LO, N_BIG_HI), flush=True)
    for g in graphs:
        print("   %-16s n=%-4d mu_max=%.3f" % (g["graph"], g["n"], g["mu_max"]), flush=True)

    done = set()
    if os.path.exists(CKPT):
        for line in open(CKPT):
            try:
                r = json.loads(line)
                done.add((r["graph"], r["act"], r["F"]))
            except Exception:
                pass
        print("\nresuming: %d cells already on disk" % len(done), flush=True)

    specs = []
    for g in graphs:
        for act in ACTS:
            for F in WIDTHS:
                if (g["graph"], act, F) in done:
                    continue
                specs.append((g["g6"], g["graph"], g["mu_max"], act, F, L, S))
    # SHORTEST first, changed 2026-09-02. Longest-first is right for a grid that
    # completes and wrong for one that is truncated: it spent an entire session on the
    # four most expensive cells and returned 4 of 84. Cheapest first means a second
    # truncation costs the expensive tail rather than the whole grid.
    specs.sort(key=lambda s: len(s[0]) * s[4])
    print("\n%d cells to run on %d procs, L=%d S=%d, seeds=%d\n"
          % (len(specs), PROCS, L, S, len(SEEDS)), flush=True)

    n = 0
    with open(CKPT, "a") as fh, Pool(PROCS) as pool:
        for rec in pool.imap_unordered(_job, specs, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n += 1
            print("[%3d/%3d] %-16s %-5s F=%-4d cross=%.4f disp=%+7.1f%% groups=%d/%d  (%.0fs)"
                  % (n, len(specs), rec["graph"], rec["act"], rec["F"], rec["crossing"],
                     100 * rec["disp"], rec["groups"], rec["n_groups"], time.time() - t0),
                  flush=True)

    print("\nwrote %s (%d new cells) in %.1f min" % (CKPT, n, (time.time() - t0) / 60),
          flush=True)


if __name__ == "__main__":
    main()
