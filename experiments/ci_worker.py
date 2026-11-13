#!/usr/bin/env python3
"""
ci_worker.py -- one the cluster GPU worker for the across-seed tracking CIs.

Env: WID (worker index), NW (num workers), GPU (cuda index). Each worker takes
jobs[WID::NW] from the seed x dataset x arch grid, retrains, and appends the
distance-tracking Spearman dict per job to ci_w{WID}.jsonl. Aggregate across
seeds afterwards for mean +/- 95% CI.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GPU", "0")
import json
import sys

ROOT = "$ENV_ROOT/project"
sys.path.insert(0, ROOT)
import torch  # noqa: E402
import experiments.trained_vignette as tv  # noqa: E402

WID = int(os.environ["WID"]); NW = int(os.environ.get("NW", "5"))
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
DS = [("MUTAG", 0), ("PROTEINS", 0), ("NCI1", 800), ("ENZYMES", 0),
      ("PTC_MR", 0), ("IMDB-BINARY", 0), ("IMDB-MULTI", 0)]
ARCH = ["gin", "gcn", "sage"]
JOBS = [(s, ds, cap, a) for s in SEEDS for (ds, cap) in DS for a in ARCH]

out = open(os.path.join(ROOT, f"ci_w{WID}.jsonl"), "a")
for (s, ds, cap, a) in JOBS[WID::NW]:
    data = tv.load_tu(os.path.join(ROOT, "_tudata", ds))
    if cap and len(data) > cap:
        import random as _r
        _r.Random(20260713).shuffle(data); data = data[:cap]
    torch.manual_seed(s)
    n_classes = len(set(y for _, y in data))
    model = tv.MPNN(32, 5, n_classes, arch=a).to(tv.DEVICE)
    tv.train(model, data, 32, epochs=200)
    rhos = tv.phase_analysis(model, [G for G, _ in data[:40]], 32)
    out.write(json.dumps({"seed": s, "dataset": ds, "arch": a, "rhos": rhos}) + "\n")
    out.flush()
    print(f"[w{WID}] {ds}/{a}/seed{s}: spectral={rhos.get('spectral'):.3f}", flush=True)
print(f"[w{WID}] DONE", flush=True)
