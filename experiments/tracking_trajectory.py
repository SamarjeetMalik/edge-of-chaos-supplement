#!/usr/bin/env python3
"""
tracking_trajectory.py -- how distance-tracking evolves DURING training.

Reviewer (an earlier review): "Why should initialization theory predict trained
representations?" This measures the answer directly: at several training
checkpoints (epoch 0 = init, ..., final) we recompute the Spearman |rho| between
the network's representation distance and each graph distance, on a held pool.

If spectral already leads at epoch 0 and stays ahead through training, the
init-time spectral geometry demonstrably carries over to the trained network --
consistent with the aggregation operator S being fixed by the graph, not the
weights (only sigma moves under training, not S's spectrum).

    python tracking_trajectory.py --tudir _tudata/MUTAG --seeds 42,7,13
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.trained_vignette as tv  # noqa: E402


def run(tudir, seeds, d=32, L=5, epochs=120, n_train=300, n_pool=50,
        checkpoints=(0, 5, 10, 20, 40, 80, 120)):
    data = tv.load_tu(tudir)
    import random as _r
    _r.Random(20260713).shuffle(data)
    train_data = data[:n_train]
    pool = [G for G, _ in data[:n_pool]]
    ncls = len(set(y for _, y in data))
    dists = ("spectral", "heat", "WL", "effres")
    # traj[dist][checkpoint] = list over seeds
    traj = {k: {c: [] for c in checkpoints} for k in dists}
    accs = {c: [] for c in checkpoints}
    for s in seeds:
        torch.manual_seed(s)
        model = tv.MPNN(d, L, ncls, arch="gin").to(tv.DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        lossfn = nn.CrossEntropyLoss()
        feats = [(tv._degree_feat(G, d), y) for G, y in train_data]

        def snapshot(ep):
            rhos = tv.phase_analysis(model, pool, d)
            for k in dists:
                traj[k][ep].append(abs(rhos[k]))
            with torch.no_grad():
                acc = np.mean([int(model(A, H).argmax().item() == y)
                               for (A, H), y in feats])
            accs[ep].append(float(acc))

        if 0 in checkpoints:
            snapshot(0)
        for ep in range(1, max(checkpoints) + 1):
            opt.zero_grad(); loss = 0.0
            for (A, H), y in feats:
                loss = loss + lossfn(model(A, H).unsqueeze(0),
                                     torch.tensor([y], device=tv.DEVICE))
            (loss / len(feats)).backward(); opt.step()
            if ep in checkpoints:
                snapshot(ep)

    print(f"[{os.path.basename(tudir)}] tracking |rho| vs epoch "
          f"(GIN, {len(seeds)} seeds, pool={len(pool)})")
    hdr = "epoch  " + "  ".join(f"{k:>8}" for k in dists) + "   train_acc  leader"
    print(hdr)
    out = {"dataset": os.path.basename(tudir), "checkpoints": list(checkpoints),
           "dists": list(dists), "traj": {}, "acc": {}}
    for c in checkpoints:
        means = {k: float(np.mean(traj[k][c])) for k in dists}
        leader = max(means, key=means.get)
        print(f"{c:5d}  " + "  ".join(f"{means[k]:8.3f}" for k in dists)
              + f"   {np.mean(accs[c]):8.3f}  {leader}")
        out["traj"][c] = means
        out["acc"][c] = float(np.mean(accs[c]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tudir", required=True)
    ap.add_argument("--seeds", default="42,7,13")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--checkpoints", default=None,
                    help="comma list, e.g. 0,5,10,20,40")
    a = ap.parse_args()
    print(f"[device] {tv.DEVICE}")
    kw = {"epochs": a.epochs, "n_train": a.n_train}
    if a.checkpoints:
        cps = tuple(int(c) for c in a.checkpoints.split(","))
        kw["checkpoints"] = cps
    else:
        kw["checkpoints"] = tuple(c for c in (0, 5, 10, 20, 40, 80, 120)
                                  if c <= a.epochs)
    run(a.tudir, [int(s) for s in a.seeds.split(",")], **kw)


if __name__ == "__main__":
    main()
