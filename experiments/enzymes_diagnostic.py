#!/usr/bin/env python3
"""
enzymes_diagnostic.py -- diagnose the ENZYMES effres-tracking outlier (0.360).

Across the 7 trained-vignette datasets, correlate the effective-resistance tracking
score with candidate drivers: trained accuracy, mean Laplacian spectral gap, mean
diameter, and the spread (CV) of pairwise effective-resistance distances. Reports
whichever driver (if any) the data supports.

    python enzymes_diagnostic.py     # prints a table + the best correlate
"""
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.trained_vignette import load_tu, _d_eff  # noqa: E402

# effres-tracking |rho| (GIN) and trained accuracy, from the sweep logs
EFFRES = {"MUTAG": 0.740, "PROTEINS": 0.737, "NCI1": 0.806, "ENZYMES": 0.360,
          "PTC_MR": 0.762, "IMDB-BINARY": 0.823, "IMDB-MULTI": 0.656}
ACC = {"MUTAG": 0.88, "PROTEINS": 0.73, "NCI1": 0.73, "ENZYMES": 0.42,
       "PTC_MR": 0.66, "IMDB-BINARY": 0.72, "IMDB-MULTI": 0.50}


def props(data, cap=200):
    gs = [G for G, _ in data[:cap]]
    gaps, diams, sizes = [], [], []
    for G in gs:
        L = nx.laplacian_matrix(G).toarray().astype(float)
        ev = np.sort(np.linalg.eigvalsh(L))
        gaps.append(ev[1])                       # algebraic connectivity (Fiedler)
        diams.append(nx.diameter(G) if nx.is_connected(G) else np.nan)
        sizes.append(G.number_of_nodes())
    # spread of effres distances over sampled pairs
    idx = [(i, j) for i in range(min(30, len(gs))) for j in range(i + 1, min(30, len(gs)))]
    de = np.array([_d_eff(gs[i], gs[j]) for i, j in idx])
    return dict(gap=float(np.nanmean(gaps)), diam=float(np.nanmean(diams)),
                size=float(np.mean(sizes)), effres_cv=float(np.std(de) / (np.mean(de) + 1e-9)))


def main():
    from scipy.stats import pearsonr
    rows = {}
    print(f"{'dataset':12s} {'effres':>7} {'acc':>5} {'gap':>6} {'diam':>6} {'size':>6} {'effresCV':>9}")
    for ds in EFFRES:
        try:
            p = props(load_tu(f"_tudata/{ds}"))
        except Exception as e:
            print(ds, "skip", str(e)[:40]); continue
        rows[ds] = p
        print(f"{ds:12s} {EFFRES[ds]:7.3f} {ACC[ds]:5.2f} {p['gap']:6.3f} "
              f"{p['diam']:6.2f} {p['size']:6.1f} {p['effres_cv']:9.3f}")
    ds_order = [d for d in EFFRES if d in rows]
    y = np.array([EFFRES[d] for d in ds_order])
    print("\nPearson r of effres-tracking vs candidate drivers (n=%d datasets):" % len(ds_order))
    for k in ["acc", "gap", "diam", "size", "effres_cv"]:
        x = np.array([rows[d][k] if k != "acc" else ACC[d] for d in ds_order])
        r, p = pearsonr(x, y)
        print(f"  {k:10s}: r={r:+.3f}  p={p:.3f}")


if __name__ == "__main__":
    main()
