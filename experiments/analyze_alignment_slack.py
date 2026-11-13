#!/usr/bin/env python3
r"""R6: does the state-tangent alignment predict the certificate slack?

The alignment is the obstruction to the per-step factorization that would prove
Conjecture 1. If it also PREDICTS how much slack a cell has, it is a mechanism;
if it does not, it is a structural obstruction that happens not to vary usefully.
Either answer is worth reporting; the review asked for the scatter either way.

The join was previously impossible: alignment was measured on graph_zoo()'s 17
graphs and the certificate on the first 40 of e8_corpus.json, and the two label
sets share nothing. theory/state_tangent_alignment.py now takes --corpus, so both
sit on the same graphs.

Note the shapes differ: alignment is per-GRAPH, slack is per-(graph, activation),
so each alignment value is broadcast across 5 cells. Correlations are reported
both per-cell and per-graph (slack averaged within a graph) because the per-cell
version has an inflated n.

Usage:  python experiments/analyze_alignment_slack.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def boot_corr(x, y, n_boot=10000, seed=0):
    r = np.random.default_rng(seed)
    n = len(x)
    out = []
    for _ in range(n_boot):
        i = r.integers(0, n, n)
        if np.std(x[i]) < 1e-15 or np.std(y[i]) < 1e-15:
            continue
        out.append(np.corrcoef(x[i], y[i])[0, 1])
    out = np.array(out)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    al = json.load(open(os.path.join(_ROOT, "theory_out",
                                     "state_tangent_alignment_e8.json")))
    ce = json.load(open(os.path.join(_ROOT, "theory_out",
                                     "quenched_bound_certificate.json")))
    A = {r["graph"]: r for r in al["rows"]}
    cells = [r for r in ce["rows"] if r["graph"] in A]
    print(f"alignment graphs {len(A)}, certificate cells {len(ce['rows'])}, "
          f"joined {len(cells)}")
    if not cells:
        print("EMPTY JOIN -- corpora still disjoint")
        return 1

    g = sorted({c["graph"] for c in cells})
    print(f"joined graphs: {len(g)}")
    x = np.array([A[c["graph"]]["mean"] for c in cells])
    y = np.array([c["slack"] for c in cells])
    mu = np.array([c["mu_max"] for c in cells])
    print(f"alignment range over joined graphs: [{x.min():.4f}, {x.max():.4f}] "
          f"(spread {100*(x.max()/x.min()-1):.0f}%)")
    print(f"slack range: [{y.min():.4f}, {y.max():.4f}]")

    r_cell = float(np.corrcoef(x, y)[0, 1])
    lo, hi = boot_corr(x, y)
    print(f"\nper-cell  (n={len(x)}): corr(alignment, slack) = {r_cell:+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}]")

    xg = np.array([A[k]["mean"] for k in g])
    yg = np.array([np.mean([c["slack"] for c in cells if c["graph"] == k])
                   for k in g])
    r_graph = float(np.corrcoef(xg, yg)[0, 1])
    lo2, hi2 = boot_corr(xg, yg)
    print(f"per-graph (n={len(g)}): corr(alignment, mean slack) = {r_graph:+.3f} "
          f"[{lo2:+.3f}, {hi2:+.3f}]")

    # mu_max is the known confound: slack already correlates with it at -0.401.
    r_mu = float(np.corrcoef(mu, y)[0, 1])
    r_am = float(np.corrcoef(x, mu)[0, 1])
    print(f"\nconfound check: corr(mu_max, slack) = {r_mu:+.3f}, "
          f"corr(alignment, mu_max) = {r_am:+.3f}")
    # partial correlation of alignment with slack, controlling for mu_max
    denom = np.sqrt(max((1 - r_am ** 2) * (1 - r_mu ** 2), 1e-300))
    r_part = (r_cell - r_am * r_mu) / denom
    print(f"partial corr(alignment, slack | mu_max) = {r_part:+.3f}")

    resolved = "YES" if (lo2 > 0 or hi2 < 0) else "NO"
    print(f"\nper-graph correlation resolved (CI excludes 0): {resolved}")
    if resolved == "NO":
        print("=> The alignment does NOT predict the slack. It is the obstruction to")
        print("   the factorization -- that much is proved -- but it is structural,")
        print("   not predictive: it barely varies across graphs while the slack")
        print("   varies a great deal. Reported as a null.")
    else:
        print("=> The alignment DOES track the slack; report the relationship with")
        print("   the mu_max confound controlled.")

    out = os.path.join(_ROOT, "theory_out", "alignment_vs_slack.json")
    json.dump(dict(n_cells=len(x), n_graphs=len(g), r_cell=r_cell,
                   ci_cell=[lo, hi], r_graph=r_graph, ci_graph=[lo2, hi2],
                   r_mu_slack=r_mu, r_align_mu=r_am, r_partial=r_part,
                   align_min=float(x.min()), align_max=float(x.max())),
              open(out, "w"), indent=1)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
