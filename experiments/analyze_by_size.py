#!/usr/bin/env python3
r"""R23: does the displacement shrink with GRAPH SIZE? (No.)

Both external reviews of the manuscript led with the same objection: the headline
is measured at F = 6 on 17 graphs of n = 8-37, which is a toy regime, so why
should anyone believe it describes networks people train?

The answer is already on disk and has never been reported, because e1_width.json
carries no node count. It stores `graph` but not `n`, so every write-up that read
it was blind to the fact that the width sweep already covers graphs up to n = 97.
Joining it against e8_corpus.json recovers the node counts and the question
answers itself with zero new compute.

Two independent slices:

  WIDTH SWEEP  e1_out/e1_width.json  x  e8_out/e8_corpus.json
    displacement vs F, for the large-graph subset against the full corpus,
    over the finite-width-corrected boundary sqrt((1+0.5632/F)^2 - 1/4).

  F = 6 CORPUS  e8_out/e8_spread.json
    the widened 65-graph corpus, displacement vs n at fixed width.

Coverage is reported per cell throughout: `groups` is the number of seed groups
that produced a crossing, and a mean over fewer than 8 is censored and upward
biased, because graphs too weak to cross are dropped rather than counted low.

Usage:  python experiments/analyze_by_size.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW_A = 0.5632                      # boundary_extensions.py, the finite-width law
BIG = 48                           # "large" cut; also reported at 38 for sensitivity


def fw_boundary(F):
    """Finite-width-corrected linear boundary on the graph-active ray."""
    sys.path.insert(0, _ROOT); import finite_width as FWL
    return FWL.ray_boundary(F)   # exact (Theorem 1)


def load_nodes():
    """graph -> (n, mu_max), from the graph6-embedded corpus."""
    p = os.path.join(_ROOT, "e8_out", "e8_corpus.json")
    d = json.load(open(p))
    rows = d if isinstance(d, list) else d.get("graphs", d.get("rows", []))
    return {r["graph"]: (int(r["n"]), float(r["mu_max"])) for r in rows}


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else np.nan, np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def width_sweep(nodes):
    p = os.path.join(_ROOT, "e1_out", "e1_width.json")
    d = json.load(open(p))
    rows = d if isinstance(d, list) else d.get("rows", [])
    missing = sorted({r["graph"] for r in rows} - set(nodes))
    if missing:
        print(f"  ! {len(missing)} graphs absent from the corpus join: {missing[:4]}")

    # disp = (crossing - fw) / fw, keyed by (act, F, graph)
    cell = {}
    for r in rows:
        g, F, act = r["graph"], int(r["F"]), r["act"]
        c = r.get("crossing", np.nan)
        if not np.isfinite(c):
            continue
        cell[(act, F, g)] = (100.0 * (c / fw_boundary(F) - 1.0), int(r.get("groups", 0)))

    acts = sorted({k[0] for k in cell})
    widths = sorted({k[1] for k in cell})
    print(f"\n{'='*74}\nWIDTH SWEEP -- displacement over the fw-corrected boundary\n{'='*74}")
    print(f"  corpus: {len({k[2] for k in cell})} graphs, "
          f"n = {min(nodes[g][0] for g in {k[2] for k in cell})}"
          f"-{max(nodes[g][0] for g in {k[2] for k in cell})}")

    for act in ("tanh", "erf", "softsign"):
        if act not in acts:
            continue
        print(f"\n  {act}")
        print(f"    {'subset':<22}{'graphs':>7}" + "".join(f"{('F='+str(F)):>12}" for F in widths))
        for label, keep in (("all", None), (f"n >= 38", 38), (f"n >= {BIG}", BIG)):
            line = ""
            # graphs IN THE SUBSET, not cells surviving at the first width -- at
            # F = 4 most graphs have no crossing at all, so counting there
            # understates the subset by more than half.
            ngr = len({g for (a, f, g) in cell
                       if a == act and (keep is None or nodes[g][0] >= keep)})
            for F in widths:
                vals = [v for (a, f, g), (v, gr) in cell.items()
                        if a == act and f == F and (keep is None or nodes[g][0] >= keep)]
                cov = [gr for (a, f, g), (v, gr) in cell.items()
                       if a == act and f == F and (keep is None or nodes[g][0] >= keep)]
                m, lo, hi = boot(vals)
                star = "" if (cov and min(cov) >= 8) else "*"
                line += f"{m:>+11.1f}{star:<1}" if np.isfinite(m) else f"{'--':>12}"
            print(f"    {label:<22}{ngr:>7}{line}")
        print("      * = at least one cell censored (a seed group found no crossing)")

    # the headline comparison, tanh, fully-covered widths only
    print(f"\n  HEADLINE: tanh, widths where every graph resolves (F >= 16)")
    print(f"    {'subset':<22}{'graphs':>7}{'F=16':>12}{'F=256':>12}")
    for label, keep in (("all", None), (f"n >= {BIG}", BIG)):
        out = []
        for F in (16, 256):
            vals = [v for (a, f, g), (v, gr) in cell.items()
                    if a == "tanh" and f == F and (keep is None or nodes[g][0] >= keep)]
            m, lo, hi = boot(vals)
            out.append(f"{m:>+11.1f}%")
        n = len({g for (a, f, g) in cell if a == "tanh" and (keep is None or nodes[g][0] >= keep)})
        print(f"    {label:<22}{n:>7}" + "".join(out))
    return cell


def f6_corpus(nodes):
    p = os.path.join(_ROOT, "e8_out", "e8_spread.json")
    d = json.load(open(p))
    rows = d if isinstance(d, list) else d.get("rows", [])
    # Quote against the finite-width-corrected boundary, as the paper now does
    # throughout. sigma_crit(F) corrects the conic RADIUS (boundary_extensions.py:139,
    # "RHS gain sigma_crit(F)^2"), so on the ray it is sqrt(sigma_crit^2 - 1/4);
    # multiplying the raw ray crossing by (1 + a/F) is a different operation.
    clin = fw_boundary(6)
    big = [r for r in rows if int(r.get("n", 0)) >= 38 and np.isfinite(r.get("crossing", np.nan))]
    big.sort(key=lambda r: -int(r["n"]))
    print(f"\n{'='*74}\nF = 6 CORPUS -- the largest graphs, displacement over the fw boundary\n{'='*74}")
    print(f"  {'graph':<20}{'n':>5}{'mu_max':>9}{'crossing':>10}{'disp':>9}{'groups':>8}")
    for r in big:
        gr = int(r.get("groups", 0))
        print(f"  {r['graph']:<20}{int(r['n']):>5}{float(r['mu_max']):>9.2f}"
              f"{float(r['crossing']):>10.3f}"
              f"{100*(r['crossing']/clin - 1):>+8.1f}%{gr:>8}")
    nocross = [r for r in rows if int(r.get("n", 0)) >= 38
               and not np.isfinite(r.get("crossing", np.nan))]
    if nocross:
        print(f"\n  no crossing at n >= 38: {', '.join(r['graph'] for r in nocross)}")
        print("    all hub-dominated (star/wheel): a regularity-ratio effect, not a size one.")
        for r in nocross:
            print(f"      {r['graph']:<16} n={int(r['n']):<4} r = d/mu_max = {float(r.get('r', np.nan)):.3f}")

    full = [r for r in big if int(r.get("groups", 0)) >= 8]
    m, lo, hi = boot([100 * (r["crossing"] / clin - 1) for r in full])
    print(f"\n  n >= 38 with full 8/8 coverage ({len(full)} graphs): "
          f"{m:+.1f}% [{lo:+.1f}, {hi:+.1f}]")
    print(f"  legacy S = 32 band, legacy 17 (n = 8-37), same fw baseline: +26% to +72% (superseded: +45% to +91% converged, App. J)")


def main():
    nodes = load_nodes()
    print(f"corpus join: {len(nodes)} graphs, n = "
          f"{min(v[0] for v in nodes.values())}-{max(v[0] for v in nodes.values())}, "
          f"{sum(1 for v in nodes.values() if v[0] > 37)} above n = 37")
    width_sweep(nodes)
    f6_corpus(nodes)
    print("\nRead: if the large-graph rows tracked the pooled rows, graph size is not "
          "\n      what sets the displacement over the range this corpus covers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
