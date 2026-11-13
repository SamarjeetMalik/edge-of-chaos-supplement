#!/usr/bin/env python3
"""
W8 -- the compact tracking table. PURE REUSE of ci_out/*.jsonl and the OGB summaries.
No new computation; this script only aggregates and applies the CI discipline.

THE CLAIM, deliberately narrow:
    rho(S) -- the graph functional the boundary law names -- is the functional that
    propagation actually follows.

Evidence: across 7 TU datasets x 3 architectures x 8 seeds, the Spearman correlation
between propagation geometry and each of four graph distances, and which distance leads.

DISCIPLINE. "Leads" is reported two ways, because they are different statements:
  * leads on the point estimate;
  * leads with DISJOINT 95% bootstrap CIs against the runner-up.
A lead of 0.003 is not a lead. This project has already been burned once by reading
point estimates as resolved (the +-0.05 marginality call that was wrong at +-0.004), and
the correction cost two valid conclusions -- so both counts are printed, always.

SCOPE. One table. No effective-resistance theorem, no distance taxonomy beyond section 3,
no oversmoothing section beyond one sentence. Widening this is exactly the over-scoping
both earlier reviews flagged.

Usage:
    python experiments/tracking_table.py --selftest
    python experiments/tracking_table.py --run [--out w8_out]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

METRICS = ["spectral", "heat", "WL", "effres"]
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
OGB_DIRS = ["out_ogb_track_s7", "out_ogb_track_s13", "out_ogb_track_s42"]


def load_cells():
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(_ROOT, "ci_out", "*.jsonl")))
            for l in open(f) if l.strip()]
    cells = {}
    for r in rows:
        cells.setdefault((r["dataset"], r["arch"]), []).append(r["rhos"])
    return rows, cells


def boot_ci(v, n_boot=10000, seed=0):
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyse(cells):
    out = []
    for (ds, arch), rs in sorted(cells.items()):
        stats = {}
        for m in METRICS:
            stats[m] = boot_ci([r[m] for r in rs])
        order = sorted(METRICS, key=lambda m: -stats[m][0])
        lead, runner = order[0], order[1]
        margin = stats[lead][0] - stats[runner][0]
        disjoint = stats[lead][1] > stats[runner][2]
        out.append(dict(dataset=ds, arch=arch, n_seeds=len(rs), stats=stats,
                        lead=lead, runner=runner, margin=margin, disjoint=disjoint))
    return out


def run(outdir):
    rows, cells = load_cells()
    print("=== W8 tracking table (pure reuse) ===")
    print(f"    {len(rows)} rows = {len(cells)} cells x {len(rows)//len(cells)} seeds, "
          f"seeds {sorted({r['seed'] for r in rows})}")
    res = analyse(cells)

    print(f"\n    {'dataset':<14}{'arch':<6}{'spectral':>10}{'heat':>9}{'WL':>9}"
          f"{'effres':>9}   {'lead':<9}{'margin':>8}  CI-disjoint")
    for c in res:
        s = c["stats"]
        print(f"    {c['dataset']:<14}{c['arch']:<6}"
              f"{s['spectral'][0]:>10.3f}{s['heat'][0]:>9.3f}{s['WL'][0]:>9.3f}"
              f"{s['effres'][0]:>9.3f}   {c['lead']:<9}{c['margin']:>8.3f}"
              f"  {'yes' if c['disjoint'] else 'NO'}")

    n = len(res)
    spec = [c for c in res if c["lead"] == "spectral"]
    spec_dj = [c for c in spec if c["disjoint"]]
    print(f"\n  -- how often does spectral lead? --")
    print(f"     point estimate:        {len(spec)}/{n} cells")
    print(f"     with DISJOINT CIs:     {len(spec_dj)}/{n} cells   <- the defensible number")

    print(f"\n  -- exceptions, named --")
    for c in res:
        if c["lead"] != "spectral":
            print(f"     {c['dataset']}-{c['arch']}: {c['lead']} leads by "
                  f"{c['margin']:.3f} "
                  f"({'resolved' if c['disjoint'] else 'NOT resolved -- CIs overlap'})")
    unres = [c for c in spec if not c["disjoint"]]
    for c in unres:
        print(f"     {c['dataset']}-{c['arch']}: spectral leads by {c['margin']:.3f} "
              f"but CIs OVERLAP with {c['runner']} -- count it as unresolved")

    # ---- OGB ----------------------------------------------------------------
    print(f"\n  -- OGB (molhiv, trained vignette), 3 seeds --")
    ogb = []
    for d in OGB_DIRS:
        p = os.path.join(_ROOT, d, "summary.json")
        if not os.path.exists(p):
            print(f"     ! missing {d}/summary.json")
            continue
        s = json.load(open(p))
        rho = s["spearman_by_metric"]
        ogb.append(dict(dir=d, arch=s.get("arch"), train_acc=s.get("train_acc"),
                        rhos=rho, order=s["ordering_by_abs_rho"]))
        print(f"     {d:<20} lead={s['ordering_by_abs_rho'][0]:<9} "
              f"spectral={rho['spectral']:.3f} heat={rho['heat']:.3f} "
              f"WL={rho['WL']:.3f} effres={rho['effres']:.3f}  "
              f"train_acc={s.get('train_acc')}")
    ogb_spec = sum(1 for o in ogb if o["order"][0] == "spectral")
    print(f"     spectral leads in {ogb_spec}/{len(ogb)} OGB seeds")
    print(f"     NOTE: single run per seed -- no within-seed CI. Reported as 3 point")
    print(f"           estimates, not as a resolved comparison.")

    print(f"\n  == W8 SUMMARY (what the paper may say) ==")
    print(f"     Spectral distance leads in {len(spec)}/{n} TU cells on the point")
    print(f"     estimate, of which {len(spec_dj)}/{n} are resolved with disjoint CIs,")
    print(f"     and in {ogb_spec}/{len(ogb)} OGB seeds. Exceptions are named above.")
    print(f"     This supports ONE narrow claim: the functional the boundary law names")
    print(f"     is the functional propagation follows. Nothing beyond that.")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "tracking_table.json")
    json.dump(dict(source="ci_out/*.jsonl + out_ogb_track_s{7,13,42}/summary.json",
                   n_cells=n, n_seeds=len(rows) // n,
                   spectral_leads_point=len(spec), spectral_leads_disjoint=len(spec_dj),
                   ogb_spectral_leads=ogb_spec, ogb_n=len(ogb),
                   cells=[{k: v for k, v in c.items() if k != "stats"} |
                          {"stats": {m: list(c["stats"][m]) for m in METRICS}}
                          for c in res],
                   ogb=ogb), open(path, "w"), indent=1)
    print(f"\n  wrote {path}")
    return 0


def selftest():
    print("=== tracking_table selftest ===")
    fails = []
    rows, cells = load_cells()

    ok = len(rows) == 168 and len(cells) == 21
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] 168 rows, 21 cells (got {len(rows)}, {len(cells)})")

    ok = all(len(v) == 8 for v in cells.values())
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] every cell has 8 seeds")

    ok = sorted({r["seed"] for r in rows}) == sorted(SEEDS)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] seed set matches the house protocol")

    ok = all(set(r["rhos"]) == set(METRICS) for r in rows)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] all four metrics present on every row")

    vals = [v for r in rows for v in r["rhos"].values()]
    ok = all(-1.0 <= v <= 1.0 for v in vals)
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] all rho in [-1, 1] "
          f"(range {min(vals):.3f}..{max(vals):.3f})")

    n_ogb = sum(os.path.exists(os.path.join(_ROOT, d, "summary.json")) for d in OGB_DIRS)
    ok = n_ogb == 3
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] 3 OGB summaries present (got {n_ogb})")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=os.path.join(_ROOT, "w8_out"))
    a = ap.parse_args()
    rc = 0
    if a.selftest:
        rc |= selftest()
    if a.run:
        rc |= run(a.out)
    if not (a.selftest or a.run):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
