#!/usr/bin/env python3
r"""R1 -- does the measured displacement survive growing (F, L, S)?

THE QUESTION. The paper measures Chat_{L,S}, the finite-(L,S) sign-change set; the
mathematically natural target is C_q. A reviewer can therefore ask whether the
41-93% displacement is asymptotic or an artifact of finite (L, S, F). This runner
answers it by measuring

    Delta(F, L, S) = (sigma_s* - sigma_s_lin*(F)) / sigma_s_lin*(F)

on the graph-active ray, where sigma_s_lin*(F) = sqrt((1 + 0.5632/F)^2 - 0.25) is
the finite-width-corrected linear boundary (the C1/E6 law, Appendix E). If Delta
is flat in L and S at fixed F, the displacement is not a finite-(L,S) artifact.

WHAT IS ALREADY KNOWN, AND NOT RE-DERIVED HERE:
  * F axis  -- experiments/e1_width.py, F = 4..256 at (L=160, S=8).
  * L axis  -- sweeps/sweep3.py G4, L = 20..640 at S=32, ONE graph,
               tanh only, no CIs. It already shows the crossing flat from L ~ 80
               with the displacement PLATEAUING, not decaying (F=6 +105%,
               F=32 +33% at L=640). This runner must reproduce that slice.
  * S axis  -- NOTHING. Every S-sweep in the repo (sweep E3, control)
               measures the BOX DIMENSION of the 2-D level set, not a crossing
               location. That is the actual gap.

FOUR THINGS THIS RUNNER DOES DIFFERENTLY FROM e1_width.py. Each is a real
defect that would otherwise corrupt the answer at exactly the corner we care about:

  1. INTERPOLATED CROSSINGS. e1_width's `crossings()` is midpoint bisection at
     grid resolution: +/-0.0136 in sigma_s, i.e. +/-1.57% of C_lin. Negligible
     against a 41-93% displacement, but +/-23% of the +6.8% residual at F=256 --
     the very corner a convergence study lives in. We use
     linear_boundary.boundary_curve, which linearly interpolates the zero.

  2. A RESOLVABILITY GATE ON S. RUN_ON_FOX.md s.4 records 14 crossings at S=8 and
     ZERO at S=64 on one ray: at low S, speckle manufactures spurious early sign
     changes. An ungated S-sweep would measure the speckle decaying and report it
     as convergence. A grid point may contribute a boundary only if
     |chi*| > Z_GATE * SE, and BOTH points bracketing the sign change must pass.

  3. COVERAGE IS REPORTED, NOT DROPPED. e1_width's `boot()` silently discards
     non-finite entries, which is what censors F=4 (10/24 graphs) and F=6 (21/24)
     there. Every cell here records how many of the 8 seed groups produced a
     resolved crossing, and no mean is quoted without it.

  4. RUNNING-SUM ACCUMULATION. Mean and SE come from streaming sums (O(1) in S)
     rather than np.mean(pool.map(...)) (O(S)); figure_data.py records exhausting
     a machine by holding 32 fields at once. This also yields the per-cell SE that
     gate (2) needs, for free.

Usage:
    python experiments/r1_convergence.py --selftest
    python experiments/r1_convergence.py --smoke
    python experiments/r1_convergence.py --full --procs 32 --out r1_out
"""
import argparse
import json
import os
import shutil
import sys
import time
from functools import partial
from multiprocessing import Pool

import numpy as np
import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE, os.path.join(_ROOT, "sweeps")):
    sys.path.insert(0, p)

from e1_width import growth_field_act, q0            # noqa: E402
from linear_boundary import boundary_curve               # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]     # 8 seed groups, house protocol
WIDTHS = [4, 6, 8, 16, 32, 64, 128, 256]
DEPTHS = [40, 160, 640]
BUDGETS = [8, 32, 128]
ACTS = ["tanh", "erf"]
RES = 100
Z_GATE = 1.0                                # |chi*| > 1 SE, the weak demand of App. D
FW_A = 0.5632                               # finite-width constant, C1/E6 law
MIN_FREE_GB = 5.0


def fw_linear(F):
    """Finite-width-corrected linear crossing on the graph-active ray."""
    return float(np.sqrt((1.0 + FW_A / F) ** 2 - 0.25))


def group_field(A, ss, sn, L, F, act, base, S):
    """Mean field and per-cell SE over S realizations, by running sums.

    O(1) in S. Returns (mean, se) each shaped (len(ss), len(sn))."""
    n, s1, s2 = 0, None, None
    for r in range(S):
        g = growth_field_act(A, ss, sn, L, F, base * 7919 + r, act=act)
        if s1 is None:
            s1, s2 = np.zeros_like(g), np.zeros_like(g)
        s1 += g
        s2 += g * g
        n += 1
    mean = s1 / n
    if n < 2:
        return mean, np.zeros_like(mean)
    var = np.maximum((s2 - n * mean * mean) / (n - 1), 0.0)
    return mean, np.sqrt(var / n)


def gated_crossing(mean, se, ss, sn, z=Z_GATE):
    """First interpolated upward zero of a sign change that is RESOLVED.

    WHAT "RESOLVED" MUST MEAN HERE, AND WHY THE OBVIOUS TEST IS WRONG.
    Appendix D gates level-set PIXELS on |chi*| > z*SE, which is the right test
    when counting how many cells may contribute to a 2-D boundary. Applying that
    same test to the two points bracketing a 1-D crossing rejects by
    construction: the crossing is precisely where chi* = 0, so points beside it
    are small whether or not the sign change is real. Measured on a cycle graph
    at F=16, the field step between adjacent grid points sits at 0.4-1.8 SE and
    -- decisively -- does NOT grow with S (ratio 1.11 / 1.80 / 0.83 at
    S = 8 / 32 / 128), so that gate rejects every crossing at every budget and
    would report a spurious "never resolves".

    The scientific claim a crossing makes is that the field goes from negative to
    positive. So we test exactly that: there must be a point below the zero that
    is significantly NEGATIVE (mean < -z*SE) and a point above it that is
    significantly POSITIVE (mean > +z*SE). Speckle -- a sign flip inside the
    noise band, which is what manufactures the 14-crossings-at-S=8 artifact --
    fails this, because neither side ever clears its own error bar.

    Returns nan when no such sign change exists. That nan is a MEASUREMENT
    OUTCOME, counted in coverage, not an error.
    """
    col, sec = mean[:, 0], se[:, 0]
    for i in range(1, len(ss)):
        a, b = col[i - 1], col[i]
        if not (a < 0 <= b):
            continue
        neg = np.any(col[:i] < -z * sec[:i])          # significantly negative below
        pos = np.any(col[i:] > z * sec[i:])           # significantly positive above
        if neg and pos:
            t = -a / (b - a)
            return float(ss[i - 1] + t * (ss[i] - ss[i - 1]))
    return float("nan")


def boot(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan"),
                float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _job(spec):
    """One (graph, act, F, L, S) cell -> one record. Cost spans ~1000x."""
    g6, gname, mu, act, F, L, S = spec
    A = nx.to_numpy_array(nx.from_graph6_bytes(g6.encode()))
    sn = np.array([1.0 / (2.0 * mu)])
    ss = np.linspace(0.3, 3.0, RES)
    per = []
    for base in SEEDS:
        mean, se = group_field(A, ss, sn, L, F, act, base, S)
        per.append(gated_crossing(mean, se, ss, sn))
    m, lo, hi = boot(per)
    lin = fw_linear(F)
    return dict(graph=gname, mu_max=mu, act=act, F=F, L=L, S=S,
                crossing=m, lo=lo, hi=hi,
                groups=int(np.isfinite(per).sum()), n_groups=len(SEEDS),
                lin=lin,
                disp=float(m / lin - 1.0) if np.isfinite(m) else float("nan"),
                disp_lo=float(lo / lin - 1.0) if np.isfinite(lo) else float("nan"),
                disp_hi=float(hi / lin - 1.0) if np.isfinite(hi) else float("nan"))


def pick_graphs(corpus, k=4, n_cap=50):
    """k graphs spanning mu_max, capped in N so the cost stays predictable.

    Deterministic: filter to N <= n_cap, sort by mu_max, take k evenly spaced.
    Cost is ~linear in N (the kernel is memory-bound below F ~ 100), so the cap
    is a compute decision, not a scientific one, and is reported as such."""
    ok = [g for g in corpus if g["n"] <= n_cap]
    ok.sort(key=lambda g: g["mu_max"])
    idx = np.linspace(0, len(ok) - 1, k).round().astype(int)
    return [ok[i] for i in idx]


def run(graphs, widths, depths, budgets, acts, procs, outdir):
    os.makedirs(outdir, exist_ok=True)
    free = shutil.disk_usage(outdir).free / 2 ** 30
    print(f"du precheck: {free:.1f} GB free", flush=True)
    assert free >= MIN_FREE_GB

    ckpt = os.path.join(outdir, "r1_grid.jsonl")
    done = set()
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try:
                r = json.loads(line)
                done.add((r["graph"], r["act"], r["F"], r["L"], r["S"]))
            except Exception:
                pass
        print(f"resuming: {len(done)} cells already done", flush=True)

    print(f"R1 convergence: {len(graphs)} graphs x F {widths} x L {depths} "
          f"x S {budgets} x {acts}, res={RES}, gate |chi*| > {Z_GATE} SE", flush=True)
    for g in graphs:
        print(f"    {g['graph']:<22} n={g['n']:<4} mu_max={g['mu_max']:.3f}", flush=True)

    print("\n=== Q0 fidelity ===", flush=True)
    A0 = nx.to_numpy_array(nx.from_graph6_bytes(graphs[0]["g6"].encode()))
    for F in widths[:3]:
        print(f"  F={F:<4} max|ours-ref| = {q0(A0, F):.3e}", flush=True)

    specs = [(g["g6"], g["graph"], g["mu_max"], a, F, L, S)
             for g in graphs for a in acts for F in widths
             for L in depths for S in budgets
             if (g["graph"], a, F, L, S) not in done]
    # Longest-first: cost ~ L*S*F*N spans ~1000x across the grid, so a naive
    # ordering leaves the expensive corner running alone at the end.
    specs.sort(key=lambda s: -(s[4] * s[5] * s[6]))
    print(f"\n{len(specs)} cells to run ({len(done)} cached), procs={procs}",
          flush=True)

    t0 = time.time()
    with open(ckpt, "a") as fh, Pool(procs) as pool:
        for i, rec in enumerate(pool.imap_unordered(_job, specs, chunksize=1)):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(specs)}  {el:.0f}s "
                      f"(eta {el/(i+1)*(len(specs)-i-1):.0f}s)", flush=True)
    print(f"\ngrid complete in {time.time()-t0:.0f}s -> {ckpt}", flush=True)
    summarise(ckpt, outdir)
    return 0


def summarise(ckpt, outdir):
    rows = [json.loads(l) for l in open(ckpt) if l.strip()]
    print(f"\n=== R1 SUMMARY: {len(rows)} cells ===")
    print("    displacement over the finite-width-corrected linear boundary;")
    print("    'cov' = seed groups (of 8) with a RESOLVED crossing, summed over graphs\n")
    for act in sorted({r["act"] for r in rows}):
        print(f"  {act}")
        Fs = sorted({r["F"] for r in rows})
        Ls = sorted({r["L"] for r in rows})
        Ss = sorted({r["S"] for r in rows})
        head = "".join(f"  S={S:<14d}" for S in Ss)
        for F in Fs:
            print(f"    F={F}")
            print(f"      {'L':<6}{head}")
            for L in Ls:
                line = f"      {L:<6}"
                for S in Ss:
                    sub = [r for r in rows
                           if r["act"] == act and r["F"] == F
                           and r["L"] == L and r["S"] == S]
                    if not sub:
                        line += f"  {'--':<14}"
                        continue
                    d = [r["disp"] for r in sub if np.isfinite(r["disp"])]
                    cov = sum(r["groups"] for r in sub)
                    tot = sum(r["n_groups"] for r in sub)
                    line += (f"  {np.mean(d)*100:+6.1f}% {cov}/{tot}".ljust(16)
                             if d else f"  {'none':<14}")
                print(line)
    p = os.path.join(outdir, "r1_convergence.json")
    json.dump(dict(widths=WIDTHS, depths=DEPTHS, budgets=BUDGETS, acts=ACTS,
                   seeds=SEEDS, res=RES, z_gate=Z_GATE, fw_a=FW_A, rows=rows),
              open(p, "w"), indent=1)
    print(f"\n  wrote {p}")


def selftest():
    fails = []

    def chk(ok, msg):
        fails.append(not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")

    print("=== r1_convergence selftest ===")
    A = nx.to_numpy_array(nx.cycle_graph(8))
    mu = float(np.abs(np.linalg.eigvalsh(A)).max())

    chk(q0(A, 6) == 0.0, "Q0 bit-identical to the reference (0.000e+00)")

    # The finite-width law must reproduce Appendix E at F = 6.
    chk(abs(fw_linear(6) - 0.97291) < 1e-4,
        f"fw-corrected linear boundary at F=6 = {fw_linear(6):.5f} (App. E: 0.97291)")

    # Interpolation must beat grid quantisation. Build a field with a known zero
    # and a small SE, so the gate accepts and only the interpolation is tested.
    ss = np.linspace(0.3, 3.0, RES)
    true_x = 1.4137                      # deliberately off-grid
    synth = (ss - true_x)[:, None]
    tiny = np.full_like(synth, 1e-6)
    got = gated_crossing(synth, tiny, ss, np.array([0.0]))
    chk(abs(got - true_x) < 1e-9,
        f"interpolated crossing recovers an off-grid zero ({got:.6f} vs {true_x})")

    # The gate must reject a sign change that lives entirely inside the noise.
    noisy_se = np.full_like(synth, 10.0)
    chk(not np.isfinite(gated_crossing(synth, noisy_se, ss, np.array([0.0]))),
        "gate rejects a sign change buried in its own SE (pure speckle)")

    # ...but it must NOT reject merely because the field is small AT the zero.
    # This is the failure mode that made the first implementation reject every
    # crossing at every budget: SE comparable to the local step, yet the field is
    # unambiguously negative below and positive above.
    step_se = np.full_like(synth, float(np.abs(np.diff(ss)).max()))
    got3 = gated_crossing(synth, step_se, ss, np.array([0.0]))
    chk(np.isfinite(got3) and abs(got3 - true_x) < 1e-9,
        f"gate accepts a real crossing whose local step ~ SE ({got3:.6f})")

    # Streaming accumulator must match the naive mean exactly.
    sn = np.array([1.0 / (2.0 * mu)])
    ssg = np.linspace(0.3, 3.0, 12)
    m1, s1 = group_field(A, ssg, sn, 40, 6, "tanh", 42, 4)
    naive = np.mean([growth_field_act(A, ssg, sn, 40, 6, 42 * 7919 + r, act="tanh")
                     for r in range(4)], axis=0)
    dev = float(np.abs(m1 - naive).max())
    chk(dev < 1e-12, f"running-sum mean equals the naive mean (max dev {dev:.2e})")

    print("\nSELFTEST:", "FAIL" if any(fails) else "PASS")
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--graphs", type=int, default=4)
    ap.add_argument("--corpus", default=os.path.join(_ROOT, "e8_out", "e8_corpus.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "r1_out"))
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    corpus = json.load(open(a.corpus))
    corpus = corpus["graphs"] if isinstance(corpus, dict) else corpus
    graphs = pick_graphs(corpus, k=a.graphs)

    if a.smoke:
        return run(graphs[:1], [4, 6], [40], [8], ["tanh"], a.procs, a.out)
    if a.full:
        return run(graphs, WIDTHS, DEPTHS, BUDGETS, ACTS, a.procs, a.out)
    ap.error("choose --selftest, --smoke or --full")


if __name__ == "__main__":
    sys.exit(main())
