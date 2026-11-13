# AMENDMENT 2 to PREREG_identifiability.md — the design law and the seed budget were wrong

**Written 2026-08-15, after E10 Stage A. No `chi*` has been computed at any point.**
`experiments/e10_identifiability.py` exits before Stage B when V1 fails, by design.

Tolerances are **unchanged**. What changes is the design law and the seed budget — both
are statistical power, not gates.

---

## 1. What Stage A found

Family I, designed under mean field, **fails V1 at `F = 6`**. Full run (`L = 160`, 24
state seeds, 4 graphs, Q0 = `0.000e+00` on every graph):

| graph | E spread across the 5 members | as % of mean | V1 (needs <= 1% full width) |
|---|---:|---:|---|
| cycle-n24 | 0.01210 | 2.54% | FAIL |
| IMDB-BINARY-0 | 0.01809 | 3.63% | FAIL |
| MUTAG-0 | 0.01923 | 3.94% | FAIL |
| star-n26 | 0.04059 | 8.03% | FAIL |

V2 passes comfortably (`corr(E, CV) = +0.248`, CV spans 0.138..0.378), so the *confound*
is broken — `CV` moves ~170% while `E` moves ~4%. The family is approximately right and
precisely wrong.

A smoke run at `L = 40`, `S = 4` gave 13.3%, so most of that was under-convergence; 2.5-8%
is the converged value. **V1 genuinely fails.**

Two causes, and they are different problems.

## 2. Cause 1 — mean field is the wrong design law, not merely a biased one

Mean field's bias at `F = 6` is not a constant offset. It is **shape-dependent**: the
member ordering by `E[phi'^2]` is completely reshuffled between graphs (on MUTAG-0 the
order is m0 < m3 < m4 < m2 < m1; on cycle-n24 it is m1 < m3 < m4 < m2 < m0). A family
matched in mean field is therefore not matched at `F = 6`, and cannot be made so by
correcting a single offset.

PREREG s.3 anticipated exactly this and called it a failed construction. It is one.

## 3. Cause 2 — the +-0.5% tolerance is below the measurement's own resolution

Measured directly (MUTAG-0, `phi = tanh`, `F = 6`, `L = 160`, 96 seeds):

```
per-seed sd of E[phi'^2]  =  0.0266  =  5.19% of the mean
  8-seed mean:  SE = 1.836% of mean
 24-seed mean:  SE = 1.060% of mean
 64-seed mean:  SE = 0.649% of mean     <- Table 5's own budget
```

**At Table 5's seed budget the standard error on `E[phi'^2]` is 0.65%, larger than the
+-0.5% band the pre-registration asked two activations to agree within.** The tolerance
was not merely hard to hit; it was unmeasurable. Resolving it needs
`n >= (5.19/0.25)^2 ~ 431` seeds.

**This is the same error as Amendment 1's `MIN_E_SPREAD = 0.05`: a threshold set without
a feasibility check.** Recorded, not relaxed.

## 4. The finding worth reporting regardless of how W4 ends

`E[phi'^2]` at `F = 6` has a per-seed sd of **0.0266**, against a **total reachable range
across the entire admissible odd activation class of 0.0539** (Amendment 1) and an
observed span across the five natural activations of **0.0299** (Table 5).

**The quantity's seed-to-seed noise is comparable to its entire dynamic range.** Averaging
over 64 seeds resolves the *ordering* — Table 5's Spearman +1.000 stands — but
`E[phi'^2]` is an inherently low-contrast predictor, and report s.7.1 does not say so.
That belongs in the paper whatever E10 eventually returns.

## 5. Amended protocol

Unchanged: `TOL_E_REL = 0.005`, `TOL_CV_REL = 0.02`, `MIN_CV_SPREAD = 0.15`, V1, V2, V3,
the outcome table, and the prohibition on adding families or changing the operating point.

Changed:

1. **Design at `F = 6`, not in mean field.** Two-stage, because measuring 4562 candidates
   at high seed count is not affordable:
   - screen the mean-field pool to ~200 candidates spanning `CV` inside a wide `E` band;
   - measure those at `F = 6` with **512 seeds** each;
   - select the 5 members with matched *measured* `E` and maximal `CV` spread.
2. **Seed budget 24 -> 512** for every `E`/`CV` gate measurement. At 512, SE = 0.23% of
   mean, so a +-0.5% band is ~2 SE and the gate becomes decidable.
3. **Match must hold simultaneously on all four graphs**, since the `F = 6` value is
   graph-dependent. If no candidate set achieves that, the correct report is that
   **matched-`E` families do not exist at `F = 6` at this tolerance**, which combined with
   Amendment 1's infeasibility result would mean the s.7.1 identifiability test is not
   performable at this operating point — a definite, reportable answer, not a null.

Neither change touches a threshold. Both increase power.

## 6. Cost

512 seeds x 200 candidates = 102k single-cell forward passes at `L = 160`, `F = 6`,
`n <= 26` for the design stage, then 512 x 5 members x 4 graphs for the gate. Measured
throughput on one CPU core is ~5 runs/s, so this is hours single-threaded and minutes on
the cluster's 72 cores. It is not a reason to lower the tolerance.
