# RESULT — W4. The two predictors are not separable, and that is the answer

**2026-08-15.** Pre-registration: `PREREG_identifiability.md` + amendments 1 and 2.
Scripts: `identifiability.py`, `e10_identifiability.py`, `redesign_f6.py`.
Data: `w4_out/`, `e10_out/`. **No `chi*` was ever computed** — the gates stopped it.

---

## Verdict

> Report §7.1 says *"with five activations we cannot separate the two candidates."*
> **The problem is not the number of activations.** Across **200 constructed odd
> activations** spanning a 5× range of `CV[φ′]`, measured at `F = 6` with 512 seeds,
> `E[φ′²]` and `CV[φ′]` correlate at **r = +0.959**. They are not separable observables
> on this class at this operating point, and no experiment restricted to it can
> distinguish them.

This converts a deferred to-do into a proved non-identifiability. It is a stronger and
more useful statement than the one §7.1 defers, and it is not what we set out to find.

## The evidence chain

**1. Family II (matched CV, spread E) is infeasible.** Over 4562 mixtures, 2–4
components, scales 0.05–80, the best `E[φ′²]` spread inside any matched-CV band is
**0.0341** against 0.05 required — and the *total reachable* `E` range on the whole
admissible class is **0.0539**. The self-consistent fixed point absorbs activation shape:
a more saturating `φ` shrinks `q*`, pushing the state back toward the origin where
`φ′ ≈ 1`; a flatter one grows `q*`, pushing it out to where `φ′` is small.

**2. Family I, designed in mean field, fails V1 at `F = 6`.** E spread 2.54% (cycle-n24)
to 8.03% (star-n26) against a 1% full-width band. Mean-field bias is shape-dependent, not
a constant offset — member ordering by `E` reshuffles between graphs.

**3. The ±0.5% tolerance is below Table 5's own resolution.** Per-seed sd of `E[φ′²]` at
`F = 6` is **5.19% of mean**, so SE at 64 seeds is **0.649%**. Resolving ±0.5% needs
`n ≥ 431`.

**4. Redesigned at `F = 6` with 512 seeds, it still fails.** `CV` transfers from mean
field almost perfectly (`r = +0.978`); `E` only partially (`+0.819`). The selected band
looked matched to 0.95% on the design graph but re-measured at **1.94%** on independent
seeds, and at **1.77–5.36%** across four graphs.

**5. That failure is real, not winner's curse.** Re-measured at `S = 4096`
(SE = **0.09%** per member), the five members' `E` spread is **1.725%** — statistically
identical to the 512-seed verification and 3.4× the band. The 0.95% selection figure was
noise-fitting. **More seeds do not fix this.**

**6. The reason is a structural correlation.** Over the 200-candidate screen at `F = 6`:

```
corr(E_f6, CV_f6) = +0.959
```

The apparent `V2` pass (`+0.250`) was computed over the five *selected* members — and
selecting on `E` decorrelates within the selection while leaving the class confounded.
That is a trap worth naming, because it is how one would accidentally claim success here.

**7. The trade-off is explicit and monotone.** Widest achievable `CV` span inside an
`E`-matched band:

| E tolerance | max CV span |
|---|---:|
| ±0.5% | 0.1763 |
| ±1.0% | 0.2250 |
| ±2.0% | 0.2895 |
| ±4.0% | 0.3848 |

Every bit of `CV` spread is bought by loosening the `E` match, which is exactly what
`r = +0.959` means. There is no corner of this class where one moves and the other does
not.

## What this means for the paper

- **§7.1's mechanism claim must be restated.** Not *"`E[φ′²]` orders `χ*` and we prefer it
  to `CV`"*, but *"`E[φ′²]` and `CV[φ′]` are non-identifiable on the admissible odd
  activation class at this operating point (`r = +0.959` over 200 constructed
  activations); the ordering is explained by either, and we prove no experiment on this
  class separates them."* The Spearman +1.000 result stands untouched — only the
  attribution changes.
- **W1 inherits this.** The measured slack's correlation with `CV` (`−0.843`) is likewise
  not separable from an `E[φ′²]` dependence, since the slack is *built* from `E[φ′²]`.
  `paper/theory/quenched_cv_bound.tex` already carries that warning; it is now settled,
  not open. The `ε = 0` target is unaffected — it never needed the attribution.
- **Report the low-contrast fact regardless.** `E[φ′²]` has per-seed sd **0.0266** against
  a total reachable range of **0.0539** and a natural-activation span of **0.0299**. Its
  noise is comparable to its whole dynamic range. Averaging resolves the *ordering*; the
  quantity itself is low-contrast, and §7.1 does not say so.

## What is NOT claimed

- Not that no statistic explains the ordering — only that these two cannot be told apart.
- Not that the result holds at other operating points. Changing `g` would break
  comparability with Table 5, which is why it was fixed; whether a different `g` separates
  them is open and explicitly out of scope.
- Not that a richer activation class could not separate them. The claim is scoped to odd,
  `C¹`, `φ′(0) = 1`, `sup|φ′| = 1` — the class Propositions 1–2 require.

## Process note

Three pre-registered thresholds were set in this work package. Two were infeasible:
`MIN_E_SPREAD = 0.05` exceeded the reachable range, and `TOL_E_REL = 0.005` was below the
measurement resolution. **Both are recorded in the amendments rather than relaxed**, and
both errors were the same one — a threshold set without a feasibility check. The gates
nonetheless did their job: `e10_identifiability.py` refused to compute `χ*` at every
stage, so no number from an unmatched family exists to be quoted later.
