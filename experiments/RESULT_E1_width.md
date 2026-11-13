# E1 — width sweep on the graph-active ray, and the `sigma_b_eff(F)` decay test

Run 2026-08-16 on the cluster. 24 graphs x F in {4, 6, 16, 48, 128, 256} x 5 activations,
L = 160, S = 8, 8 seed groups, res = 100, `sigma_n = 1/(2 mu_max)`. 8839 s.
Q0 bit-identical (`0.000e+00`) at every width before measuring.

---

## Primary outcome: the pre-registered gate FAILED

Pre-registered in the runner docstring before the run:

> * `sigma_b_eff(F) -> 0` with a consistent law => finite width acts as an effective
>   bias; the displacement is a finite-width effect.
> * `sigma_b_eff(F)` flat or non-monotone => **the analogy fails; report it as
>   failed and drop it.** The refutation stands on its own either way.

`sigma_b_eff(F)` is **non-monotone for all five activations**. The runner's own
verdict, five times: `NOT monotone -- analogy fails, drop it`.

**Per the pre-registration, the effective-bias analogy is dropped.** The mean-field
refutation in s5 does not depend on it and is unaffected.

## A second pre-registered check, which resolved cleanly

The docstring carried an explicit warning:

> DO NOT BUILD ON THE COINCIDENCE. `sigma_b_eff(tanh, F=6) = 0.5636` sits next to
> the finite-width constant `0.5632`. [...] Revisit only if F = 16 and F = 48
> track it too.

They do not. If the two were the same object one would see
`sigma_b_eff ~ 0.5632/F`, i.e. `0.0352` at F = 16. Measured: `0.1895`. Fitting
`c/F` to the tanh values gives `c ~ 2.8-3.9`, not `0.56`.
**The agreement at F = 6 was chance, as the pre-registration suspected.**

## Post-hoc observation — NOT pre-registered, reported as hypothesis only

The failure is not diffuse. It is a single step:

```
tanh, step by step
  F=4   -> F=6     +0.2698   RISE (violates)
  F=6   -> F=16    -0.6393   fall
  F=16  -> F=48    -0.1316   fall
  F=48  -> F=128   -0.0319   fall
  F=128 -> F=256   -0.0109   fall
```

That step lies between the only two widths where coverage is incomplete:

```
graphs yielding a finite crossing, out of 24
  act         F=4     F=6     F=16    F=48    F=128   F=256
  tanh        10      21      24      24      24      24
  erf         11      21      24      24      24      24
  arctan      10      20      24      24      24      24
  softsign    11      18      24      24      24      24
  sublinear   12      18      24      24      24      24
```

At F = 4 and F = 6 the mean is taken over only those graphs that produced a
crossing, so it is a **censored mean**: graphs whose displacement was too small to
cross are dropped, biasing the average upward. This is the same selection-effect
class already on file in this project.

Restricted to the fully-covered widths, every activation is monotone and decays
close to `1/F`:

| activation | law on F = 16, 48, 128, 256 | R^2 |
|---|---|---|
| tanh | `F^-0.91` | 0.994 |
| erf | `F^-0.89` | 0.992 |
| arctan | `F^-0.93` | 0.993 |
| softsign | `F^-1.15` | 0.998 |
| sublinear | `F^-1.01` | 0.990 |

**This restriction was not pre-registered and is not claimed as a result.** It is
recorded as hypothesis-generating. To be claimed it needs a fresh, pre-registered
run over resolvable widths only.

### Why F = 4 should arguably not have been in the grid

Independently, and before this run, E7/G4 established that the crossing is
**absent at F = 4 at every depth tested** (L = 20 to 640) and present at F >= 6 —
the width threshold reported in fig12. The plan's own recorded caveat states:

> F = 4 is below the width threshold [...] At low S speckle manufactures spurious
> crossings. Any F = 4 crossing must be gated on resolvability before it is
> believed.

The run did not apply that gate. So the 10-12 of 24 crossings seen at F = 4 are
very likely the speckle artifacts the caveat names, and including F = 4 in a
monotonicity test was a **protocol error in the run design** — mine. It is
recorded here rather than fixed by quietly deleting the column.

## The measurement that is not in dispute

Independent of the `sigma_b_eff` question, the displacement itself shrinks with
width. Against the finite-width-corrected linear boundary
`sqrt((1 + 0.5632/F)^2 - 0.25)` (E6/C1 law), mean over 24 graphs:

| activation | F=6 | F=16 | F=48 | F=128 | F=256 |
|---|---|---|---|---|---|
| tanh | +64.0% | +30.6% | +15.3% | +9.5% | **+6.8%** |
| erf | +59.4% | +28.7% | +14.5% | +8.8% | **+6.7%** |
| arctan | +72.5% | +34.2% | +16.7% | +10.2% | **+7.2%** |
| softsign | +69.4% | +52.0% | +28.4% | +17.7% | **+11.8%** |
| sublinear | +47.1% | +40.7% | +18.9% | +10.7% | **+7.7%** |

This is consistent with s5: mean field predicts **zero** displacement, and the
measured displacement does fall toward zero as width grows. Mean field is right in
its own limit and wrong at the widths anyone uses — which is the paper's point.
Note the F = 6 and F = 16 rows here are censored in the same way as above
(21/24 and 24/24 respectively), so the F = 6 entry is an upper-biased estimate.

## Files

`e1_out/e1_width.json` (172 KB, 720 rows: graph x activation x width, each with
crossing, bootstrap CI, group count, and `sigma_b_eff`).
