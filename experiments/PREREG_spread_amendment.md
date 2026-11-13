# AMENDMENT 1 to PREREG_spread.md — the correctly-conditioned predictor is `r`, not `pi`

**Written 2026-08-15, after E8 corpus staging, BEFORE any fit of `r` against crossings.**

`experiments/PREREG_spread.md` is closed and unedited. Its `x1 = pi` test stands exactly
as filed, and its pilot result stands as reported (R^2 = 0.128, p = 0.16,
`theory/RESULT_spread.md`). This amendment does not revise that.

## Why an amendment is needed

Staging E8 (`experiments/e8_corpus.py`) surfaced an algebraic fact that the original
pre-registration did not account for:

```
pi  =  ||A||_F^2 / (n mu_max^2)  =  2m / (n mu_max^2)  =  dbar / mu_max^2  =  r / mu_max
```

with `r := dbar / mu_max` in `(0, 1]`, and `r = 1` iff the graph is regular (because
`mu_max >= dbar` by Rayleigh on the all-ones vector). Verified to 1.7e-16 in
`e8_corpus.py --selftest`.

**Consequence: `pi` cannot be decorrelated from `mu_max`. Ever.** It contains `1/mu_max`
as a factor. `theory/RESULT_spread.md` set a target of `|corr(pi, mu_max)| < 0.5` for the
E8 corpus; **that target is unachievable and was set in error.** Measured on the staged
65-graph corpus, with `r` driven to near-orthogonality by design:

```
corr(r,  mu_max) = +0.037        <- the design worked
corr(pi, mu_max) = -0.673        <- floor, imposed by pi = r/mu_max
```

Regressing the crossing marginally on `pi` therefore cannot distinguish "the spectral
deficit matters" from "mu_max matters", no matter how the corpus is built. That is not a
corpus defect; it is the wrong test.

## The amended predictor

On the graph-active ray the sweep already fixes `sigma_n = 1/(2 mu_max)`, so `mu_max` is
absorbed into the ray definition and `C_lin` is graph-independent at 0.8660 by
construction. The residual graph dependence in `pi = r/mu_max` is carried **entirely by
`r`**. So:

- **x6 = `r` = `dbar / mu_max`, the regularity ratio.** New PRIMARY predictor.
- **Signed prediction: negative slope of `sigma_s,crit^2` on `r`** — identical in sign to
  the original `pi` prediction, since `pi` is proportional to `r` at fixed `mu_max`.
  A positive slope refutes the mechanism regardless of R^2.

## Basis, stated plainly

This amendment is derived from the *definition* of `pi` and from the *geometry of the
corpus*. **No crossing measurement was consulted in forming it.** `e8_corpus.py` reads no
crossing data — by construction, it imports only graph constructors and spectral
functionals. That is the difference between an amendment and a post-hoc rescue, and it is
the reason this file exists as a separate, dated document rather than an edit.

It is nonetheless an amendment, and the paper must say so: the `r` result is reported as
**pre-registered-after-amendment**, with the original `pi` result reported alongside it.

## Analysis plan (unchanged except for the predictor)

- Response: `sigma_s,crit^2` primary, raw `sigma_s,crit` secondary.
- OLS, single predictor, free intercept. BCa bootstrap over graphs, 10,000 resamples,
  `seed=0`.
- **Additionally, and this is the properly conditioned question:** report the nested
  comparison `{mu_max, r}` against `{mu_max}` alone — Delta-R^2 with a permutation p-value.
  This is the test that asks whether the graph carries information beyond its spectral
  radius, which is what the paper actually wants to claim.

## Gates (unchanged thresholds)

| Outcome on the >= 40-graph corpus | Verdict |
|---|---|
| `R^2 >= 0.60` and `b < 0`, CI excluding 0 | **PASS** — the fusion holds |
| `0.30 <= R^2 < 0.60`, correct sign | **PARTIAL** — hedged claim |
| `R^2 >= 0.60`, `b > 0` | **REFUTED** — right fit, wrong direction |
| `R^2 < 0.30` | **FAIL** — merge aborts by Sep 10 |

Void conditions carry over from `PREREG_spread.md` §8, with `|corr(r, mu_max)| > 0.9`
replacing the `pi` version. Achieved on the staged corpus: **+0.037**, comfortably clear.

## What is NOT permitted under this amendment

- Adding a seventh predictor.
- Re-running the corpus selection after seeing crossing data.
- Reporting the `r` result without also reporting the original `pi` result and the fact
  that `r` is an amendment.
