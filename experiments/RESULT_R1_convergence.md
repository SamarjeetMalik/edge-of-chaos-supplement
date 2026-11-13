# R1 — is the displacement a finite-(L, S) artifact? — run 2026-08-17

576 cells, 33,728 s on 32 procs. 4 graphs spanning `mu_max` 2.387–31.0
× F ∈ {4,6,8,16,32,64,128,256} × L ∈ {40,160,640} × S ∈ {8,32,128} × {tanh, erf},
graph-active ray, `res = 100`, gate `|chi*| > 1 SE`, 8 seed groups per cell.
Q0 bit-identical (`0.000e+00`) at every width before measuring.

## The question

The paper measures `Chat_{L,S}`, the finite-(L,S) sign-change set; the
mathematically natural target is `C_q`. The review named this the single biggest
acceptance risk: is the 41–93% displacement asymptotic, or an artifact of finite
(L, S, F)?

## Answer: not an (L, S) artifact

Displacement over the finite-width-corrected linear boundary
`sqrt((1 + 0.5632/F)^2 - 1/4)`, at widths where **every** (graph, seed group)
resolves (F ≥ 16, coverage 32/32 everywhere):

| | |
|---|---|
| S-spread at `L = 640`, across a **16× change in S** | **2.7 pp** |
| L-spread between `L = 160` and `L = 640` | **5.0 pp** |
| S-spread pooled over all L | 12.6 pp — *dominated by L = 40* |
| shallow-depth inflation, `L = 40` vs `L = 640` | **+13.9 pp** |

S-spread falls monotonically with depth: **12.6 pp at L=40 → 7.3 pp at L=160 →
2.7 pp at L=640.** Averaging more does not move the answer once the chain is deep
enough; the residual (L, S) dependence is a shallow-depth effect, not a budget
effect.

**Most converged corner (L = 640, S = 128):**

| act | F=16 | F=32 | F=64 | F=128 | F=256 |
|---|---|---|---|---|---|
| tanh | +32.5% | +20.7% | +13.0% | +8.5% | +5.8% |
| erf | +30.2% | +19.4% | +12.5% | +8.2% | +5.7% |

The displacement **does** depend on F, falling monotonically. That is a statement
about finite width, not about the measurement — and it is exactly what
Proposition 4 requires: mean field predicts zero displacement, so a finite-width
effect must decay toward zero as F grows. It does, slowly.

**Practical consequence: depth must be ≥ 160.** `L = 40` inflates the
displacement by ~14 pp and is 5× noisier in S. This belongs in the protocol.

## The complication, which qualifies the paper's headline width

**F = 4 and F = 6 do not resolve reliably, and F = 6 is the width the headline is
measured at.**

```
act   F   L      S=8              S=32             S=128
tanh  4   40     44.8%  3/32      none  0/32       none  0/32
tanh  4   640    none   0/32      none  0/32       none  0/32
tanh  6   40     61.6% 22/32      77.5% 20/32      86.5% 15/32
tanh  6   640    72.1% 21/32      84.4% 20/32      95.5% 18/32
erf   6   640    68.2% 24/32      72.3% 23/32      75.6% 24/32
```

Two things are happening, and they must not be conflated:

1. **F = 4 has no resolved crossing at all once S ≥ 32.** Every apparent crossing
   at S = 8 is speckle, and averaging removes it. This independently confirms
   E7/G4's width threshold and the plan's standing caveat that any F = 4 crossing
   must be gated before it is believed.
2. **At F = 6 coverage FALLS as S grows (22 → 20 → 15) while the displacement
   RISES (+61.6% → +86.5%).** This is not a trend in the displacement. It is
   selection: averaging removes spurious low-`sigma_s` sign changes, and the
   graphs that stop crossing are the ones whose crossing was noise. The survivors
   are the genuine crossings, which sit further out.

**Direction matters here.** Removing speckle *increases* the measured
displacement at F = 6. So the paper's 41–93%, measured at F = 6 with S = 8, is if
anything a **lower bound** — but the specific range is soft at that width, and the
honest statement is that F = 6 numbers are a floor rather than a point estimate.
Means across S at F ≤ 8 are not comparable, because the denominator changes.

## What this licenses the paper to say

* The displacement is **not** a finite-(L, S) artifact: at L = 640 a 16× change in
  averaging budget moves it by under 3 pp, and L = 160 → 640 by under 5 pp.
* It **is** a finite-width effect, decaying monotonically from +32.5% at F = 16 to
  +5.8% at F = 256, consistent with Proposition 4.
* Depth below ~160 inflates it; that is a protocol requirement, not a result.
* At F ≤ 6 the crossing is censored, and the reported range there is a floor.

## What it does not license

It does not establish `Chat_{L,S} -> C_q`. Three depths and three budgets on four
graphs at one resolution show stability over the range tested; they are not a
limit argument. The claim is "stable where we can measure", not "converged".
