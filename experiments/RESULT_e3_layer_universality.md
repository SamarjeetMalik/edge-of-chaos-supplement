# Result: E3, boundary-layer universality on irregular graphs

Pre-registration: `experiments/PREREG_e3_layer_universality.md` (commit c9d9b43, approved by the author before the run). Runner:
`experiments/e3_layer.py` (checksum-identical to the registered file). Run on 2026-09-25: 320 jobs, CPU. Analysis:
`theory_out/e3_layer_analysis.json`.

## Registered verdict: INCONCLUSIVE

- **Linear control passed:** 2Fχ = x on the MLP and on Erdős–Rényi at both widths.
- **At F = 256:** 0 of the 7 in-scope graphs meet the equivalence rule (graph − MLP CI inside ±0.1 in 2Fχ̂ and inside ±0.05 in ρ̄² at
  all five x), and **0 refute** it.
- The differences graph − MLP in 2Fχ̂ are +0.04 to +0.08 at every x, with CIs of about ±0.08. That is, **the design was underpowered**,
  the case the registration names: "INCONCLUSIVE by construction, not a pass".

| F = 256, x | 0.25 | 0.6 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| graph − MLP, 2Fχ̂ (er6) | +0.077 [−0.01, +0.17] | +0.072 [−0.01, +0.15] | +0.041 [−0.02, +0.11] | +0.059 [−0.00, +0.12] | +0.065 [+0.01, +0.12] |

(All seven in-scope graphs give the same numbers to within 0.01; see below for why.)

## What the data show (post hoc; not part of the registered verdict)

1. **The graphs match the independent exact chain.** The chain is exact in law for the MLP. At F = 256:

   | quantity | x | chain | er6 | ba2 | MLP network arm |
   |---|---|---|---|---|---|
   | 2Fχ | 0.25 | −0.421 | −0.390 | −0.389 | −0.467 |
   | 2Fχ | 1 | −0.938 | −0.914 | −0.915 | −0.955 |
   | 2Fχ | 2 | −0.967 | −0.966 | −0.968 | −1.025 |
   | ρ² | 0.25 | 0.896 | 0.904 | 0.903 | 0.878 |
   | ρ² | 0.6 | 0.684 | 0.703 | 0.705 | 0.667 |
   | ρ² | 1 | 0.476 | 0.491 | 0.491 | 0.468 |
   | ρ² | 2 | 0.250 | 0.258 | 0.259 | 0.251 |

   The chain's 2Fχ is the E3b registered reference (64 seeds, the graph arms' estimator; SE 0.013–0.015); its ρ² is from
   `r5_diffusion.py chain`. *Corrected 2026-09-25: this column first held 8-seed values from `tf_scaling_layer.py` (see the addendum).*
   - The graphs sit within 0.001–0.031 (2Fχ) and 0.008–0.019 (ρ²) of the chain. *(First written as 0.01–0.025 against the stale column.)*
   - ~~The MLP network arm is the outlier: about 0.09 below its own exact chain at x = 0.25, which is about 2 SE.~~ **Withdrawn
     2026-09-25:** against the 64-seed chain the MLP arm is 0.046 below at x = 0.25 (about 1 SE), 0.017 at x = 1 and 0.058 at x = 2.
     It is noisy, not an outlier. E3's registered verdict (INCONCLUSIVE, underpowered) does not change.
2. **Why the in-scope graphs agree with each other to about 0.005.** All of them have n = 48, so with the registered seeds they consume
   random numbers identically and **share the same weight draws** (common random numbers). The MLP arm (n = 1) consumes them differently.
   So the graph–graph agreement is correlation by construction, and it is **not** independent evidence of universality. The common
   offset from the MLP arm is one shared noise draw. The registered bootstrap treats the two arms as independent, which is correct, and
   its CIs are simply wide.
3. **H3 (the mechanism) holds.** π₄·2·F·E[q_ζ]/x = 0.94–1.06 on all 7 in-scope graphs at F = 256 for x ≤ 2, and 1.03–1.11 at
   x = 4 (so the registered [0.9, 1.1] band holds at every x on 6 of 7), while π₄ itself ranges over a factor of 4 (0.024–0.097). The state variance scales as 1/π₄, as the cubic reduction predicts.
4. **The scope condition does real work.** The out-of-scope probe (star plus one triangle, gap 0.994, so non-top modes relax over about
   300 layers > F) is far off the MLP law: 2Fχ −0.35 to −0.62 against about −0.9 to −1.0, and ρ² 0.07–0.74. This is as the gap
   criterion predicts.

## Proposed follow-up (not registered): E3b

Redo the test with the **reference the registration itself called exact**:
- the exact chain with 64 seeds as the MLP reference, not a 16-seed network arm;
- **independent seeds per graph**, so each graph is its own test;
- the same margins and rules.

About 30 core-minutes. If E3b is supported, the paper can state boundary-layer universality as a measured regularity. As registered,
E3 is inconclusive.

## Paper

A Table 2 row: E3, inconclusive (underpowered). One sentence in App. C after Theorem 5, applied together with the S2′ outcome in one
page-gated pass.

## Addendum (2026-09-25): the chain column above is superseded

The "chain" 2Fχ values in the post hoc table (−0.379, −0.924, −0.991) came from `tf_scaling_layer.py`, 8 seeds. The E3b registered
reference uses the same estimator as the graph arms, with 64 seeds: −0.421 ± 0.015, −0.938 ± 0.013 and −0.967 ± 0.014 at
x = 0.25, 1 and 2 (F = 256). A third run, `theory/phase_points.py` (32 seeds; the figure data for Fig. 1(c)), gives −0.465 ± 0.023,
−0.944 ± 0.019 and −0.978 ± 0.013. The two larger runs agree within 1.6 SE; the 8-seed value at x = 0.25 was about 2 SE high.
Neither the paper nor the E3 verdict uses the old column.

