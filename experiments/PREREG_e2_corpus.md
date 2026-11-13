# Pre-registration: E2, the zero-bias width law on a larger graph corpus

Approved by the author on 2026-09-25 and committed with `experiments/e2_corpus.py` before the run. Nothing had been run beyond
timing (about 20 layers on three graphs).

## Why

The paper's zero-bias width law on graphs rests on 24 graphs with n ≤ 97. Its pooled exponent is −0.56 [−0.66, −0.46]
(E-g). E2 asks two things:
- whether the same law holds on about 100 graphs up to n = 500, in families the paper never used;
- whether graph structure matters less as width grows ("graphs matter at small width", §5).

Everything is computed on CPUs, and no data is downloaded.

## Corpus: 92 graphs (`e2_corpus.py graphs`)

- **Legacy:** the 62 non-regular connected graphs of the repo's 65-graph corpus (`e8_out/e8_corpus.json`, n = 8–97; TU and
  synthetic). Regular graphs are dropped because with node-uniform input they reduce exactly to the MLP (E1).
- **New, non-bipartite:** seven families at n ∈ {128, 256, 500}, seed 1:
  - Barabási–Albert with m = 2 and with m = 3;
  - Erdős–Rényi with mean degree 6 (giant component);
  - Watts–Strogatz with k = 4, p = 0.2;
  - a two-block SBM with within-block mean degree 10 and between-block 2 (giant component);
  - a random geometric graph with mean degree about 6 (giant component);
  - a power-law cluster graph with m = 2, p = 0.3.

  That is 21 graphs.
- **New, bipartite, reported only:** random tree, 2-D grid and BA with m = 1 at the same sizes (9 graphs). Bipartite fields are
  flat near C_lin, so a crossing is ill-conditioned (E-f, E-d). E1 tested this class at field level.
- In total, 61 non-bipartite graphs enter the tests.

## Measurement

- **Model:** tanh, σ_b = 0, node-uniform input, graph-active ray.
- **Widths:** F ∈ {16, 32, 64, 128, 256}.
- **Estimator:** `ed_reimpl.chi_graph` (independent Benettin), L = 400 with 100 burn-in layers, common random numbers across
  the gain grid within a field.
- **Gain grid:** 20 gains in s = ν√(F/3), s ∈ [0, 3.5].
- **Pooled crossing:** the mean of 64 fields, then the first sign change by interpolation. A 2000-resample bootstrap over fields
  gives the CI.
- **Compute:** measured at 1–73 s per field; about 50 CPU-hours in total, roughly 30 minutes on 180 cores.

## Predictions and rules (fixed before running)

**H1: an F^{−1/2}-type law, per non-bipartite family.** For each family (legacy, ba2, ba3, er6, ws4, sbm2, geo, plc), take the
family-mean crossing Δ×(F) = s̄×(F)·√(3/F) and fit the least-squares slope of log Δ× on log F over the five widths, with a CI
from the field bootstrap.
- *Reference:* the exact chain (MLP) has slope **−0.64** over this range (s_q = 1.56 → 1.04), steeper than the asymptotic
  −1/2 because of pre-asymptotic curvature. A rule demanding a CI containing −1/2 would fail even for the exact theory.
- **The family passes** if its point slope is in [−0.8, −0.4] and its CI lies strictly inside (−1, 0), that is, it excludes
  both a fixed-gain law (0) and an F⁻¹ law (−1).

**H2: graphs matter less at large width.** Let SD(F) be the between-graph standard deviation of the pooled crossing s×
across the 61 non-bipartite graphs, and fit the slope of log SD on log F. The CI comes from resampling graphs. **H2 passes** if
the CI lies strictly below 0.

**Verdicts.**
- **SUPPORTED:** every family passes H1, and H2 passes.
- **REFUTED:** some family's slope CI lies entirely outside (−1, 0).
- **INCONCLUSIVE:** otherwise.

A graph with no crossing on the grid at some width is reported, and dropped from that width's family mean.

## What it changes in the paper

**If SUPPORTED:** the §5 corpus sentence and Limitations ("graphs are small, n ≤ 97") are updated to 61 graphs up to
n = 500, with a table in Appendix J. **Otherwise:** the result is reported as registered, and the n ≤ 97 limitation stays.

## Execution

`python experiments/e2_corpus.py run --procs 180`, then `analyze`. The runner prints nothing about outcomes while running.
