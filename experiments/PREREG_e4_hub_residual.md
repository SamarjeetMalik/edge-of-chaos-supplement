# Pre-registration: E4, the hub-graph residual at larger width

**Status: APPROVED by the author on 2026-09-25 and committed with `experiments/e4_hub.py` before the run.** Before approval only the `graphs` (spectra) and `time` (cost) modes had been run; no outcome had been computed.

## Why

E2's post hoc depth check (`RESULT_e2_corpus.md`) found that on two hub graphs (BA m = 2 and a power-law cluster graph, n = 256) the
depth-converged displacement Δ× = s×√(3/F) stays about 1.4× that of an Erdős–Rényi control at F = 128–256:
- 0.16–0.17 against 0.12 at F = 256;
- 0.27–0.29 against 0.19 at F = 128.

The paper's introduction now says graphs match the MLP at large width "except on hub-dominated graphs". That rests on **one graph per
family**, and it has to be confirmed or retracted.

## What the theory predicts (derived before running)

In the layer and the window the state aligns with the top eigenvector v of A. To cubic order the graph is then an MLP whose cubic
coefficient is scaled by π₄ = Σvᵢ⁴, and the window law's constant is scale-free (κ₂ = 1/3 is independent of the cubic coefficient).
So **the leading window law, and hence the hub/ER ratio, should tend to 1 as F → ∞**. The graph enters only at the next order: through
r₆ = π₆/π₄² ≥ 1 (with equality exactly for regular graphs), and through the components orthogonal to v. Both are O(ν) ~ F^{−1/2}
relative. So we expect the residual to be **shrinking** with F, and not necessarily gone at F = 512.

## Design

- **Graphs** (`e4_hub.py graphs`):
  - hub families BA m = 2, BA m = 3 and power-law cluster (m = 2, p = 0.3), at n ∈ {128, 256}, graph seeds {11, 12, 13}: **18 hub graphs**;
  - controls: Erdős–Rényi with mean degree 6 (giant component), same sizes and seeds: **6 graphs**;
  - all are checked connected and non-bipartite.
  - Spectra (gap, π₄, r₆, d_max/d_mean) are recorded at registration.
- **Settings:**
  - F ∈ {64, 128, 256, 512};
  - L = 1600 with burn-in 400 (E2 showed L = 1600 and 6400 agree on hub graphs at F ≤ 256);
  - **depth spot check:** L = 3200 at F = 512 on one graph per family;
  - s-grid [0, 6], 25 points; 32 fields per cell; common random numbers across gains.
- **Estimator:** `ed_reimpl.chi_graph` (independent Benettin, tanh, σ_b = 0, node-uniform input, graph-active ray).
- **Pooled crossing:** the first sign change of the field mean. **Per-group first sign changes are never averaged** (the E-f lesson).
- **Family ratio:** R(F) = mean Δ× over hub graphs ÷ mean Δ× over ER graphs. The CI is a 2000-resample bootstrap over graphs within each
  arm and over fields within each graph.

## Rules (fixed before running)

**At F = 512:**
- **H1, CLOSES:** the 95% CI of R(512) lies inside [0.9, 1.1].
- **H2, PERSISTS:** the 95% CI of R(512) lies entirely above 1.2.
- **INCONCLUSIVE:** otherwise.

**H3, trend** (secondary, registered): the CI of R(512) − R(128) lies below 0, meaning the gap shrinks with width, as the next-order
argument predicts.

**Depth validity:** at F = 512 the L = 3200 spot values must agree with L = 1600 within 10%. If not, the verdict is reported as
**depth-limited**, and F = 512 conclusions are withdrawn.

**Predictors** (reported, not in the verdict): Spearman correlation of each graph's excess (Δ×/mean ER Δ× − 1) with r₆, π₄, d_max/d_mean
and the spectral gap at F = 256 and 512. The **registered direction is positive for r₆**.

## What it changes in the paper

- **CLOSES:** delete "except on hub-dominated graphs" from the introduction; App. J reports the approach.
- **PERSISTS:** keep it, with R(512) and the predictor that tracks it (one sentence plus a table in App. J).
- **INCONCLUSIVE with H3 true:** "on hub-dominated graphs the displacement exceeds the MLP's at moderate width, and the gap shrinks with
  F".
- **INCONCLUSIVE with H3 false:** the clause becomes "hub-dominated graphs are displaced more at the widths tested (App. J)", with no
  claim about large F.

Table 2 gains a row in every case.

## Compute

Timing (`e4_hub.py time`, 2026-09-25, n = 256, 25 gains): 365 ms/layer at F = 256 and 808 ms/layer at F = 512.
- One field at F = 512, L = 1600 takes 0.36 CPU-hours; at L = 3200, 0.72 CPU-hours.
- Totals: about 280 core-hours for F = 512, 120 for F = 256, about 40 for F ≤ 128, and about 90 for the depth spot check. That is **about
  530 core-hours, 3–4 hours on 180 cores. CPU only**, so the GPU amendment is not needed.

**Spectra at registration** (`e4_hub.py graphs`):
- hub graphs: π₄ between 0.034 and 0.093, r₆ between 1.78 and 2.71, d_max/d_mean between 4.9 and 13.1, gap between 0.59 and 0.84;
- ER controls: π₄ between 0.007 and 0.021, r₆ between 1.42 and 2.09, d_max/d_mean between 2.2 and 3.1, gap between 0.68 and 0.74.

π₄ separates the arms completely; r₆ overlaps (er6-n128-s13 has r₆ = 2.09). The full table is in the `graphs` output, stored with the
registration commit.

## Execution

`python experiments/e4_hub.py run --procs 180`, then `analyze`. The runner prints nothing about outcomes while running.
