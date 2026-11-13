# Pre-registration: E4b, the hub-graph residual at F = 512 with converged depth

**Status: APPROVED by the author on 2026-09-25 ("approve E4b, run it") and committed with `experiments/e4b_hub.py` before the run.**
Before approval only the `graphs` mode (spectra, below) had been run, which computes no outcome. Runs with one BLAS thread per process
(OMP/OPENBLAS/MKL_NUM_THREADS = 1). That changes wall time only.

## Why

E4 (RESULT_e4_hub_residual.md) confirmed that hub-dominated graphs are displaced 1.2–1.4× as much as Erdős–Rényi controls at F = 64–256.
At F = 256 the CI was [1.05, 1.35]. Its F = 512 conclusions were withdrawn because the ER controls had not converged at L = 1600: their
L = 3200 spot value moved 17%. The paper therefore says only "displaced more at the widths tested", and makes no claim about large F.
E4b asks the one question E4 could not answer, with depth that converges.

## What the theory predicts (unchanged from E4)

To cubic order in the layer and the window, the graph is an MLP with cubic coefficient scaled by π₄. The window law's constant is
scale-free, so **the leading hub/ER ratio should tend to 1**. The residual is next-order (r₆ = π₆/π₄², plus components orthogonal to the
top eigenvector), of relative size about F^{−1/2}. **Prediction: R(512) < R(256)**, with R(512) not necessarily in [0.9, 1.1].

## Design

- **Graphs:** **new instances.** Generator seeds are (21, 22, 23); E4 used (11, 12, 13). Families and sizes are unchanged:
  - hub arm: BA m = 2, BA m = 3 and power-law cluster (m = 2, p = 0.3) at n ∈ {128, 256}, 18 graphs;
  - control arm: ER with mean degree 6, 6 graphs.
  All 24 are checked connected and non-bipartite.
- **Settings:**
  - F ∈ {256, 512}, both at **L = 3200** with burn-in L/4. This is E4's converged depth at F = 256, and twice what failed at F = 512.
  - s-grid [0, 6], 25 points; 32 fields per cell; common random numbers across gains; field seeds from 191000.
- **Depth check:** L = 6400 at F = 512 on one graph per family (the n = 256, seed 21 instances: 4 graphs).
- **Estimator and analysis:** E4's, unchanged:
  - `ed_reimpl.chi_graph`;
  - pooled crossing (the first sign change of the field mean; **per-group first sign changes are never averaged**);
  - R(F) = mean Δ× (hub) ÷ mean Δ× (ER);
  - 2000-resample bootstrap over graphs within each arm and over fields within each graph.
- **Runner:** `experiments/e4b_hub.py`. It imports E4's `cross` and `stats` and copies E4's field function with the new constants.

## Rules (fixed before running)

**Depth validity (checked first).** At F = 512, the L = 6400 value must be within 10% of the L = 3200 value on **all four** spot graphs.
If not, the verdict is **DEPTH-LIMITED**: F = 512 conclusions are withdrawn, and only the F = 256 replication is reported.

**At F = 512:**
- **H1, CLOSES:** the 95% CI of R(512) lies inside [0.9, 1.1].
- **H2, PERSISTS:** the 95% CI of R(512) lies entirely above 1.2.
- **INCONCLUSIVE:** otherwise.

**H3, trend** (secondary, registered): the CI of R(512) − R(256) lies below 0.

**F = 256 replication** (secondary, registered): the CI of R(256) excludes 1, as E4 found on different instances.

**Predictors** (reported, not in the verdict): Spearman correlation of each graph's excess with r₆, π₄, d_max/d_mean and the gap at F = 256
and 512. The registered direction is positive for r₆, as in E4.

## What it changes in the paper

- **CLOSES:** the introduction and the §5 Graphs paragraph say the hub residual closes by F = 512. Table 2's E4 row gains "closes at 512
  (E4b)".
- **PERSISTS:** "hub-dominated graphs stay displaced about R(512)× as much as ER at F = 512", with the predictor that tracks it.
- **INCONCLUSIVE with H3 true:** "the hub excess shrinks with width (R(256) → R(512))". This is the prediction's direction, stated as a
  trend and not as closure.
- **INCONCLUSIVE with H3 false, or DEPTH-LIMITED:** the wording is unchanged, and App. J reports E4b.

## Compute (from E4's timing: 365 ms/layer at F = 256, 808 ms/layer at F = 512, n = 256, 25 gains)

| Arm | Cost |
|---|---|
| F = 512, L = 3200: 24 graphs × 32 fields × 0.72 h | about 550 core-hours |
| F = 256, L = 3200: 24 × 32 × 0.32 h | about 250 core-hours |
| Depth check, F = 512, L = 6400: 4 × 32 × 1.44 h | about 185 core-hours |

About **990 core-hours: 5.5–6 hours on 180 cores, CPU only**, with no GPU. The n = 128 graphs cost about half, so the true total is lower.

## Spectra at registration (`e4b_hub.py graphs`)

- **Hub:** π₄ 0.044–0.077, r₆ 1.84–2.54, d_max/d_mean 5.6–10.6, gap 0.62–0.84.
- **ER:** π₄ 0.007–0.014, r₆ 1.33–1.52, d_max/d_mean 2.0–2.5, gap 0.69–0.72.

π₄ and d_max/d_mean separate the arms completely. **Unlike E4, r₆ does not overlap either.** So the r₆ predictor is confounded with arm
membership here, and it cannot be read as evidence for r₆ over π₄.

## Execution

`python experiments/e4b_hub.py run --procs 180`, then `analyze`. The runner prints nothing about outcomes while running.
