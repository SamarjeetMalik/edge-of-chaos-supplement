# Pre-registration: S-e2, does trainability collapse where the finite-width crossing sits?

Committed with `experiments/se2_sweep.py` before any S-e2 run. 2026-09-24.

## Why

S-e (Appendix I) found, **post hoc**, that at depth L = 4F a tanh MLP started at the finite-width crossing C_q barely leaves chance,
while one started at the exact linear boundary g_lin(F) trains, under every optimizer. With only two initializations, that cannot tell
"trainability collapses at C_q" from "trainability falls with the gain". This test separates the two. The depth L = 4F was chosen
*because* S-e showed the effect there; the widths (F = 128 is new), the gain grid and the rule are fixed here, before any sweep run.

## Design

- E1's tanh MLP (E1's exact weight draws, per-layer tensors; `se_train.py selftest`), MNIST PCA-64, depth L = 4F, F ∈ {16, 32, 64, 128}.
- 15 gains per width on a grid in s = ν√(F/3), with ν = log g − log g_lin(F), s ∈ [−0.5, 3.0]. In these units the exact-chain C_q
  sits at s_q = 1.556, 1.264, 1.149 and 1.087 (`se2_sweep.py predict`). The mean-field edge g = 1 sits at s ≈ −1/√(3F), inside the grid.
- SGD, learning rate tuned per (F, s) on seed 1000 over {1e-3, …, 1}, then 8 evaluation seeds, 3000 steps, batch 128.
- Score: test cross-entropy on 2000 examples, capped at chance (log 10).

## Statistic

The collapse point s_c(F) is the first grid position above the best-scoring gain where the seed-mean score crosses halfway between
that best score and chance (linear interpolation). Its CI comes from 4000 bootstrap resamples of the 8 seeds. Then
Δ_c(F) = s_c·√(3/F) = log g_c − log g_lin(F).

## Predictions and rule

- **C_q hypothesis:** the collapse tracks the finite-width crossing, so s_c is roughly constant in F and Δ_c ∝ F^{−1/2}. The slope of
  log Δ_c against log F is **−1/2**.
- **Fixed-gain rival:** the collapse sits at a fixed gain, so Δ_c is roughly constant and the slope is about **0**.
- The slope's 95% CI comes from bootstrapping each width's s_c.
  - **SUPPORTED** if the CI contains −1/2 and excludes 0.
  - **FALSIFIED** if it contains 0 and excludes −1/2.
  - **INCONCLUSIVE** otherwise, including a CI that contains both.
- **Secondary (reported, not scored):** s_c/s_q at each width. Values in [0.5, 2] mean the collapse is at the crossing's scale.
- **VOID** at a width if no collapse is found on the grid there. The verdict then uses the remaining widths if at least three
  are left.

## Executor

CPUs for F ≤ 64 and all eight GPUs for F = 128 (float64). The authors cleared use of the shared cards. Tuning finishes before
evaluation for each width group.
