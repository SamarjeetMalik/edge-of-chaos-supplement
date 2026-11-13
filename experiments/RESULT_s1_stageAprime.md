# S1 Stage A′ result (registered 35c3a2b): **STOP**

Fine-grid re-measurement of S-e2's collapse point: 16 seeds, Δs = 1/16, 16 gains per width, the neighbour-LR rule.
1024 eval runs plus 50 tune runs, 2026-09-24/25; F = 128 ran on GPUs 0 and 1, the other widths on the host CPUs.

| F | s_c [95% CI] | S-e2 (8 seeds, Δs = 0.25) | s_q | s_c/s_q |
|---|---|---|---|---|
| 16 | 1.024 [0.811, 1.074] | 1.074 | 1.556 | 0.66 |
| 32 | 1.185 [1.139, 1.268] | 1.264 | 1.264 | 0.94 |
| 64 | 0.715 [0.698, 0.719] | 0.628 | 1.149 | 0.62 |
| 128 | 0.509 [0.232, 0.529] | 0.568 | 1.087 | 0.47 |

## Re-scoring the six Stage A statistics (unchanged)

Leave-one-width-out errors at F = 16 / 32 / 64 / 128.

| statistic | LOO errors | RMSE | passes? |
|---|---|---|---|
| rival (fixed s_c) | +0.22 / +0.44 / −0.19 / −0.47 | 0.351 | — |
| merge | −0.02 / −0.35 / +0.13 / +0.26 | 0.227 | no (0.65× the rival's RMSE, needs ≤ 0.6×; misses 0.25 at F = 32 and 128) |
| gin | +0.10 / −0.49 / +0.04 / +0.27 | 0.287 | no |
| lchi | −0.18 / −0.44 / +0.12 / +0.51 | 0.353 | no |
| gspread, logq, erank | — | 0.75 / 0.87 / 1.49 | no |

**Decision (registered rule): STOP.** S1 ends, and the paper keeps S-e2 as a characterisation.

## What stands

- At F ≥ 64, training at L = 4F collapses well before C_q (s_c/s_q = 0.62 and 0.47), which confirms S-e2 at finer resolution.
- s_c(F) is **not monotone**: F = 16 and F = 32 differ beyond their CIs. That alone rules out a single-threshold predictor
  across these widths, and it is why every statistic misses F = 32.
- The F = 128 CI is wide on the low side ([0.23, 0.53]) because the loss curve there is noisy below the cliff.
