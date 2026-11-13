# S1 Stage A (exploratory, 2026-09-24): statistics at initialization against S-e2's collapse point

**Setup.** `experiments/s1_stageA.py`. The networks are S-e2's own (same seeds, gains and data): 4 widths × 15 gains ×
8 seeds = 480 networks, with no training. Scoring is leave one width out. A threshold is calibrated on three widths, and
the fourth width's s_c is predicted as the first crossing of that threshold. The rival predicts a fixed s_c equal to the
mean of the other three.

S-e2's collapse points s_c: 1.074, 1.264, 0.628 and 0.568 at F = 16, 32, 64 and 128.

## Results

LOO errors are listed at F = 16 / 32 / 64 / 128.

| statistic | LOO errors | RMSE |
|---|---|---|
| rival (fixed s_c) | +0.25 / +0.51 / −0.34 / −0.42 | 0.392 |
| **merge** (median log(1 − cos) of natural cross-class pairs, last hidden layer) | −0.06 / −0.43 / +0.26 / +0.20 | **0.274** |
| gin (log ‖∂L/∂W₁‖) | +0.08 / −0.55 / +0.22 / +0.24 | 0.320 |
| lchi (L·2χ̂) | −0.22 / −0.52 / +0.26 / +0.45 | 0.386 |
| gspread (layer spread of the log gradient) | −0.87 / −0.68 / +0.33 / +0.38 | 0.605 |
| logq (log mean z_L²) | −0.61 / −0.61 / +0.46 / +1.47 | 0.883 |
| erank (effective rank / F) | nan / −0.51 / +1.41 / +2.17 | 1.523 |

## Reading

**No strong candidate.** The merge statistic is best, but it is within one grid step (Δs = 0.25) at only 2 of 4 widths,
and its values at s_c (−2.4, −1.4, −3.2, −2.9) are not one threshold.

**Every statistic misses F = 32 by 0.4–0.55.** S-e2's s_c there, 1.26 [0.99, 1.33], and at F = 16, 1.07 [0.98, 1.27],
come from loss curves that are not monotone in s. The 0.25 grid step caps precision everywhere.

**The target is the weak link.** A predictor cannot be scored better than the target is measured.

## Recommendation

Before any Stage B pre-registration, add **Stage A′: re-measure s_c**.
- Fine grid Δs = 0.0625 over the collapse region at F = 16–128 (L = 4F), 16 seeds, the S-e2 protocol otherwise.
- Pre-register the re-measurement itself (what counts as s_c, and its CI).
- Then re-score these six statistics on the new s_c *without changing them*, and pre-register Stage B with the winner.
- Kill criterion: if the re-measured s_c(F) is still non-monotone in F beyond its CIs, S1 is dropped. The paper then
  keeps S-e2 as a characterisation.
- Cost: about 6–10 GPU-hours on the 2 permitted cards.
