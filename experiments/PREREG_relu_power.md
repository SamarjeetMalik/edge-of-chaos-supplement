# Pre-registration: power follow-up of the ReLU check at F = 1024

**Status: APPROVED by the author on 2026-09-26 ("approve the ReLU power follow-up"), committed with `experiments/relu_power.py` before
the run.**

## Why this exists (disclosed)
The registered check `PREREG_relu_confirm.md` (b4d2f80) came back INCONCLUSIVE at F = 1024:
- measured 2.4750 ± 0.0372 against the predicted 2.50400 (−1.16%);
- CI [2.402, 2.548], whose lower end, −4.1%, falls outside the ±3% band;
- **the cause was power, not a clear miss.**

This follow-up is registered **after seeing that result**, and it is reported together with it. Neither result replaces the other.

## Design
- **Estimator, prediction and rule:** unchanged. P(1024) = 2.50400, the exact fixed-direction value.
- **Width:** F = 1024 only.
- **Seeds:** 200 fresh seeds from base 6660000, × 63,000 layers after a 2,000-layer burn-in. That is 12.6M layers, 3.5× the first run.
- **Expected precision:** F·SE ≈ 0.020, so a 95% CI of about ±1.6%.
- **Why 3.5× and not 2.5×:** at 2.5× the CI would be about ±1.8%. A true offset near the first run's −1.2% would then give a lower end
  of about −3.0%, too close to the band edge to be informative.

## Rule (as in the first registration)
| Verdict | Condition |
|---|---|
| **SUPPORTED** | the 95% CI lies within ±3% of 2.504 |
| **REFUTED** | the CI lies entirely outside ±6% |
| **INCONCLUSIVE** | otherwise |

## What it changes in the paper
Table 2 keeps the first row (INCONCLUSIVE) and adds a second row for this follow-up.
- **SUPPORTED:** the count becomes 18 predictions, 6 holding. The §3 ReLU line may say "confirmed at F = 1024 by a registered,
  adequately powered check (after an underpowered one)".
- **INCONCLUSIVE:** 18 predictions, 9 inconclusive; the §3 line is unchanged.
- **REFUTED:** 18 predictions, one more refuted; the §3 line says that the 5/(2F) constant fails at F = 1024.

## Execution
`python experiments/relu_power.py run --procs 200`, then `analyze`. One thread per process.
