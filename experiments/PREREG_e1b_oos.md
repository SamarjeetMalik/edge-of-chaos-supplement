# PREREG E1b — out-of-sample test of the C_q batch-gradient model (2026-09-19)

**Committed together with `experiments/e1b_oos.py` and `theory_out/e1b_oos_predictions.json`, before
`--measure` has ever been run.** No measurement exists at any of the settings below. The seeds (100–131)
have never been used.

## The model under test (fixed 2026-09-19 in `experiments/e1b_step2b_model.py`)

For the tanh MLP at its finite-width crossing C_q, the per-input backward signal log‖δ_b‖² does a zero-drift
walk from the output. Its spread across inputs grows at

  v = ψ'(F/2) · (3 E[c²]/E[c]² − 1)/2,   c = φ'(√q* ξ)²,  q* = mean-field fixed point at the frozen g_×.

The batch-gradient profile is ½ log Σ_b exp(X_b) over the B inputs, and its slope is fitted over layers ≥ L/8.
**Nothing is fitted to data.** The model was built at F ∈ {16, 32, 64}, L/F = 16, B = 128, where it matched
within 0.0/0.0/1.0 SE. Two caveats go with it: the nonlinear correction was chosen after a gap was seen, and
the variance is identified rather than derived. That is why an out-of-sample test comes before any paper claim.

## Predictions (frozen; from `--predict`)

| setting | F | L | L/F | B | new in | g_× | predicted slope | rival: linear limit |
|---|---|---|---|---|---|---|---|---|
| S1 | 128 | 2048 | 16 | 128 | width | 1.19038 | **0.00267** | 0.00257 |
| S2 | 32 | 256 | 8 | 128 | depth ratio | 1.52005 | **0.01513** | 0.01278 |
| S3 | 32 | 768 | 24 | 128 | depth ratio | 1.52005 | **0.01034** | 0.00901 |
| S4 | 32 | 512 | 16 | 32 | batch size | 1.52005 | **0.00989** | 0.00860 |
| S5 | 32 | 512 | 16 | 512 | batch size | 1.52005 | **0.01381** | 0.01184 |

For reference (in-sample), F = 32, L/F = 16, B = 128 gave 0.0121. The model therefore predicts a slope that
**falls with depth ratio** (S2 > 0.0121 > S3) and **rises with batch size** (S4 < 0.0121 < S5). Those shapes come
from the crossover between the log-sum's two regimes, not from a rescaling.

## Protocol (identical to step 2b, `experiments/e1b_step2b_precise.py`)

tanh MLP (`experiments/e1_depth.py` builder), weights at the frozen g_×, no biases, float64, at initialization
(no training). Inputs X ~ N(0, I₆₄) and random labels, drawn under `torch.manual_seed(0)` for each B.
Cross-entropy loss. Per seed: slope of ½ log‖G_ℓ‖² over layers ≥ L/8, plus the across-input variance rate of
log‖δ_b‖². 32 seeds (100–131) per setting.

## Decision rule

For each setting, z = (measured mean − predicted) / √(SE_meas² + SE_MC²).
- A setting is **VOID** if its measured 95% CI includes 0: it cannot reject the zero-slope rival, so it cannot
  test the model.
- **SUPPORTED** if Σ z² over the informative settings is at most the 95% point of χ² with that many degrees
  of freedom (11.07 for 5), **and** every informative |z| ≤ 3.
- **FALSIFIED** otherwise.
- **VOID overall** if fewer than 3 settings are informative.

## Secondary (reported, no verdict)
- The linear-limit rival (v = ψ'(F/2)): its z-scores, as a check on whether the nonlinear correction matters
  out of sample. At these settings the two models differ by 4–18%, so this is expected to be weakly
  discriminating.
- The across-input variance rate against v, per setting.
