# Pre-registration: the ReLU edge shift at held-out widths

**Status: APPROVED by the author on 2026-09-26 ("approve the ReLU registration"), committed with `experiments/relu_confirm.py` before the
run.** No F = 24 or F = 1024 ReLU measurement exists before this commit.

## Claim under test
ReLU's mean-field root is simple (G = g/2 at g = 2), so the root-shift principle predicts an O(1/F) shift of the crossing. The
fixed-direction calculation gives the constant:

  F·(log g_× − log 2) ≈ P(F) := −F·(E log(χ²_K / F) + log 2), with K ~ Bin(F, ½),

summed exactly over the binomial. The exploratory run (`experiments/relu_edge.py`, F = 8, …, 512) matched P(F) within 1% for F ≥ 16. This
registration tests that agreement at two widths it did not use.

## Predictions (computed before the run)
| F | P(F) |
|---|---|
| 24 | 2.69609 |
| 1024 | 2.50400 |

## Design
- **Estimator:** identical to the exploratory run. log g_× = −2χ(1), exactly, by homogeneity. 2χ(1) is the time average of
  log(‖DWv‖²/‖v‖²) for W_ij ~ N(0, 1/F), σ_b = 0, with the state and tangent renormalized each layer.
- **Seeds:** fresh, from base 5550000.
- **F = 24:** 16 seeds × 400,000 layers.
- **F = 1024:** 180 seeds × 20,000 layers (planned F·SE ≈ 0.034).
- **Burn-in:** 2,000 layers per seed.

## Rule (fixed before running)
Per width, the 95% CI is the mean over seeds ± 1.96 SE.

| Verdict | Condition |
|---|---|
| **SUPPORTED** | both CIs lie within ±3% of P(F) |
| **REFUTED** | either CI lies entirely outside ±6% of P(F) |
| **INCONCLUSIVE** | otherwise |

## What it changes in the paper
- **SUPPORTED:**
  - Table 2 gains a row;
  - the ReLU remark and the §3 line say "confirmed at held-out widths (registered)";
  - the count becomes 17 predictions, 6 holding.
- **REFUTED or INCONCLUSIVE:** the Table 2 row reports it, and the ReLU claim in §3 is weakened accordingly.

## Execution
`python experiments/relu_confirm.py run --procs 180`, then `analyze`. One thread per process.
