# Result: ReLU edge shift at held-out widths (registered)

Registration: `experiments/PREREG_relu_confirm.md` (commit b4d2f80, author-approved, before the run). The runner is checksum-identical on
the server (4f6bb5e1…). Run 2026-09-26, 13:53–14:00, 196 seed runs, CPU.

## Registered verdict: **INCONCLUSIVE** (underpowered at F = 1024; not a refutation)

| F | measured F(log g_× − log 2) | 95% CI | predicted P(F) | error | CI within ±3%? |
|---|---|---|---|---|---|
| 24 | 2.7043 ± 0.0050 | [2.6945, 2.7142] | 2.69609 | +0.31% | yes |
| 1024 | 2.4750 ± 0.0372 | [2.4020, 2.5479] | 2.50400 | −1.16% | no: the lower end is −4.1% |

Neither CI lies outside ±6%, so the result is not REFUTED. The F = 1024 standard error (0.037) came out slightly above the planned 0.034,
and the CI half-width (0.073) is larger than the margin the ±3% band leaves around a −1.2% point estimate.

## Paper (as registered for INCONCLUSIVE)
- **Table 2:** a new row. The paper now counts 17 predictions: 5 hold, 8 inconclusive.
- **§3:** the ReLU line is weakened to "measured, an O(1/F) shift".
- **App. C ReLU remark:** reports both widths and the verdict.

Also on 2026-09-26, the final build was checked: `verify_proofs --full` passes **42/42** (`theory_out/verify_final_submission.log`).
