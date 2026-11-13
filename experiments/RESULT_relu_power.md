# Result: ReLU power follow-up at F = 1024 (registered)

Registration: `experiments/PREREG_relu_power.md` (commit 0b96be1, author-approved, before the run). It was registered AFTER the
inconclusive `RESULT_relu_confirm.md` and is reported together with it. The runner is checksum-identical (6eb24218…); the imported
estimator is unchanged (4f6bb5e1…). Run 2026-09-26, 14:05–14:29: 200 fresh seeds × 63,000 layers, CPU.

## Registered verdict: **SUPPORTED**

F(log g_× − log 2) = **2.5016 ± 0.0200**, against the predicted 2.50400: an error of −0.10%, with a 95% CI of [2.4625, 2.5408], i.e.
[−1.66%, +1.47%], inside ±3%.

**Together with the first run:**
- F = 24: +0.31% (inside the band);
- F = 1024, first run: −1.16%, INCONCLUSIVE for lack of power;
- F = 1024, powered: −0.10%, SUPPORTED.

The ReLU crossing shifts as 5/(2F), at widths not used to form the prediction.

## Paper (as registered for SUPPORTED)
- **Table 2:** keeps the first ReLU row (inconclusive) and adds the powered rerun (confirmed). The paper now counts 18 predictions:
  6 hold, 8 inconclusive.
- **§3:** "…a simple root (G = g/2) and a registered 5/(2F) shift".
- **App. C remark:** reports both runs.
