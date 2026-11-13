# Pre-registration: S1 Stage A′, re-measuring the S-e2 collapse point (author-approved 2026-09-24)

Committed with `experiments/s1_stageAprime.py` before any Stage A′ run.

## Why

Stage A (`RESULT_s1_stageA.md`, exploratory) found no statistic at initialization that predicts S-e2's collapse point
s_c(F) convincingly. The best, the merge statistic, had a leave-one-out RMSE of 0.27 against the fixed-s_c rival's 0.39.
The target was too noisy for that comparison to mean much:
- s_c comes from 8 seeds on a grid with steps of 0.25;
- the loss curves at F = 16 and 32 are not monotone;
- every statistic missed F = 32 by 0.4–0.55.

Stage A′ re-measures s_c. It then re-scores the six Stage A statistics, **unchanged**, against the new values, and decides
whether S1 continues.

## Design

- **Network, data, training and score:** as in S-e2 (`se2_sweep.train_g`: E1's tanh MLP, L = 4F, MNIST PCA-64, SGD for
  3000 steps with batch 128, test cross-entropy on 2000 examples capped at chance).
- **Widths:** F ∈ {16, 32, 64, 128}.
- **Grid:** s on multiples of 1/16 within s_c^{S-e2}(F) ± 1/2, which is 16 gains per width (`s1_stageAprime.py grid`).
- **Seeds:** 16 fresh ones, 2001–2016.
- **Learning rate:** at each fine gain, the better of the two S-e2 tuned rates at the neighbouring S-e2 grid gains, judged
  on S-e2's tuning seed at this gain; one candidate if they agree. Reason: near the collapse, S-e2's tuned rate jumps, for
  example from 0.001 to 0.03 at F = 64, and the rate at the chance-level gain is arbitrary. Taking the nearest gain's rate
  would bias s_c low. This adds 50 tuning runs in total.
- **Statistic:** s_c as defined in S-e2 (the halfway crossing above the best gain). The CI is a 4000-resample bootstrap over
  the 16 seeds.
- **Executor:**
  - F = 128 on GPUs 0 and 1 (the author's cap is 2 cards). About 290 runs, roughly 8–9 h wall. The estimate given when this
    was approved (6–10 GPU-hours) was too low and has been corrected.
  - F ≤ 64 on the host CPUs, after E1 finishes.

## Decision rule (fixed now)

**Re-scoring.** For each of the six Stage A statistics (merge, gspread, gin, erank, lchi, logq), with their curves from
`theory_out/s1_stageA.json` and **no changes**:
1. calibrate a threshold on three widths;
2. predict the fourth width's s_c as the first crossing;
3. record the error.

The rival predicts the mean s_c of the other three widths.

**GO to Stage B** with statistic X if X's four leave-one-out errors are all at most 0.25 in absolute value **and** X's RMSE
is at most 0.6 times the rival's RMSE. If several pass, take the lowest RMSE. Stage B is then pre-registered separately,
with held-out cells: MNIST F = 256 at L = 4F, MNIST F = 64 at L = 8F, and CIFAR-10 at F = 32 and 64 with L = 4F.

**STOP** otherwise. The paper keeps S-e2 as a characterisation (collapse precedes C_q at large width), and S1 ends.

**Reported regardless:** the new s_c(F) with CIs, and whether s_c is monotone in F beyond its CIs.
