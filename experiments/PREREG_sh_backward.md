# Pre-registration: does the backward signal switch from vanishing to exploding at the finite-width crossing? (S-h)

Written on 2026-11-13 (evening UTC, 2026-11-14 in the authors time zone), during the discussion phase, before any registered cell was run. A first version carried a wrong
time of day (19:35Z, later than its own first time stamp); it was corrected before any run and re-stamped, and the first receipts are kept in `TIMESTAMPS/earlier/`. The SHA-256 of this file is sent to two RFC 3161
time-stamp authorities and to OpenTimestamps **before** the first registered run (the receipts are in `TIMESTAMPS/receipts/prereg_sh_backward.*`).
It was prompted by the reviewers' question whether the corrected threshold helps "learning or propagation", and by our own answer so far: the
input-merging test (forward, nearby inputs) is confirmed, but no registered test shows a training benefit.

## The question
Training sends a *backward* signal through the depth: the error at the output is multiplied layer by layer by the transposed Jacobian. If the
linearized threshold were the right place for that signal to be neither vanishing nor exploding, a network initialized there would pass
gradients unchanged. Theory says it does not: the transposed Jacobian product has the same top Lyapunov exponent chi* as the forward tangent, so
the backward signal changes from vanishing to exploding where chi* changes sign, at the finite-width crossing C_q, a distance sqrt(3/F) past
the linearized threshold. Between the two the backward signal vanishes at the rate of the band, about 1/(2F) per layer.
This is a statement about the quantity training actually uses. It is **not** a test of whether training is better (that was tested and not shown).

## What has been seen before writing this
- The forward statements: the exact chain's C_q at F = 32 and 128 (1.264 and 1.087 in units nu sqrt(F/3), from `PREREG_sg_merge.md`), and the
  confirmed input-merging test.
- The code was checked against torch autograd at F = 8, L = 24 (worst relative difference 3.8e-15) and timed on **one draw at F = 32, L = 512**
  (not a registered cell, discarded): the median backward rate was -0.0749, -0.0088 and +0.0346 per layer at s = -0.5, 0.95 and 2.5 (tanh), and the
  linear control crossed zero between s = -0.5 and 0.47. Nothing else has been computed.

## Setting (fixed)
`experiments/sh_backward.py`. Tanh MLP, sigma_b = 0, the layer map of `experiments/sg_merge.py` (g = sigma_s^2 + 1/4, weights N(0, 1/F)), float64,
F in {32, 128}, depth L = 16F, gain grid s = nu sqrt(F/3) in [-0.5, 2.5], 32 points (the grid of `sg_merge.py`). Inputs: 64 MNIST PCA-64 vectors
per draw (the cache of `sg_merge.py`), 16 draws (seeds 900 to 915), weights shared across the gain grid. Loss l = u . h_L with u a random unit
vector per draw. The error is back-propagated exactly (delta_{l-1} = (delta_l * (1 - h_l^2)) M_l^T), no autograd.
Statistic per sample: r = (log|delta_{L/10}| - log|delta_{9L/10}|) / (0.8 L), the growth rate of the backward signal per layer toward the input.
M_h(g) = median over samples and draws of r. **Linear control:** the same weights with phi = identity.

## Prediction and rule (fixed)
Switch s_h = the first sign change of M_h along the grid (linear interpolation), 95% interval by bootstrap over the 16 draws (4000 resamples).
Units: nu sqrt(F/3), so the linearized threshold is 0 and the leading-order law is 1. s_q = 1.264 (F = 32), 1.087 (F = 128).
- **VOID** if the linear control's own switch is not within +-0.3 of 0 (it must find its own threshold), or if fewer than 12 of the 16 draws are finite.
- **FALSIFIED** if M_h has no sign change, or its interval contains 0 (the backward signal switches at the linearized threshold).
- **SUPPORTED** if the interval excludes 0 and s_h >= 0.7 s_q (as in the forward test).
- **INCONCLUSIVE** otherwise.
The test is supported only if both widths are. One-sided by construction (it asks whether the switch is clearly past the linearized threshold); it does
not test that s_h equals s_q.

## Exploratory, reported whatever it shows (not part of the rule)
The log of the gradient ratio between layers L/10 and 9L/10 (in nats, over 0.8 L layers) at the linearized threshold and at the exact C_q; this is
the size of the effect that a user who initializes at the linearized threshold would see.

## What a positive result would and would not show
- **Positive:** "the backward signal is balanced at the finite-width crossing, and at the linearized threshold it decays at about 1/(2F) per layer,
  a factor of about exp(0.8 L / (2F)) = e^6.4 over the middle 80% of a net of depth L = 16F." A property of the signal a trainer uses; a second setting, besides input merging, where the corrected threshold is the
  right one and the linearized one is not.
- **Not shown by it:** that training from C_q beats training from the linearized threshold. Registered training tests did not show that, and this
  one does not revisit them.

## Checklist before running
- [x] Rule fixed above; analysis in `experiments/sh_backward.py analyze`.
- [x] Self-test against autograd PASS; one timing draw seen and disclosed above.
- [x] This file and the script committed together, before any registered cell.
- [ ] Digest stamped by two RFC 3161 authorities and OpenTimestamps, then the runs.
