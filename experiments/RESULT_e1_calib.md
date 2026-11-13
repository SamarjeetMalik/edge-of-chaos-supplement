# E1 result: the calibration gate is VOID; the tanh test was not run (2026-09-18)

Pre-registration `PREREG_e1_depth.md` (6d97b08) with Amendment 1 (4684622). Run on the GPU server
(GPUs 0 and 6 only, 16 shards), MNIST, float64. 450 calibration rows are in `iclr_out/e1_calib/`.

## The pre-registered outcome
At r = 8 the linear control detected its gap at **1 of 3** widths (the rule needs 2):

| F | Δ_lin at r = 8 | detects |
|---|---|---|
| 16 | −0.081 [−0.191, +0.042] | no |
| 32 | +0.108 [+0.047, +0.167] | yes |
| 64 | −0.072 [−0.190, +0.057] | no |

**Gate: VOID.** The tanh test (H1, H2) is not run as a verdict test, as pre-registered. No tanh or Adam
row exists.

## Diagnosis (run after the result; exploratory)

1. **The control was misconceived, not merely underpowered.** Per-layer gradient norms at initialization
   (`experiments/e1_gradient_profile.py`) show the linear gap L1 − L0 is **flat across layers**: 9.4–11.0
   nats at F = 16, L = 256, and 8.3–8.9 at F = 64, L = 1024. In a linear chain the gradient at layer ℓ is
   (forward norm to ℓ) × (backward norm from ℓ) ≈ e^{−ℓ/2F}·e^{−(L−ℓ)/2F} = e^{−L/2F}, **the same at every
   layer**. So the exponent gap is a single global rescaling, and per-arm learning-rate tuning absorbs it by
   construction. The pre-registration's mechanism ("the layers see effective learning rates spread by up to
   that factor, which one global learning rate cannot absorb") is **wrong** for the linear control.
2. **The learning-rate grid is too high at the bottom for the deepest cells.** At F = 64, L = 1024 the L1 arm
   diverged at all seven learning rates, including 3e-4, so its "tuned" rate is really a divergence. 48 of
   240 evaluation runs diverged.
3. **Deep cells sit at a floor.** For r ≥ 4 both linear arms end at loss 1.8–2.3 against chance 2.303.
4. **The tanh arms differ in a way the theory did not predict.** A0 (g = 1) is flat, like the linear arms,
   with gradients around e^{−10} to e^{−13}. A1 (C_q) is **not** flat: 8.0 nats of spread across layers at
   F = 16 and 4.4 at F = 64, largest near the input. A1 − A0 falls from 16 to 9 nats across depth. So there is
   a genuine non-global difference, but it is the reverse of the pre-registered picture, which had g = 1
   non-uniform and C_q uniform.

## What this means for the paper
- The significance argument built on E1, that the displacement matters once L ≳ 2F through a
  depth-dependent gradient scale, **does not stand as stated**. Where the network is in the linear regime,
  the 1/(2F)-per-layer gap is a global factor that a tuned learning rate removes at any depth.
- That arguably *strengthens* "the crossing is a diagnostic, not an initialization prescription". The
  earlier null grid is explained without appeal to L/(2F) ≤ 1.
- The tanh A1 gradient spread is an open, unexplained observation. It is not evidence for or against
  anything pre-registered.
