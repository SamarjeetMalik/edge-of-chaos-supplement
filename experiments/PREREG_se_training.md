# Pre-registration: S-e, does the initialization gap survive training that cannot rescale it away?

**Status: REGISTERED 2026-09-24 (Stage 0 gate and Stage 1 design), committed before any S-e run.** The authors decided the open
items: a second task *and* MNIST; Adam as a fourth condition; a budget of up to about 2 GPU-days. The Stage 1 prediction
*direction* is fixed in an amendment after Stage 0 and before any training, as the draft specified.

## What earlier tests leave open

- **E1 (void).** Between C_lin and C_q, a *linear* network's gradient gap is one global factor, about e^{−L/(2F)} at every
  layer, so tuning the learning rate per arm removes it. E1's tanh arms were never run, because its linear-control gate came
  back void.
- **The E1 decomposition.** At C_q the *tanh* network's batch-gradient profile is not flat. It spreads by 8.0 nats across
  layers at F = 16 and 4.4 at F = 64, largest near the input, while at g = 1 it is flat. That spread comes from the tail of
  per-example norms (log-normal across inputs). **No single global learning rate can absorb a spread across layers.**
- **S-g Stage 2 (null).** At L ≥ F the scalar-output NTK is close to rank one at every gain, in tanh and linear networks alike.
  A kernel-regression arm would therefore show nothing, and is dropped.

So the one live candidate for a training consequence is the tanh network's cross-layer gradient spread, under optimizers that
do not rescale per layer.

## Stage 0 (exploratory, cheap; gates Stage 1). Runner: `experiments/se_stage0.py`

At initialization, with F ∈ {16, 32, 64}, L/F ∈ {1, 4, 16}, and g ∈ {1 (mean-field edge), g_lin(F), C_q (E1's frozen g_x), and a
point beyond it (log g = log g_lin + 1.5(log g_x − log g_lin))}, using the E1 MNIST PCA-64 set, batch 128 and 16 weight draws,
measure:
1. the per-layer batch-gradient norm profile, and its spread (max − min log-norm across layers) against a flat profile;
2. the same with per-example gradients, as a median over the batch (the typical profile).

**Go** only if, at L/F ≥ 4, the spread at C_q exceeds the spread at C_lin(F) by more than 3 nats in at least two widths.
**Otherwise S-e stops here**, as S-a and S-g Stage 2 did.

## Stage 1 (confirmatory; registered only after Stage 0, before any training)

This runs E1's tanh arms with three optimizer conditions. Initializations: C_lin(F), C_q and 1.5·C_q.
- **(a) SGD, one learning rate tuned per arm on a separate seed.** This is where a global factor is absorbed. Theory predicts
  a difference only if the spread matters.
- **(b) SGD, one learning rate fixed across all arms.** It sees both the global factor and the spread.
- **(c) Per-layer-normalized SGD** (each layer's step scaled by its gradient norm, LARS-style). This is the **control**: it
  removes the spread, so any C_q-vs-C_lin gap under (a) that also vanishes under (c) is attributable to the spread.

**Prediction** (to be fixed after Stage 0, from the sign of the measured spread): under (a) at L/F ≥ 4, the final log-loss at C_q
differs from C_lin(F) by more than the seed-level 95% CI, and under (c) it does not. **Rule:** SUPPORTED if both parts hold at two
of three widths; FALSIFIED if the (a) difference is indistinguishable from zero at every width; the direction is registered after
Stage 0.

**Decided (2026-09-24)**
1. Two tasks: MNIST PCA-64 (continuity with E1) and a second task with PCA-64 features, chosen before Stage 1. The download needs
   the authors' approval.
2. Adam is a fourth condition, **(d)**. It rescales per parameter, so it is expected to behave like (c), making it a second control.
3. Budget: 2 tasks × 3 widths × 2 depths (L/F ∈ {4, 16}) × 3 inits × 4 optimizers × 8 seeds × 3000 steps, float64, at most about
   2 GPU-days. If the estimate exceeds that, the depths shrink to L/F = 4 only, which is decided before any training.

## What a positive result would and would not show

- **Positive:** "At depth L ≥ 4F, initializing at C_q rather than at the mean-field edge changes how a tanh network trains under
  global-learning-rate SGD, and the change vanishes when each layer is normalized. So the finite-width displacement matters
  through the cross-layer spread of gradients, which one learning rate cannot absorb." That is the paper's first training
  consequence.
- **Not shown either way:** anything about Adam-trained networks at practical depths, or about L < F.

## Amendment 1 (2026-09-24): Stage 0 result, and the Stage 1 direction, rule and executor (before any Stage 1 run)

**Stage 0: GO at all three widths** (`theory_out/se_stage0.json`). At L = 16F the C_q batch-gradient spread across layers is 7.19,
6.09 and 7.47 nats (F = 16, 32, 64), against 1.67, 2.25 and 1.84 at g_lin(F). The spread is one-sided: the input-side layers carry
gradients about e⁷ larger than the output-side ones (first-minus-last +7.2, +6.1, +7.4). The per-example median profile at C_q
is nearly flat (0.8–1.9 nats), as E1's decomposition found.

**Registered direction.** A single global learning rate must be small enough for the input-side layers, which carry the largest
gradients, so at C_q it under-trains the later layers. Prediction: under (a) `sgd_tuned`, at L = 16F, the final test loss at C_q
is **higher** (worse) than at g_lin(F). Under (c) `lars`, which normalizes each layer's step, the difference vanishes.

**Rule** (implemented as `experiments/se_train.py analyze`):
- Score: test cross-entropy on 2,000 fixed test examples, capped at chance (log 10), so a diverged run counts as chance.
- Paired difference, C_q minus g_lin(F), over the 8 shared seeds, with a 95% CI from 10,000 bootstrap resamples of seeds.
- Primary depth: L = 16F. L = 4F, `sgd_fixed` and `adam` are reported but secondary.
- Per task: **SUPPORTED** if at ≥ 2 of 3 widths the `sgd_tuned` CI lies above 0 **and** the `lars` CI contains 0; **FALSIFIED** if
  the `sgd_tuned` CI contains 0 at every width; otherwise **INCONCLUSIVE**.
- Overall: SUPPORTED iff both tasks are SUPPORTED; FALSIFIED iff both are FALSIFIED; otherwise MIXED.
- The 'beyond' initialization is reported as a dose check, not scored.

**Executor detail.** The trainer uses E1's exact weight draws and scaling, but stores each layer's weight as its own tensor.
E1's single (L, F, F) tensor indexed as `Ws[l]` makes the backward pass O(L²F²), about 20 s per step at L = 1024. `se_train.py
selftest` shows the two agree to 0.0 in outputs and every layer gradient. Runs are sharded across CPU processes and all eight
GPUs. The authors cleared use of the shared cards on 2026-09-24. The measured cost is about 120 CPU-hours, within the 2 GPU-day
budget, so the depth-reduction clause does not trigger. CIFAR-10 is the official archive (MD5 c58f30108f718f92721af3b95e74349a).
