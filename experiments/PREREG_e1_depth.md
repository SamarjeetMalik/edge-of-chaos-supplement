# PREREG E1 — where the displacement matters: trainability against depth/width

**Written and committed 2026-09-18, before any training run of this design and before the runner
exists.** Runs are scheduled for December 2026 (PLAN_2027, P2). The runner
(`experiments/e1_depth.py`) must implement this document exactly and be committed before its first
outcome-bearing run. A runtime-only pilot (wall-clock per step, no loss or accuracy read) is permitted.
Any change after that is an amendment in a separate committed file, stating why and whether any outcome
had been seen.

## Theory being tested

Between the standard mean-field edge `g = 1` (C_lin) and the finite-width quenched crossing C_q the
top exponent of a width-F network differs by exactly one quantity. At `g = 1` the state decays and the
exponent is the linear one, `χ = γ_F = −1/(2F)(1 + O(1/F))` (Theorem 1); at C_q, `χ = 0`. So after L
layers the backward signal of an MLP initialized at `g = 1` is smaller by `e^{−L/(2F)}`, and — since the
gap depends on depth through each layer's distance to the output — the layers see effective learning
rates spread by up to that factor, which one global learning rate cannot absorb.

**Predictions.** (1) No material difference while `r := L/(2F) ≲ 1` — this is what the 4,512-run
initialization grid measured (width 32, L ≤ 64, so r ≤ 1). (2) A growing advantage for C_q once
r ≳ 2–4. (3) The effect depends on depth **through L/F, not L**: at fixed L it is larger at smaller F.
Prediction (3) is what separates this theory from "deeper is harder".

Exploratory basis (not pre-registered): `theory/window_sweep.py` (2Fχ ≥ −0.96 across the window).

## Frozen operating points (computed 2026-09-18 at commit 1aef5ca; not to be recomputed)

Crossings from the exact chain, `python theory/reduced_chain.py true --Fs 16,32,64 --acts tanh --tag _e1pre`
→ `theory_out/reduced_chain_true_e1pre.json`, 8 seeds:

| F | A0: g = 1 (C_lin) | A1: g = g_×(F) (C_q) | A2: g = g_lin(F) = e^{−2γ_F} | L1: linear, g = g_lin(F) |
|---|---|---|---|---|
| 16 | 1 | **2.09054** (log 0.73742 ± 0.00389) | 1.06588 | 1.06588 |
| 32 | 1 | **1.52005** (log 0.41874 ± 0.00200) | 1.03208 | 1.03208 |
| 64 | 1 | **1.30283** (log 0.26454 ± 0.00260) | 1.01584 | 1.01584 |

## Design

- **Network.** MLP: input layer `N(0, 1/d_in)` from 64 PCA features, then L hidden layers of width F with
  weights `N(0, g/F)`, **no biases** (σ_b = 0, the theorem's setting), tanh; linear readout to 10 classes.
  All arms at a given (F, L, seed) use the **same standard-normal draws**, scaled by √(g/F) (common random
  numbers), and the same batch order.
- **Arms.** Tanh: A0 (g = 1), A1 (g = g_×), A2 (g = g_lin(F), secondary). **Linear calibration** (φ = id):
  L0 (g = 1) vs L1 (g = g_lin(F)). The linear pair has the same exponent gap as A0 vs A1, 1/(2F) per
  layer, known exactly — it is the positive control.
- **Grid.** F ∈ {16, 32, 64}; r = L/(2F) ∈ {0.5, 1, 2, 4, 8}, i.e. L ∈ {16…256}, {32…512}, {64…1024}.
- **Data and training.** MNIST, 64 PCA components fitted on the training set, standardized. Plain SGD,
  batch 128, 3000 steps, cross-entropy. float64 throughout (project rule; the runs are launch-bound, so
  the cost is small).
- **Learning rate.** Per (arm, F, L), chosen from {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1} on a
  separate **tuning seed (1000)** by final training loss; the chosen LR is then used for the 8
  evaluation seeds **[42, 7, 13, 21, 37, 55, 71, 89]**. The tuning seed is never used in a CI.
- **Outcome.** Final training loss ℓ = mean cross-entropy over the last 100 steps.
  **Δ(F, L) = mean over seeds of [log ℓ_A0 − log ℓ_A1]**, paired by seed; Δ > 0 means C_q trains better.
  Linear: Δ_lin = log ℓ_L0 − log ℓ_L1. 95% CIs: bootstrap over the 8 seeds, 10,000 resamples.

## Gate (the control runs first)

The linear calibration (L0, L1, all 15 cells) runs **before** any tanh arm.
**VOID** — the tanh test is not run as a verdict test — if at r = 8 the CI of Δ_lin includes 0 for 2 or
more of the 3 widths: the protocol would then be unable to detect an exponent gap of 1/(2F) per layer
that is known exactly, and a tanh null would mean nothing (the lesson of the bipartite rate test, v1).

## Decision rule (primary)

- **H1 (separation).** At r = 8, Δ's CI lies above 0 for every F ∈ {16, 32, 64}.
- **H2 (L/F, not L).** At matched depth L = 256 — which is r = 8 at F = 16 and r = 2 at F = 64 — the CI of
  Δ(16, 256) − Δ(64, 256) lies above 0.
- **Floor rule.** A cell is VOID (not evidence either way) if arm A1 itself fails to train there:
  ℓ_A1 ≥ 0.95 · log 10 on the seed mean. The deep-GNN grid was sunk by a floor; this one names it first.

**SUPPORTED** if H1 and H2 hold. **FALSIFIED** if at r = 8 Δ's CI lies entirely at or below 0 for 2 or
more non-void widths, **or** if the CI of Δ(16, 256) − Δ(64, 256) lies entirely below 0 (the effect tracks
L, not L/F, in the wrong direction). Otherwise **INCONCLUSIVE**.

## Secondary (reported, no verdict)

1. r ≤ 1 equivalence: whether |Δ| < 0.1 with CI inside [−0.1, 0.1] — the regime of the earlier null.
2. **A2 vs A1** — does the closed-form g_lin(F) train as well as the measured C_q? Theory: both have
   χ ≈ 0, but at g_lin(F) the forward state decays algebraically (q ~ 1/(6|a|ℓ)). A practically useful
   answer either way, since g_lin(F) needs no measurement.
3. Calibration ratio Δ / Δ_lin at matched (F, L): if only the exponent matters it is ≈ 1.
4. Adam (same protocol, A0 and A1 only): prediction Δ_Adam < Δ_SGD at r = 8, since per-parameter
   normalization absorbs part of a depth-dependent gradient scale.
5. Test accuracy for every cell.

## Deliberately excluded

- **Regular graphs.** By Theorem `thm:regular` a non-bipartite regular graph with node-uniform input *is*
  the MLP in law; an arm would only re-measure it. (PLAN_2027 listed one; dropped for that reason.)
- **Deep GNNs on real graphs.** Oversmoothing floors them from L = 8 (the initialization grid), which
  would void every large-r cell.

## Compute (estimate, to be checked by the runtime pilot)

5 arms × 15 cells × (7 tuning + 8 evaluation runs) + Adam (2 arms × 15 × 15) ≈ 1,575 runs × 3000 steps.
Launch-bound; ~9 GPU-hours, ~1–2 h wall-clock on the 8-GPU server.
