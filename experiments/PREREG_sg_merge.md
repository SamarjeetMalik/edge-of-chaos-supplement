# Pre-registration: S-g, do nearby inputs merge inside the finite-width band?

**Status: REGISTERED 2026-09-24, committed before any network run of Stage 1.** Drafted 2026-09-23. The authors decided the
three open items (1 - c_0 = 1e-4 only; F in {32, 128}; natural MNIST cross-class neighbours for Stage 2). The E-g audit
finished before registration and changed one justification (the floor of the decision rule, below). What was run before this
commit: the exact-chain self-test of `experiments/sg_merge.py` (PASS: the median merge statistic switches at 1.23 against the
exponent's crossing at 1.32, F = 32, L = 512) and the exact-chain C_q at F = 32. No network field has been computed.

## Why this test, and what it is not

Every consequence tested so far was built from gradient **magnitudes** (E1, E2-box, S-a) and came back void, falsified or
smooth. The reason is now understood. The double root makes the exponent flat near C_q, so between C_lin(F) and C_q the
exponent is O(1/F) per layer (Proposition 6), and a uniform per-layer factor is absorbed by a tuned learning rate. A
consequence therefore needs two things:

1. it depends on the **sign** of the exponent, not its size, and
2. the network is **deep relative to width**, L >= F. The drift L·chi, of order L/F, must outgrow the log-normal
   fluctuations, of order sqrt(L/F).

The candidate here is whether two nearby inputs **merge** (their representations become indistinguishable relative to their
norm) or **separate** as depth grows. What follows from that is about **conditioning**, not scale, and a learning rate cannot
absorb conditioning.

## Theory: what the sign of chi predicts

Take an MLP at sigma_b = 0 (tanh) and two inputs x, x' with cosine c_0 close to 1. Write h, h' for their representations at
layer l, c_l for their cosine, and v = h' - h. In the tangent limit (1 - c_0 -> 0),

    1 - c_l = (1 - rho_l^2) ||v_l||^2 / (2 ||h_l||^2) · (1 + o(1)),

where rho_l is the state–tangent cosine of the two-state chain. On the chain, log q is stationary and integrable (Lemma L1),
and 1 - rho^2 is stationary and tight away from 0 (pi puts no mass at rho^2 = 1; Proposition 5). Its log-moment is NOT proved
finite, which is why Proposition 5 uses truncation, and this argument does not need it. So

    log(1 - c_L) - log(1 - c_0) = 2 L chi + O_P(1)   per realization.

Consequences:
- **Inside the band** C_lin(F) < g < C_q (chi < 0), nearby inputs merge at rate 2|chi| per layer. At L = 16F and
  nu sqrt(F/3) = 0.5, the drift is 16·(0.25 - 1) = -12 nats, so 1 - c shrinks by about e^-12.
- **Beyond C_q** they separate until the nonlinearity saturates the separation.
- **Mean field** (and the infinite-width edge) places the switch at C_lin, which at sigma_b = 0 equals C_ind (Proposition 3).
- **Linear control** (phi = id): h is itself a tangent, rho -> 1 at rate about 1/F per layer, and inputs merge at every g.
  There is no switch. The switch is a property of the nonlinear chain.

**Honest caveat.** Because of the identity above, Stage 1 is a *translation* of the known crossing into an input-space
statement, not new evidence for it. Its value is interpretive and it is cheap. The consequence that could move significance
is Stage 2.

---

## Stage 1 (confirmatory): the merge/separate switch sits at C_q

**Networks.** tanh MLP, sigma_b = 0, the paper's parametrization (g = sigma_s^2 + 1/4), float64.
Widths F in {32, 128}; depth L = 16F (512, 2048).

**Inputs.** 256 base inputs from the E1 input set (MNIST, PCA to `NPCA` dims, as in `experiments/e1_depth.py`). Each is paired
with x' = x + eps·d, where d is a random unit vector orthogonal to x and eps is chosen so that 1 - c_0 = 1e-4 (the tangent
regime, where the identity above is exact).

**Draws and grid.** 16 weight draws per g (seeds 300..315, new). 32-point grid in nu sqrt(F/3) on [-0.5, 2.5], with nu measured
from the exact C_lin(F). The exact-chain C_q, in these units: s_q = 1.264 ± 0.007 at F = 32 (`theory_out/reduced_chain_true_sg32.json`, computed for this
test) and 1.087 ± 0.006 at F = 128 (`theory_out/reduced_chain_true_table.json`).

**Statistic.** M(g) = the median over pairs and draws of [log(1 - c_L) - log(1 - c_0)]. Using the median, not the mean,
keeps the extreme-input dominance that sank E1b-oos out of the statistic: the median pair merges iff chi < 0. The switch
location s_M (in nu sqrt(F/3)) is the interpolated first sign change of M on the grid. Its 95% CI comes from 4,000 bootstrap
resamples of the 16 draws. It is also reported as a displacement (%) over C_lin(F), in the paper's convention. The statistic is
pooled over all draws before the sign change is located, which is the estimator E-f and E-g showed to be unbiased where the
per-group first sign change was not.

**Predictions, fixed now.**
- Theory: s_M is close to s_q. The floor used below, 0.7·s_q, was 0.5·s_q in the draft, where it allowed for a
  "finite-depth estimator bias". E-g (d5518ab) found that bias was mostly the per-group estimator, which S-g does not use, so
  the floor is tightened. It still allows for the finite L = 16F: the chain self-test at L = 16F read 1.23 against 1.26.
- Rival A (mean field / infinite width): s_M <= 0.
- Rival B (no switch; merging everywhere, as in the linear control): M < 0 over the whole grid.

**Decision rule** (implemented in `experiments/sg_merge.py analyze`).
- SUPPORTED if, at both widths, the CI of s_M excludes 0 and its point estimate is >= 0.7·s_q, and the linear control has
  M < 0 at every grid point.
- FALSIFIED if at either width the CI of s_M contains 0, or M has no sign change (Rival B).
- INCONCLUSIVE otherwise (a switch resolved above C_lin(F) but below 0.7·s_q at some width).
- VOID if the linear control changes sign (the statistic is broken), or if fewer than 12 of 16 draws produce finite values.
- A point estimate above s_q is reported, not penalized.

**Cost.** One forward pass per (g, draw) on 512 inputs, 32 g values, 16 draws. At F = 128, L = 2048 this is well under 1
GPU-hour, on a card with no other process at launch.

---

## Stage 2 (exploratory first): does merging hurt training that a learning rate cannot rescue?

**Mechanism.** In the lazy (NTK) regime, gradient descent on squared loss decays each eigen-direction of the NTK Gram
matrix at a rate proportional to its eigenvalue. The step size is capped by lambda_max. If two differently labelled inputs
merge, the direction that separates them has eigenvalue about e^{2L chi}·lambda_max, and no global step size fixes that.
So the prediction is a **conditioning** failure, which is the kind of effect a tuned learning rate cannot absorb, unlike
everything tested before.

**Exploration (not confirmatory, reported as exploratory):** F = 32, L = 512, g on the Stage 1 grid.
1. The condition number of the empirical NTK on a batch containing near pairs with opposite labels, against g.
2. Linearized (NTK) training with the step size tuned per g to lambda_max: the loss on the near pairs after a fixed number of
   steps.

**Go / no-go for a second registration.** Go only if both show a feature within 0.5·d_q of C_q at F = 32 that is absent in
the linear control. Otherwise Stage 2 stops and is reported as a null, like S-a.

**Pairs (decided):** natural near neighbours across classes in the PCA-64 MNIST test set. For each test point, find its
nearest neighbour (by cosine) with a different label, and keep the 64 closest such pairs. Their 1 - c_0 is whatever the data
give. It is not the tangent regime, and the exploration reports it.

---

## What a positive result would and would not show

- **Stage 1 positive:** "In the band between the linearized and finite-width edges, a finite network at depth L >= F maps
  nearby inputs together although mean field says it separates them." That is a correct restatement of the theorem,
  worth one sentence and a panel. On its own it does not lift significance.
- **Stage 2 positive:** "Initializing at the linearized edge, rather than at C_q, makes lazy-regime training ill-conditioned at
  depth L >= F, and no learning rate removes it." That would be the paper's first consequence a tuned learning rate cannot
  absorb.
- **Neither** would say anything about feature-learning training at practical depths L < F, where the drift is smaller than
  the fluctuations.

## Checklist before registering
- [x] Authors decided the three open items (2026-09-24).
- [x] Linear-control branch, median statistic and analysis rule in `experiments/sg_merge.py`; exact-chain self-test PASS.
- [x] Renamed to `PREREG_sg_merge.md` and committed before any network run.

## Amendment 1 (2026-09-24, written before any Stage 1 outcome was inspected)

The first Stage 1 runs (all four cells) finished with a **code bug**, found while writing the Stage 2 script and before any
analysis. The runner divided the representations by a global norm at every layer. That is exact for the linear control
(homogeneous) but changes the tanh network: the next layer's input shrinks by a factor of about 28, so the simulated tanh network
was nearly linear and was not the network this test is about. Only the storage lines of the log were printed; the analysis was
never run on those files. They are kept as `theory_out/sg_merge_*_invalid.npz` and will not be analysed. The fix: rescale only in
the linear branch; the tanh branch is never rescaled (its states are bounded). Design, grid, draws, seeds, statistic and decision
rule are unchanged. The same defect was removed from the Stage 2 script before its first run.
