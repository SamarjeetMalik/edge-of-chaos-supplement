# PRE-REGISTRATION — does initializing at the corrected boundary train deep GNNs?

**Written 2026-08-15, W7, BEFORE any arm comparison is run.** mtime-stamped, append-only.
Results go in `RESULT_init.md`. Owning script: `experiments/e11_init.py` (to be written).

The probes reported in §1–§2 read **no arm comparison** — they characterise the outcome
metric and the baseline only, which is what a power analysis is for.

---

## 0. Two defects in the plan, found before running

`PLAN_iclr2027.md` W4 specifies arms *Kaiming | `C_lin`-init | `C_ind`-init | Epping* on a
grid `L ∈ {8,16,32,64}`, with final train accuracy as the outcome. Both halves are broken.

### Defect 1 — the `C_ind`-init arm is degenerate

`C_ind` was **refuted at `σ_b = 0` on 2026-08-15**: the gain rises monotonically from
exactly 1 and never returns, so `g_crit = nan` and `C_ind ≡ C_lin`. Verified directly:
`gain_is_degenerate(tanh, 0.0) = True`. **The `C_ind`-init arm is literally the
`C_lin`-init arm.** The plan predates the refutation and was never updated.

### Defect 2 — the outcome metric has zero variance across the entire planned depth grid

Power probe, GIN on MUTAG (120-graph slice, `d = 32`), default init:

| L | epochs 40 | epochs 150 | verdict |
|---|---|---|---|
| 2 | 0.7083, 0.7000 | **0.8417, 0.7417** | trains |
| 4 | 0.7083, 0.7083 | **0.8583, 0.7250** | trains |
| 8 | 0.7083, 0.7083 | **0.7083, 0.7083** | **at floor** |

`0.7083` is exactly the majority-class rate on that slice. At `L = 8`, all 8 seeds return
**identical** accuracy, `sd = 0.0000`. Seeding is confirmed working — the first weight
differs per seed (`0.13515 / 0.01235 / −0.14431`).

Two consequences:

- **The planned grid `L ∈ {8,16,32,64}` lies entirely inside the collapsed regime.** A
  continuous accuracy comparison there cannot resolve anything, in either direction: a
  zero-variance floor admits no effect size.
- **40 epochs under-trains every depth.** At 40 epochs even `L = 2` sits at the floor, so
  a run at that budget would have reported "collapse" everywhere and confounded depth with
  optimisation. **Minimum 150 epochs**, and the floor test is applied only after that.

Collapse at `L = 8` is genuine, not under-training: `L = 2` and `L = 4` escape at 150
epochs while `L = 8` does not.

## 1. What this makes the experiment

The degeneracy is an opportunity, not an obstacle. Against a **zero-variance floor**, the
question sharpens from *"which init is marginally better"* to:

> **Does any initialization escape the majority-class floor at depth `L ≥ 8`?**

That is a cleaner question with an unambiguous baseline, and it is exactly the question a
published theorem already answers.

## 2. The pre-registered prediction of the NULL — and it is someone else's theorem

**DeZoort & Hanin (arXiv:2306.11668)** prove that in finite-width vanilla GNNs with a
**fixed aggregation operator, oversmoothing is unavoidable at large depth REGARDLESS OF
INITIALIZATION**, and that *residual* aggregation operators (interpolating the fixed
operator with the identity) provably alleviate it.

So the pre-registered expectation is: **no arm escapes the floor with fixed aggregation.**
If that is what we observe, we have replicated a theorem, not discovered a null — and the
paper must say so in those words. Their scope is ReLU (non-odd, outside Propositions 1–2)
and the observable is oversmoothing rather than tangent growth, so the replication is not
automatic; but the burden is now on us to show why our setting would differ.

**This makes the residual-aggregation arm mandatory** (§3, arm 6): it is the condition
under which their theorem permits escape, and testing it is the only way to distinguish
"our init helps" from "residual aggregation helps".

## 3. Arms — fixed now

| # | arm | `σ_w²` | note |
|---|---|---|---|
| 1 | Kaiming | default | standard baseline |
| 2 | `C_lin`-init | `1/ρ(S)²` on the ray | what current theory prescribes |
| 3 | **measured-boundary init** | at the **measured** crossing (E1/Table 2, 41–93% outside `C_lin`) | **this is "the corrected boundary"** — it replaces the dead `C_ind` arm |
| 4 | Epping et al. prescription | their non-oversmoothing threshold | required baseline (related-work gate) |
| 5 | **DeZoort & Hanin ReLU-GNN He-generalization** | theirs | required baseline, **new** |
| 6 | **residual aggregation** + arm 3's scale | — | the condition under which their theorem permits escape |

Arm 3 is the honest operationalisation of the paper's own claim: if the true boundary sits
41–93% outside `C_lin`, then `C_lin`-init places the network well inside the ordered
region. Arm 3 places it at the boundary we actually measured. No `C_ind` is involved at
`σ_b = 0`, because there is none.

## 4. Primary outcome, primary cell, effect size — fixed now

- **Primary outcome:** escape from the floor — final train accuracy **minus the
  dataset's majority-class rate**, after **≥150 epochs**. Positive means the model learned
  something; exactly zero means collapse.
- **Primary cell:** GIN, MUTAG, `L = 8`, `d = 32`, 150 epochs, 8 seeds
  `[42,7,13,21,37,55,71,89]`. Chosen because §0 establishes the floor there with `sd = 0`.
- **Effect size that counts:** an arm passes if its 95% bootstrap CI on the primary
  outcome **excludes 0**. Against a zero-variance baseline this is the natural threshold
  and requires no arbitrary margin.
- **The null:** every arm's CI contains 0, i.e. nothing escapes. **Publishable, and
  predicted by §2.**

**No threshold is set above the measurement's resolution.** This pre-registration
deliberately fixes the effect size *after* the power probe in §0, because two thresholds
in W4 were set without a feasibility check and both turned out infeasible — one exceeding
the reachable range, one below the measurement resolution. That mistake is not repeated
here.

## 5. Do NOT use Dirichlet energy as the diagnostic

The plan's motivating evidence is Table 3 of an earlier version (*"GCN collapses `E` by >10⁷× over 20
layers"*), which is pure Dirichlet-energy contraction. **Zhang et al., ICLR 2026**
(arXiv:2502.04591) argue that energy metrics *"fail to reliably capture oversmoothing in
realistic scenarios"* and propose numerical/effective **rank** instead, proving the rank
collapses to one for a broad family of GNNs.

Secondary diagnostics, fixed now: **effective rank** of the final-layer features
(primary), Dirichlet energy (reported alongside, for comparability with the prior
literature only). If the two disagree, report the disagreement — do not pick.

## 6. Void conditions — fixed now

- **V1.** If the majority-class floor is not reproduced on a dataset (i.e. the default-init
  baseline trains above it at `L = 8` with 150 epochs), that dataset's primary cell is
  void and must be re-sited at a greater depth, with the re-siting reported.
- **V2.** If any arm's initialization scale produces NaN/Inf activations, that arm is
  reported as numerically infeasible at that depth, not as a null.
- **V3.** Accuracy is measured in float64 where it feeds a comparison. This project has hit
  χ^L-amplified float32 error three separate times today (2.27e-05 in the witness control,
  1.9e-02 then **2.4e+00** in `test18`); it is not a hypothetical.

## 7. What would make this a rescue rather than a test

Adding an arm after seeing results; moving the primary cell after seeing results;
switching the outcome from escape-the-floor to a continuous comparison after seeing
results; or reporting only the depth at which an arm wins. None is permitted. The grid
`L ∈ {8,16,32,64}` × 8 datasets × 3 architectures is reported in full as secondary.

## 8. Scale

Full grid: 6 arms × 8 datasets × 3 architectures × 4 depths × 8 seeds = **4608 training
runs** at ≥150 epochs. This is a cluster job; it is not runnable on the session machine. The
primary cell alone is 6 × 8 = 48 runs and is affordable anywhere.
