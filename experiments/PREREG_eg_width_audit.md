# Pre-registration: E-g, first-sign-change audit of the zero-bias width study

Committed with `experiments/eg_width_audit.py` before any E-g run. Written 2026-09-23.

## Why

E-f (bdc190d) showed that the paper's crossing estimator is biased low where the chi* field is flat. That estimator is the
mean over seed groups of each group's FIRST sign change. In E-f, 15–28 of 32 groups per graph changed sign more than once.
Pooling the fields instead put two regular controls on the exact C_q, where the paper-style estimate read about 30% low.

The zero-bias width study measures the same kind of flat field, at a double root, with the same estimator. It supplies:
- Table 1;
- the headline exponent −0.54 [−0.62, −0.46];
- the rejection of the competing width laws;
- the claim that "at L = 2560 the estimates lie 0–16% below C_q".

None of it has been audited. The only thing seen before this registration is the stored paper-style numbers, which
are in the paper.

## Scope: three arms, with settings copied from the stored rows, not retyped

| arm | source rows | cells |
|---|---|---|
| MLP | `iclr_out/scaling_mlp.jsonl` | all 28 (tanh at L = 160, 640, 2560, F = 16–2048; linear controls) |
| 8-graph | `iclr_out/scaling_graphs.jsonl` | all 29 (tanh at F = 16, 256, 1024, L = 160; rr4-n32; linear controls) |
| corpus | `e1_out/e1_width.json` | tanh, the 24 graphs, F in {16, 48, 128, 256}, L = 160, S = 8, 8 seed groups, grid of 100 points on sigma_s in [0.3, 3.0] |

Each cell keeps its stored F, L, S, grid and seed groups (the eight seeds 42..89, field seed b·7919 + r). The crossing locator
also stays: interpolation for the MLP and 8-graph arms, as in `scaling_study.py`, and the midpoint of the first sign-change
interval for the corpus arm, as in `e1_width.py`. So the paper-style and pooled statistics differ only in *when* the
averaging happens.

Out of scope: the other four activations of the corpus (tanh carries the headline; the others are quoted as a range), the
F = 6 small-width numbers (already converged "until each field changes sign exactly once"), and the rate tests.

## Executor

float64 CUDA (`experiments/gpu_field.py`), on cards that have no process at launch. All three arms were CPU rows, so the CUDA
re-run is a **fresh replication** with new realizations; paper-style values are recomputed from it and compared with the stored
ones statistically. Code-path check before any run: the runner's field routine, fed E-f's Q4 settings and seed 42, must
reproduce E-f's stored first crossing for that group bit-exactly.

## Statistics, per cell

Paper-style: the mean over groups of each group's first crossing, with a bootstrap CI over groups (10,000 resamples, seed 0).
The sign-change count of each group. Pooled: the crossing of the mean of all fields, with a CI from 4,000 bootstrap resamples
over groups. All are displacements in % over `finite_width.ray_boundary(F)`.

## Claims under test and rules (fixed now)

- **(i) Width exponent (abstract and §5).** Refit exactly as `experiments/width_exponent.py` does (the slope of log mean
  displacement against log F over F in {16, 48, 128, 256}, bootstrap over graphs) on the pooled corpus displacements. The claim
  **stands** if the CI contains −1/2 and excludes −1. The headline number **moves** if the point estimate differs from −0.54 by
  more than 0.05.
- **(ii) Table 1, MLP at L = 2560 against the exact C_q** (50.2, 20.7, 11.4, 7.7, 5.3, 3.7 at F = 16..1024). Report how many of
  the six pooled CIs contain C_q, against how many paper-style CIs do. The statement "0–16% below C_q" **stands** if the pooled
  estimates are also below C_q in at least four of the six cells.
- **(iii) "Not a finite-depth transient."** The claim **stands** unless, at some F, the pooled L = 2560 CI lies entirely below
  the pooled L = 160 CI.
- **(iv) Competing laws.** `experiments/width_models.fit` on the pooled corpus means with bootstrap-over-graphs SEs. The claim
  **stands** if c·F^−1/2 has the smallest weighted SSE among the one-parameter laws (F^−1, F^−1/3, 1/log F) and each rival's
  is at least 3 times its value.
- **Linear controls:** the pooled crossing must lie within 0.5% of C_lin(F) in every control cell. If not, the arm is **VOID**.

## Outcomes

- **CLEAN:** every claim stands, and every pooled estimate lies inside its cell's paper-style CI.
- **ESTIMATES MOVED:** every claim stands, but pooled estimates leave paper-style CIs, or the exponent moves by more than 0.05.
  The paper then reports the pooled values, keeps the old ones in a caption, and says why.
- **CLAIM CHANGED:** any of (i)–(iv) fails. The same applies to the paper, and the affected sentence (abstract, contributions,
  §5) is rewritten to what the pooled data support.

Anything else computed from these runs, such as the bipartite/non-bipartite breakdown of the corpus, is exploratory and
labelled so.
