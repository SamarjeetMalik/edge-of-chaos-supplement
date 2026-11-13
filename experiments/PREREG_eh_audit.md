# Pre-registration: E-h, audit of the remaining per-group results

Committed with `experiments/eh_audit.py` before any E-h run. Written 2026-09-24.

## Why

The per-group statistic, the mean over seed groups of each group's FIRST sign change, changed the paper twice. E-f turned
three bipartite verdicts inconclusive. E-g showed that pooled measurements sit on C_q. E-a had cleared the nonzero-bias and
softsign tests, but only through the exact chain. E-g's cross-check then showed that the chain, run with common random numbers,
gives smoother fields than the network. So E-a's clean verdict does not carry over to the networks. Every remaining result that
used the per-group statistic is audited here. Nothing below has been run with pooling. The only numbers seen are the stored
per-group ones, which are in the paper.

## Arms (settings copied from the stored rows)

| arm | source | cells | claim in the paper | original rule, re-applied to pooled values |
|---|---|---|---|---|
| A | `iclr_out/bias_scaling.json` | 12 (σ_b ∈ {0.3, 0}, F = 16..1024, L = 160, S = 8, 64-point grid over σ_ind) | F^−1 at σ_b > 0: −1.07 [−1.57, −0.85], **confirmed** | exponent over F ≥ 48, groups resampled independently per F. CONFIRMED if the CI excludes −1/2; FALSIFIED if it contains −1/2 and excludes −1 |
| B | `iclr_out/softsign_prefactor.jsonl` | 4 (softsign MLP, F = 128..1024, L = 2560, S = 8) | ratio 1.97, 2.07 against 1.84, **confirmed** | ratio of softsign to tanh displacement, with the E-g pooled tanh MLP at L = 2560 as the tanh arm. SUPPORTED if, at F = 256 and 512, the CI contains 1.84 and excludes 1.3; FALSIFIED if either CI lies outside [1.47, 2.21] |
| C | `iclr_out/scaling_graphs{2,3,4}.jsonl` | 19 | "more depth removes the excess" held on all four graphs at F = 1024, L = 640 | from scaling_study Q6: SUPPORTED if each graph's L = 640 value falls below its L = 160 value by more than the L = 160 CI half-width; REFUTED if any stays within its L = 160 interval. L = 160 values come from E-g where available |
| D | `e1_out/e1_width.json` | 384 (erf, arctan, softsign, sublinear; 24 graphs; F = 16..256; L = 160; S = 8) | "the other four activations give −0.53 to −0.61" | as E-g (i): each exponent's CI contains −1/2 and excludes −1 |
| E | `iclr_out/bipartite_rate_v2.jsonl` | 6 (Q4, rr4-n16; F = 256, 512, 1024; L = 2560; 32 × 4) | rate test **refuted** | the v2 rule. SUPPORTED if the bipartite slope CI lies below −1/2 and below the partner's CI; REFUTED if it contains −1/2 or overlaps the partner's |

Arm D uses the midpoint locator of `e1_width.py`; the other arms interpolate. Out of scope: the falsified bipartite F = 1024
test and the rate test v3 at F = 2048 (about 5 GPU-hours, and its verdict is already negative). Both are said so in the paper.

## Executor and checks before any run

float64 CUDA, on a card with no process at launch. Arms A–D were CPU rows, so this is a fresh replication. Arm E was CUDA
rows, so it must reproduce stored group crossings exactly. `selftest` requires three things:
- the arm-E code path reproduces the stored Q4 F = 256 group-42 crossing bit-exactly;
- the torch erf, arctan and sublinear match the reference numpy definitions to 1e-14;
- the bias field runs.

## Outcomes, per arm

- **CLEAN:** the verdict is unchanged and every pooled value lies inside its per-group CI.
- **ESTIMATES MOVED:** the verdict is unchanged, but values leave their CIs. The paper reports pooled values, keeps the old
  ones in a caption, and says why.
- **CLAIM CHANGED:** a verdict changes. The paper reports pooled values, and the affected sentences (abstract, contributions,
  Table 2, §5) are rewritten to what the pooled data support.

## Amendment 1 (2026-09-24, before any arm-D result was analysed)

Arm D moves from CUDA to the host CPUs, using the **original executor of these rows** (`e1_width.growth_field_act`, numpy
RNG, one BLAS thread per process, a 96-process pool). Why: GPU 7, the only card without another user's process, is float64-bound
(SM 100%), and the 384 arm-D cells would have taken about 9 hours there. On the CPUs they take well under an hour. Seven arm-D
cells had been computed on CUDA; they are discarded unanalysed (`theory_out/eh_audit/D_*`). Graphs, widths, depth, S, seed groups,
grid, locator and rule are unchanged. A side benefit: with the original executor and random-number stream, the per-group
statistic should reproduce the stored corpus crossings up to platform ulp differences, and the analysis reports how many do.

## Amendment 2 (2026-09-24, before any arm-F field exists): add arm F, the rate test v3 at F = 2048

The scope above left out rate v3 at F = 2048. The paper still prints its per-group values (bipartite 0.13%, four-width
slopes −1.11 vs −0.59, "supported" by v3's own rule), so they are the last per-group numbers in the paper that no audit has
touched. Arm F adds them.

- **Cells:** the two rows of `iclr_out/bipartite_rate_v3.jsonl` (Q4 and rr4-n16; F = 2048; L = 2560; S = 4; the same 32 seed
  groups; the stored 48-point grids). Settings are read from the rows, never retyped.
- **Executor:** the host CPUs, one thread per process, `gpu_field` with `device="cpu"`. The GPUs are shared at 100% utilization
  and the two cells took 2.6 GPU-hours each. The torch CPU generator differs from the CUDA one, so this is a fresh replication
  with the same law, not a bit-exact reproduction. The per-group statistic is reported, but it is not expected to match the
  stored group crossings.
- **Statistic:** pooled crossing (mean of the 32 group fields, then interpolation), 2000-resample bootstrap over groups, the same
  code as arm E.
- **Rule:** v3's decision rule applied to pooled values. Four-width log-log slope per graph, using arm E's pooled F = 256, 512
  and 1024 plus arm F's F = 2048, with each width resampled independently, plus the difference of slopes (bipartite minus
  non-bipartite):
  - **VOID** if more than 25% of either F = 2048 cell's resamples have no crossing. This is the pooled analogue of v3's
    "fewer than 24 of 32 groups".
  - **SUPPORTED** if the difference CI lies strictly below 0 and the bipartite CI excludes −1/2.
  - **REFUTED** if the difference CI contains 0 and the bipartite point estimate is above −0.75.
  - **INCONCLUSIVE** otherwise.
- **Outcomes:** CLEAN / ESTIMATES MOVED / CLAIM CHANGED, as above. Whatever the result, the paper's v3 sentence is replaced by the
  pooled values, and the per-group ones are kept and explained. v3 was already reported as an exploratory, post-hoc power
  extension, and that framing stays.
- Arms A–E are unaffected. Arm F is analysed after them, so their bootstrap draws, and every number already in the paper, do
  not change.
