# Pre-registration: E-f, first-sign-change audit of the bipartite tests

Committed with `experiments/ef_bipartite_audit.py` before any audit run. Written 2026-09-23.

## Why

E-a audited the nonzero-bias and softsign tests (clean). The bipartite tests were left out because the chain emulator
cannot run graphs. They are the tests most exposed to the defect E-a looks for: a bipartite branch has a *small*
displacement, so its field is near zero over a wide stretch of the grid, and a first sign change there can be fired by noise.
The stored crossings already look bimodal: in `iclr_out/bipartite_v3.jsonl`, Q4's 32 group crossings split into a cluster
at +0.1 to +0.3% and a cluster near +4%. This was noticed on 2026-09-23 while planning this audit, from the stored
crossings only; no field has been inspected.

## Scope

The eight graphs behind the two bipartite rows of Table 2 that are reported as **confirmed**, all at F = 512, L = 2560,
S = 4, 32 seed groups (the v2/v3 seed list), tanh, sigma_b = 0, node-uniform input, graph-active ray:

| test | bipartite | partner | grid |
|---|---|---|---|
| v3 (regular) | Q4, C16 | rr4-n16, C15 | [0.98, 1.15] x baseline, 48 pts |
| irregular | NCI1-g2, PTC_MR-g1 | NCI1-g1, MUTAG-g2 | [0.98, 1.22] x baseline, 64 pts |

Out of scope, and said so in the paper: the F <= 256 corpus rows, the falsified F = 1024 test and the refuted rate tests.
Their verdicts are already negative; auditing them costs about 10 GPU-hours more.

## Executor

float64 CUDA (`experiments/gpu_field.py`), GPU 7 only (the one idle card on 2026-09-23). The six CUDA-origin rows use the same
seeds and executor, so the audit also checks that each group's first crossing **reproduces** the stored value (tolerance
1e-9 relative). rr4-n16 and C15 were CPU rows; their CUDA re-run is a fresh replication with new realizations, reported as such.

## Measurements (per graph)

All 128 single-realization fields are stored (`theory_out/ef_audit_<graph>.npz`). From them:

1. **Paper-style:** first sign change of each group's 4-field mean, averaged over groups, 95% bootstrap CI over groups
   (exactly the stored statistic).
2. **Sign-change count** of each group's field.
3. **Pooled (primary for this audit):** first sign change of the mean of all 128 fields; 95% CI by bootstrap over the 32 groups
   (resample groups, average their fields, take the first sign change), 4000 resamples. Also the number of sign changes of the
   pooled field.

## Decision rule (fixed now)

The audit re-applies each registered rule with the pooled values in place of the paper-style values:

- v3 qualitative: both bipartite CI upper bounds < 2.66 and both partner CI lower bounds > 2.66 -> SUPPORTED; a bipartite
  mean inside its partner's CI -> FALSIFIED; otherwise INCONCLUSIVE.
- v3 quantitative: both bipartite CIs contain 0.92 -> SUPPORTED; either excludes it -> REFUTED.
- irregular: in both pairs, bipartite CI upper bound < partner mean and bipartite mean <= half the partner mean -> SUPPORTED;
  a bipartite mean inside its partner's CI -> REFUTED; otherwise INCONCLUSIVE.

Outcomes:
- **CLEAN** if every verdict is unchanged, every pooled field changes sign exactly once, and each pooled mean lies inside
  the paper-style CI.
- **VERDICT CHANGED** if any verdict changes. The paper then reports the pooled values in Table 2, gives the old ones, and says why.
- **ESTIMATES MOVED** if the verdicts stand but a pooled mean leaves its paper-style CI or a pooled field changes sign more
  than once. The affected numbers in the paper are replaced by the pooled ones, with a note.

Any other analysis of these runs is exploratory.
