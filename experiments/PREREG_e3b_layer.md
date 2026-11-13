# Pre-registration: E3b, boundary-layer universality, replication with the exact reference

**Status: APPROVED by the author on 2026-09-25 and committed with `experiments/e3b_layer.py` before the run.** Before approval only the `graphs` (spectra) and `time` (cost) modes had been run; no outcome had been computed.

## What we already know, and why this is still a test

E3 (`RESULT_e3_layer_universality.md`) was **INCONCLUSIVE as registered**. Its MLP reference was a 16-seed *network* arm, and the
difference CIs (about ±0.08) were too wide for the ±0.1 margin. Post hoc, the graphs matched the **independent exact chain** within
0.01–0.025 (2Fχ) and 0.008–0.019 (ρ²).

**This registration is written after seeing that post hoc result.** To make E3b a genuine replication, nothing that was looked at is
reused:
- **new graph instances** (generator seed 5, not 3);
- **new seeds** (120000+), independent for every graph (E3's graphs shared common random numbers);
- a **new reference:** the exact chain with 64 of its own seeds, which the E3 registration itself called exact in law for the MLP.

The prediction (the cubic reduction with a·π₄, `PREREG_e3_layer_universality.md`) and the rules are **unchanged** from E3.

## Design

- **Graphs, n = 48** (`e3b_layer.py graphs`, stored in `theory_out/e3b_layer_graphs.txt`):

  | graph | gap | π₄ | r₆ | d_max/d_mean | in scope (gap ≤ 0.9, unchanged rule) |
  |---|---|---|---|---|---|
  | er6 | 0.599 | 0.031 | 1.35 | 2.0 | yes |
  | ws4 | 0.887 | 0.028 | 1.20 | 1.5 | yes |
  | sbm2 | 0.633 | 0.030 | 1.21 | 1.5 | yes |
  | geo | **0.952** | 0.107 | 1.14 | 1.9 | **no** (reported, not counted) |
  | ba2 | 0.761 | 0.070 | 1.55 | 3.7 | yes |
  | ba3 | 0.613 | 0.066 | 1.78 | 3.6 | yes |
  | plc | 0.689 | 0.082 | 1.68 | 4.7 | yes |
  | star-tri | 0.994 | 0.253 | 1.92 | 23.5 | no (declared probe) |

  So **m = 6 in-scope graphs**. The gap threshold is E3's, unchanged. The new geometric graph falls outside it by chance of generation.
- **Settings:** F ∈ {64, 256}; x ∈ {0.25, 0.6, 1, 2, 4}; burn-in 50F, window 400F. Graph arms use `e3_layer.run_one` unchanged, with
  **32 independent seeds per (graph, F)**.
- **Reference:** the exact chain (`reduced_chain.step`), 64 seeds, the same window and gains. It uses the same estimator form: the time
  average of log(gB/F) per layer (which is 2χ), and of ρ².

## Rules (unchanged from E3, with the reference replaced)

**At F = 256, per in-scope graph** (differences graph − chain, 4000-resample bootstrap over seeds, each arm independent):

- **Equivalent:** at all five x, the CI of the difference in 2Fχ lies inside [−0.1, +0.1] **and** the CI of the difference in ρ² lies
  inside [−0.05, +0.05].
- **Refuting:** at some x, the CI of the difference in 2Fχ lies entirely outside [−0.1, +0.1].

**Verdict** (m = 6):
- **SUPPORTED:** ≥ 5 graphs are equivalent.
- **REFUTED:** ≥ 3 graphs refute.
- **INCONCLUSIVE:** otherwise.

F = 64 is reported.

## Power (computed before running, from E3's observed seed noise; declared as a design input)

- E3 at F = 256 (16 against 16 seeds) gave CI half-widths of about 0.06–0.09 (2Fχ) and 0.004–0.028 (ρ²).
- With 32 graph seeds against 64 chain seeds the half-widths scale by √(1/32 + 1/64)/√(2/16) ≈ 0.61, to about **0.036–0.056 (2Fχ)**
  and **0.003–0.017 (ρ²)**.
- A true difference of the size seen post hoc (≤ 0.025 in 2Fχ, ≤ 0.019 in ρ²) would then pass. A true difference of about 0.06 or more
  in 2Fχ would not. So the test can fail.

## What it changes in the paper

- **SUPPORTED:** a remark after Theorem 5: "on irregular graphs with a spectral gap, the boundary-layer statistics match the exact
  chain, as the cubic reduction with a·π₄ predicts (E3b), and the state variance scales as 1/π₄ (E3)". Plus one sentence in §5, and a
  Table 2 row that replaces E3's. **It stays a measured regularity, not a theorem.**
- **REFUTED:** the remark says the law is specific to the exact reduction, with the numbers.
- **INCONCLUSIVE:** reported as registered, and E3 and E3b share one Table 2 row.

## Compute

- Graph arms: about 0.15 CPU-hours per (graph, seed) at F = 256 (E3 timing). 8 × 32 = 256 jobs is about 40 core-hours.
- The F = 64 arms and the chain reference (about 6 s per seed at F = 256) are negligible.
- In total about **15–20 minutes on 180 cores**, after S2′ finishes. CPU only.

## Execution

`python experiments/e3b_layer.py run --procs 180`, then `analyze`. The runner prints nothing about outcomes while running.
