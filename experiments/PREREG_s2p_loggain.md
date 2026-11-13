# Pre-registration: S2′, reservoir accuracy is governed by the total log-gain

**Status: APPROVED by the author on 2026-09-25 and committed with `experiments/s2p_reservoir.py` before the run.** Before approval only the `time` mode (cost) had been run; no outcome had been computed. The Stage A pilot (`RESULT_s2_stageA.md`) motivated the design, and its data are not reused: the seeds are new (60000+).

## Why

Stage A found no accuracy optimum at C_q. At depth 4F it found a plateau on s ∈ [0, ~1–1.5], i.e. [C_lin(F), ~C_q], with losses outside
it; at depth F it was much flatter. The theory's reading:

- A deep random reservoir keeps information while the total log-gain Γ = Σ_l log(‖V^{l+1}‖/‖V^l‖) stays O(1).
- Γ ≈ L·χ*(s), where χ* is the exponent this paper computes, including its finite-width cost.
- The band [C_lin(F), C_q] is where Corollary 1 proves |2Fχ*| ≤ 1, so L·|χ*| ≤ L/(2F).

**What would make this a result of the paper and not a truism:** accuracy should be organized by the **measured nonlinear** log-gain
better than by the **linear-theory** log-gain Γ_lin = L·ν/2 (the naive edge-of-chaos proxy, which ignores the finite-width cost and
the saturation).

## Design

- **Reservoir:** as in Stage A (`s2_reservoir.py`), on the paper's graph-active ray. The aggregation is A/μ_max(G), with σ_n = ½ and
  σ_s² = g − ¼. σ_b = 0, input H⁰ = 1, fresh weights per layer shared by all graphs and gains within a seed, and common random numbers.
- **Datasets (6):** MUTAG, PTC_MR, PROTEINS, NCI1, IMDB-BINARY and IMDB-MULTI, copied from the author's machine (no download).
  - DD is excluded for cost; ENZYMES is excluded because 6 classes on 600 graphs make ridge accuracy too noisy.
- **Settings:**
  - F ∈ {16, 32, 64}; L ∈ {F, 2F, 4F, 8F}, recorded in one pass;
  - s ∈ [−1.5, 4], step 0.25 (23 gains);
  - **8 new reservoir seeds** (60000 +, not Stage A's 50000 +).
- **Recorded per (dataset, F, seed, L, s):**
  - accuracy: 10-fold stratified CV of a one-hot ridge readout, with λ by inner 5-fold CV on standardized mean-pooled features;
  - **Γ_L(s):** the dataset mean over graphs of the realized tangent log-gain over the L layers (one random unit tangent per graph);
  - **χ̂(s) = (Γ_8F − Γ_4F)/(4F)**, the reservoir's own exponent. Its first sign change ŝ× defines the **measured band [0, ŝ×]**. No
    graph-theoretic C_q is assumed.
- **Arms:** tanh, plus a linear control (φ = id, renormalized).

## Hypotheses and rules (fixed before running)

**H1 (primary): collapse on the measured log-gain.** For each dataset, pool the seed-mean points over (F, L, s): 3 × 4 × 23 = 276
points, **after centring accuracy within each F** (readout capacity grows with F, a baseline that neither covariate is meant to
explain). R_x is the mean squared residual of centred accuracy after subtracting 12-quantile-bin means of x.

- **Statistic:** ρ = R_Γ / R_{Γ_lin}. The CI comes from 2000 bootstraps over seeds, recomputing the seed means and the bins.
- The dataset **supports H1** if the CI of ρ lies below 1, and **refutes H1** if it lies above 1.
- R_Γ / R_s (the weaker baseline, gain alone) is reported.

**H3 (practical): the measured band is the usable band.** At L = 8F, for each F:

- (a) the accuracy argmax over s lies in [0, ŝ×] in at least 80% of seed bootstraps;
- (b) mean accuracy over the band exceeds mean accuracy over s > ŝ× + 0.5 by at least 0.02 (the CI's lower end ≥ 0.02).

A dataset **satisfies H3** if (a) and (b) hold at ≥ 2 of the 3 widths.

**Verdict:**
- **SUPPORTED:** H1 holds on ≥ 5/6 datasets **and** H3 on ≥ 5/6.
- **REFUTED:** H1 is refuted on ≥ 3 datasets.
- **INCONCLUSIVE:** otherwise.

**Not claimed, whatever the outcome:** that C_q is an accuracy optimum (Stage A found a plateau), or anything about trained networks.

## What it changes in the paper

- **SUPPORTED:** a §8 paragraph and one figure (accuracy against Γ collapsing across L and F; the band [C_lin(F), ŝ×] shaded). The claim:
  "for deep random reservoirs the usable gains are the band that Corollary 1 characterizes, and accuracy is organized by the nonlinear
  log-gain rather than by the linear edge". The abstract gains one clause, after the author signs off the new text. Significance
  8 → about 10–11.
- **REFUTED or INCONCLUSIVE:** reported in Table 2, and §8 keeps "the crossing is a diagnostic".

## Compute

Timing (`s2p_reservoir.py time`, 2026-09-25, measured while E3 was running):

| dataset | F = 32 | F = 64 |
|---|---|---|
| NCI1 (4110 graphs) | 6.2 min | 26 min |
| PROTEINS (1113 graphs) | 3.2 min | 17 min |

The other four datasets are smaller. The readout adds a few minutes per job. In total that is **about 20 core-hours, roughly 40 minutes
wall-clock on 180 cores** (the longest single job is about 30 minutes). CPU only.

## Execution

`python experiments/s2p_reservoir.py run --procs 180`, then `analyze`. The runner prints nothing about outcomes while running.
