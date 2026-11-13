# Pre-registration: does the bipartite suppression survive irregularity?

Committed before any run. Runs on the GPU server (RTX 6000 Ada), float64 CUDA
(`experiments/gpu_field.py`, validated against the CPU reference on identical weights: worst
|dchi| = 3.7e-15, rel 1.2e-13; theory_out/gpu_field_validate.json). Rows carry platform="cuda"
and are never pooled with CPU rows inside one measurement.

## Background

Theorem (critical-window law) case (1) says a *regular* bipartite graph keeps a -d tangent block
whose alignment is contracted by beta = (sigma_s^2 - sigma_n^2 d^2)/g, killing the 1/F alignment cost
and leaving an o(F^-1/2) displacement. Measurements on regular graphs agree (v1 at F <= 256; v2/v3 at
F = 512, L = 2560). The theorem does NOT cover irregular graphs: the state is not node-uniform, so the
two-state reduction does not apply. Whether bipartiteness still suppresses the displacement there is
open, and it is the first question a referee will ask of the bipartite result.

## Hypothesis

At matched spectral radius and adequate depth, an irregular BIPARTITE graph is displaced markedly less
than an irregular NON-bipartite graph. Reference points from the regular-graph chain at F = 512 --
0.92% (bipartite branch) and 5.32% (standard branch) -- are quoted for orientation only; they are NOT
predictions for irregular graphs, and no verdict below depends on them.

## Design

Two matched pairs from the corpus, chosen on mu_max (and, in the first pair, the same source dataset):

| bipartite | n | mu_max | non-bipartite partner | n | mu_max |
|---|---|---|---|---|---|
| NCI1-g2    | 29 | 2.53 | NCI1-g1  | 24 | 2.53 |
| PTC_MR-g1  | 20 | 2.55 | MUTAG-g2 | 19 | 2.60 |

F = 512, L = 2560, S = 4, 32 seed groups (v2's seed set: the original eight plus 24 primes), tanh,
sigma_b = 0, graph-active ray, H0 = ones, 64-point grid [0.98, 1.22] x exact baseline, interpolated
first sign change, 95% bootstrap CI over groups (10,000 resamples).

## Decision rule (evaluated by experiments/bipartite_irregular.py --analyze)

  VOID for a pair whose non-bipartite partner's CI includes 0 (its displacement is unresolved);
  SUPPORTED    if in BOTH pairs the bipartite CI upper bound lies below the partner's mean AND the
               bipartite mean is at most half the partner's mean;
  REFUTED      if in EITHER pair the bipartite mean lies inside the partner's 95% CI;
  INCONCLUSIVE otherwise.

A refutation would mean bipartiteness alone does not suppress the displacement once node
heterogeneity is present, i.e. the mechanism needs regularity; that is to be reported in those words,
and the paper's bipartite claim stays scoped to regular graphs either way.
