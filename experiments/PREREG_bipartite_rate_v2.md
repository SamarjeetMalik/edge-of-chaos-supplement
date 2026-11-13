# Pre-registration: bipartite rate, with the grid resolution matched to the signal

Committed before any v2 run. CUDA float64, on the GPU server.

## Why v1 failed, and what changes

v1 (3f5913f) used one grid, [0.98, 1.22] x baseline with 48 points, for every cell: step 0.51% in
sigma_s. At F = 1024 the bipartite displacement is ~0.4%, i.e. BELOW one grid step, so the first
sign change could not resolve it. The calibration in theory/bipartite_rate_estimator.py shows the
consequence quantitatively: a chain whose true crossing decays at -1.00 is reported by that estimator
as -0.51, which is exactly what the network measured. v1's REFUTED verdict stands as recorded; it
tested the estimator, not the branch.

v2 changes ONE thing: the grid half-width scales with the displacement each class is expected to
show, so every cell resolves its own signal by the same factor. Nothing else moves -- same graphs,
depths, seeds, S, estimator, bootstrap.

## Design

Q4 (bipartite) and rr4-n16 (non-bipartite), F in {256, 512, 1024}, L = 2560, S = 4, 32 seed groups,
tanh, sigma_b = 0, node-uniform input, graph-active ray, 48-point grid
    lo = 0.995,    hi = 1 + 4 * pred/100,
where pred is the exact chain's predicted displacement for that class and width (bipartite 1.67 /
0.92 / 0.42 %; standard 7.65 / 5.32 / 3.71 %), fixed before the run. That gives a step of about
0.34 x pred everywhere: ~9-11x finer than the signal in every cell, against 0.6-1.2x in v1.

## Decision rule (experiments/bipartite_rate_v2.py --analyze)

Least-squares log-log slope per arm, 10,000-resample bootstrap over seed groups resampled jointly
across widths.
  VOID          for any cell where fewer than 24 of 32 groups yield a finite crossing (the grid then
                failed to bracket the crossing, and a narrow grid can fail this way);
  SUPPORTED     if the bipartite slope CI excludes -1/2 AND lies below the non-bipartite slope CI;
  REFUTED       if the CIs overlap, or the bipartite CI contains -1/2;
  INCONCLUSIVE  otherwise.

A second REFUTED verdict, now with the resolution objection removed, would be real evidence that the
bipartite branch is a smaller constant on the same law rather than a faster rate, and the paper will
say so in those words. A VOID says the narrow grid missed and nothing more.
