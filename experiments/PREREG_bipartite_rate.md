# Pre-registration: is the bipartite branch a different RATE, or just a smaller constant?

Committed before any run. CUDA float64 (`experiments/gpu_field.py`, validated to |dchi| = 3.7e-15
against the CPU reference on identical weights).

## Why

Every bipartite measurement so far is at one width. Theorem~\ref{thm:window}(1) claims only
o(F^-1/2) for the bipartite case, and the exact chain puts its crossing at F*nu ~ 6 (i.e. nu ~ 1/F),
but nothing measured so far distinguishes "different scaling law" from "same law, smaller constant".
That is the obvious referee question and the paper cannot currently answer it.

## Hypothesis

Across F = 256, 512, 1024 at fixed adequate depth, the non-bipartite displacement decays with the
standard branch's exponent near -1/2, while the bipartite displacement decays faster, with an
exponent near -1. Chain reference values (computed before this run): bipartite 1.67 / 0.92 / 0.42 %
and standard 7.65 / 5.32 / 3.71 % at F = 256 / 512 / 1024.

## Design

Q4 (bipartite regular) and rr4-n16 (non-bipartite regular), F in {256, 512, 1024}, L = 2560, S = 4,
32 seed groups (the v2 seed set), tanh, sigma_b = 0, graph-active ray, node-uniform input, 48-point
grid [0.98, 1.22] x exact baseline, interpolated first sign change, 95% bootstrap CI over groups.
All six cells use the same estimator and the same protocol, so this is a WITHIN-protocol comparison:
the grid-coupling bias documented in `theory/bipartite_estimator.py` affects both arms alike and
cancels in the slope.

## Decision rule (experiments/bipartite_rate.py --analyze)

Fit log(displacement) against log F by least squares for each arm, with a 10,000-resample bootstrap
over seed groups (resampled jointly across widths).
  VOID          if either arm has a width whose CI includes 0;
  SUPPORTED     if the bipartite slope CI excludes -1/2 AND lies below the non-bipartite slope CI;
  REFUTED       if the two slope CIs overlap, or the bipartite CI contains -1/2;
  INCONCLUSIVE  otherwise.
A refutation means the bipartite branch is a smaller constant on the same law, not a distinct rate,
and the paper's claim weakens to "suppressed magnitude" with the wording changed accordingly.
