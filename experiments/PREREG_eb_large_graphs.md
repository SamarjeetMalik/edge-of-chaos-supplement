# Pre-registration: E-b, graphs larger than the corpus

Committed with `experiments/eb_large_graphs.py` before any E-b run. 2026-09-24.

## Why

The paper's graphs have n ≤ 97 nodes (a stated limitation). Its graph claims rest on that range:
- at large width, irregular graphs converge to the MLP value once the depth is sufficient;
- at small width they are displaced less than the MLP;
- a regular graph with uniform input *is* the MLP (Theorem 4).

This tests all three at n = 256 with the pooled estimator (E-f, E-g).

## Design

- **Graphs**, generated with seed 7:
  - rr4-n256, a random 4-regular graph, non-bipartite. This is the **control**: Theorem 4 makes it exactly the MLP;
  - BA-n256-m2 (Barabási–Albert);
  - ER-n256-d8 (Erdős–Rényi, mean degree 8, largest component);
  - WS-n256-k6 (Watts–Strogatz, p = 0.1).
- **Settings:** tanh, σ_b = 0, node-uniform input, graph-active ray, F ∈ {16, 256}, L = 640, 8 seed groups × S = 4, 48-point
  grid, float64 CUDA.
- **Statistic:** the pooled crossing (the first sign change of the mean of all 32 fields), with a CI from 4,000 bootstrap
  resamples over groups.
- **MLP references** (E-g pooled, L = 640): F = 16: 47.0 [45.1, 50.4]; F = 256: 8.3 [7.1, 9.9].

## Rules

- **Control:** rr4-n256's CI overlaps the MLP CI at both widths. If not, the run is **VOID**, because the executor is off.
- **Large-width convergence (primary):** SUPPORTED if all three irregular graphs' CIs overlap the MLP CI at F = 256; REFUTED if
  any lies wholly outside it.
- **Small width (secondary, directional):** report how many irregular graphs lie wholly below the MLP CI at F = 16. The corpus
  says they should.
