# PREREG E2-box — does box-counting measure geometry or noise, depending on where it looks? (2026-09-23)

**Committed with `experiments/e2_boxcount.py` before it is run.** No field has been computed in window W2.

## Question
A finite-width box-counting study must choose a window. If it centres on the infinite-width (linearized) edge, as the
paper's earlier study did, does its box dimension measure the geometry of a boundary, or noise near a tangency where there
is no boundary? And does a window centred on the finite-width crossing give an averaging-stable curve?

## Setting (fixed)
Graph `pair-close` (μ_max = 4.478), F = 6, L = 160, σ_b = 0, tanh; the estimator `log_paper/bias_gated_fractality.
tangent_growth_grid`; the level-set extractor `sign_boundary` and the box counter `box_count_dimension` of
`log_paper/fractal_frontier.py`. Both unchanged, as used in the appendix. Grids are 96 × 96.
- **W1** (the appendix's window, containing the conic): σ_s ∈ [0.02, 1.80], σ_n ∈ [0, 1.6/μ].
- **W2** (same size, centred in σ_s on the converged ray crossing σ_s = 1.844 from `theory_out/e2_step4_converged.json`):
  σ_s ∈ [0.954, 2.734], σ_n ∈ [0, 1.6/μ].
Realizations 20000..20511 (never used), nested: the budget S uses the first S of them. S ∈ {1, 8, 32, 128, 512}.
A boundary pixel is **resolved** if a 4-neighbour has the opposite sign and both cells are more than 2 SE from zero
(SE from the S realizations; for S = 1, nothing is resolved).

## Predictions and rule
- **H1 (W1 is noise):** boundary pixels in W1 fall with S, and at S = 512 fewer than 10% of W1's S = 8 count remain,
  with at most 5% of them resolved.
- **H2 (W2 is a curve):** at S = 128 and at S = 512 at least 80% of W2's boundary pixels are resolved, and D(W2) changes by
  less than 0.05 between S = 128 and S = 512.
- **SUPPORTED** if H1 and H2 both hold. **FALSIFIED** if H1 fails (W1 keeps a resolved boundary as S grows) or if W2's
  boundary is mostly unresolved at S = 512. Otherwise **INCONCLUSIVE**.

## Reported regardless
D(S) in both windows, the pixel counts, the resolved fractions, and the rasterized-curve reference D = 1.073 on this grid.
If W2's D at S = 512 differs from 1.073 by more than its CI, that bears on whether the correctly located frontier is
rough; it is reported but not decided here (a 96-cell grid cannot resolve fine-scale fractality).
