# Pre-registration: E-c, ReLU as an exact control (GELU exploratory)

Committed with `experiments/ec_relu.py` and `theory_out/ec_relu_predictions.json` before any E-c measurement. 2026-09-24.

## Why

The theory covers odd, saturating activations, where the mean-field root is double and the crossing moves by F^−1/2.
ReLU shows where that stops. It is not odd, and it is positively homogeneous. Given the past, every channel pair (z_a, u_a) is
i.i.d. bivariate Gaussian with some correlation ρ, and only the channels with z_a > 0 survive, N ~ Bin(F, 1/2) of them. Given
z_a > 0, u_a is skew-normal, and **the square of a skew-normal variable is exactly χ²₁**. So for every tangent direction,
whatever its alignment with the state,

    ||v'||² / ||v||² = (g/F) χ²_N,  N ~ Bin(F, 1/2),   hence   2χ* = log g + E_N[ψ(N/2) + log 2] − log F   exactly.

Its zero, log g_×(F) = log F − E_N[ψ(N/2) + log 2], is a **simple** root at the mean-field edge g = 2 (He initialization),
displaced by O(1/F). No alignment cost enters, because the χ² law does not depend on ρ.

## Predictions (computed by `ec_relu.py predict`, committed now)

The exact crossing at F ∈ {16, 64, 256, 1024} is given as a displacement in σ_s over the mean-field edge; the values are in
`theory_out/ec_relu_predictions.json`. Its log-log slope is about −1 (simple root). Rivals: mean field, displacement 0; the odd-
activation law, a slope of −1/2.

## Design

The paper's MLP (A = [[2]], σ_n = 1/4, g = σ_s² + 1/4), σ_b = 0, H⁰ = 1, float64 CUDA via `gpu_field` with ReLU and GELU added.
F ∈ {16, 64, 256, 1024}, L = 640, 8 seed groups × S = 8 (seeds 42..89), 64-point grid. The crossing is **pooled**: the first sign
change of the mean of all 64 fields, with a 95% CI from 4,000 bootstrap resamples over groups.

## Rule

- **SUPPORTED** if the exact ReLU crossing lies inside the pooled CI at ≥ 3 of 4 widths.
- **FALSIFIED** otherwise. That would mean the estimator or the executor is biased where the answer is known exactly, which
  matters for every other number in the paper.
- GELU (not odd, smooth, φ′(0) = 1/2) has no exact prediction. Its crossings and their width slope are reported as exploratory.
