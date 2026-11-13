# Pre-registration: E3, boundary-layer universality on irregular graphs

**Status: APPROVED by the author on 2026-09-25 and committed with `experiments/e3_layer.py` before the run.** Before approval only the `graphs` (spectra) and `time` (cost) modes had been run; no outcome had been computed.

## Why

Theorem 5 is proved for MLPs and regular graphs with uniform input, where the network reduces exactly to the two-state chain. In the
boundary layer, log g = log g_lin(F) + x/F, it gives 2Fχ* → −min(1, 2x) and, for x > ½, E ρ² → 1/(2x). Testing that on MLP networks
would only check our implementation, because the reduction is exact there in law. **The informative test is on irregular graphs**,
where there is no exact reduction.

## The prediction and where it comes from (derived before running; not proved)

Near g_lin(F) the state is small and the dynamics are nearly linear, so state and tangent align with the top eigenvector v of A
(‖v‖ = 1). Write H ≈ v ⊗ y. The pre-activation is Z_ia = v_i ζ_a, with ζ = σ_s W_sᵀy + σ_n μ W_nᵀy ~ N(0, (g‖y‖²/F) I). Projecting
φ(Z) = Z + aZ³ + … back onto v:

- ⟨v, φ(Z)⟩ = ζ + a·π₄·ζ³ + …, where π₄ = Σᵢ vᵢ⁴;
- the same factor appears in the tangent map.

So, **to cubic order, the graph network in the layer is an MLP with cubic coefficient a·π₄**. That is the MLP itself with its state
variance rescaled by π₄. Every scale-free quantity (2Fχ*, ρ²) is unchanged by the rescaling, including the finite-F corrections that
come from the corner wall, since the wall scales as a²Q² and a·Q is invariant. Components orthogonal to v are injected at relative
order q and change norms and cosines only at O(q²) = O(Q²/F²). They decay at the spectral-gap rate.

**Hypotheses** (tanh, σ_b = 0, graph-active ray σ_n = 1/(2μ_max), σ_s² = g − ¼, node-uniform input):

- **H1 (exponent).** At each (F, x), 2Fχ̂ on the graph equals 2Fχ̂ on the MLP (same code, A = [[2]]).
- **H2 (alignment).** The time average of cos²(H, V) on the graph equals the MLP's at the same (F, x).
- **H3 (mechanism; reported, not in the verdict).** π₄ · 2 · F·E[g‖H‖²/F] / x → 1, the rescaled Gamma mean (6|a| = 2 for tanh).
- **Scope.** Connected, non-bipartite, with a spectral gap. Graphs with |μ₂|/μ₁ > 0.9 are **outside the hypothesis**; they are reported
  and not counted. The star with one triangle is a declared out-of-scope probe (nearly bipartite).

## Design

- **Graphs, n = 48, fixed seeds** (`e3_layer.py graphs`):
  - Erdős–Rényi (mean degree 6), Watts–Strogatz (k = 4, p = 0.2), two-block SBM, random geometric, BA m = 2, BA m = 3, power-law
    cluster, and the star-plus-triangle probe;
  - MLP reference: A = [[2]].
  - Spectra (μ_max, gap, π₄, r₆ = π₆/π₄², d_max/d_mean) are recorded at registration.
- **Settings:**
  - F ∈ {64, 256}; x ∈ {0.25, 0.6, 1, 2, 4}, with common random numbers across x within a seed;
  - **16 seeds** per (graph, F);
  - burn-in 50F layers, then time averages over 400F layers (units of F layers, the chain's time scale).
- **Estimator:** independent Benettin (tangent renormalized every layer), as in `ed_reimpl.py`, with fresh weights per layer.
- **Linear control:** φ = id on the MLP and on Erdős–Rényi, 8 seeds each per F. Theorem 1 gives 2Fχ = x exactly. It must hold within
  3 SE + 0.02 at x = 1, or the run is **VOID** (the x calibration or the estimator is wrong).

## Rules (fixed before running)

**Per graph at F = 256** (the verdict width; F = 64 is reported). Compute the difference graph − MLP of the seed means, with a
4000-resample bootstrap over seeds for each arm.

- **Equivalent** if, at all five x:
  - the CI of the difference in 2Fχ̂ lies inside [−0.1, +0.1] (H1), **and**
  - the CI of the difference in ρ̄² lies inside [−0.05, +0.05] (H2).
- **Refuting** if at some x the CI of the difference in 2Fχ̂ lies entirely outside [−0.1, +0.1].

**Verdict**, with m = the number of in-scope graphs:
- **SUPPORTED**: at least m − 1 in-scope graphs are equivalent.
- **REFUTED**: at least 3 in-scope graphs refute.
- **INCONCLUSIVE**: otherwise.
- **VOID**: the linear control fails.

**Margins, by effect size.** The limit cost is 0.5 at x = 0.25 and 1 for x ≥ ½, so ±0.1 in 2Fχ̂ is ±10–20% of the cost. In ρ², the
MLP values run from ≈ 0.9 (x = 0.25) down to ≈ 0.12 (x = 4), so ±0.05 is small in the middle and generous at x = 4. The seed noise is
not known yet. If the MLP arm alone shows CIs wider than the margins, **the design is underpowered**, and the verdict is INCONCLUSIVE by
construction, not a pass. Both margins are fixed now.

## What it changes in the paper

- **If SUPPORTED:** one sentence in §5 and a remark after Theorem 5: "the boundary-layer law is observed on irregular graphs, as the
  cubic reduction with a·π₄ predicts" (App. C, a small table). The universality **stays a measured regularity, not a theorem**, unless
  it is proved later (a natural R-item).
- **If REFUTED:** the remark says the law is specific to the exact reduction, with the numbers. Table 2 gains a row in either case.
- **If INCONCLUSIVE:** reported as registered.

## Compute

CPU only (`e3_layer.py time`, 2026-09-25): 0.40 ms/layer at F = 64 and 4.57 ms/layer at F = 256, which is **0.15 CPU-hours per
(graph, seed) at F = 256**. In total that is about 25 core-hours, roughly 10 minutes on 180 cores. No GPUs.

**Spectra at registration** (`e3_layer.py graphs`; n = 48):

| graph | μ_max | gap \|μ₂\|/μ₁ | π₄ | r₆ | d_max/d_mean | in scope |
|---|---|---|---|---|---|---|
| er6 | 7.10 | 0.655 | 0.037 | 1.48 | 2.1 | yes |
| ws4 | 4.26 | 0.885 | 0.030 | 1.28 | 1.5 | yes |
| sbm2 | 12.06 | 0.712 | 0.024 | 1.12 | 1.4 | yes |
| geo | 8.10 | 0.869 | 0.097 | 1.10 | 1.7 | yes |
| ba2 | 5.70 | 0.704 | 0.084 | 1.64 | 3.7 | yes |
| ba3 | 8.33 | 0.597 | 0.073 | 1.70 | 3.9 | yes |
| plc | 5.34 | 0.714 | 0.074 | 1.64 | 3.1 | yes |
| star-tri | 6.88 | 0.994 | 0.253 | 1.92 | 23.5 | **no** (probe) |

So there are m = 7 in-scope graphs: SUPPORTED needs ≥ 6 equivalent, and REFUTED needs ≥ 3 refuting.

**Why the gap rule is the right scope.** On the graph-active ray, the k-th eigen-block of the tangent grows by
s_k² = g − ¼(1 − μ_k²/μ₁²) per layer, against g for the top block. Non-top components therefore relax in about 4g/(1 − gap²) layers:
at most about 18 layers for the in-scope graphs (≪ F = 256), and about 300 for the probe (> F).

## Execution

`python experiments/e3_layer.py run --procs 180`, then `analyze`. The runner prints nothing about outcomes while running.
