# The Epping arm — implemented 2026-08-17

Closes the long-standing "Epping arm still unimplemented" item. It was held out
because the only options were a constant to copy (there is none — their threshold
is graph-dependent) or a hand-rolled approximation, which would have been a
fabricated baseline. Their GP recursion is now implemented directly.

Source: Epping, René, Helias, Schaub, *Graph Neural Networks Do Not Always
Oversmooth*, NeurIPS 2024, arXiv:2406.02269.

## What was implemented

`theory/epping_gp.py`, traced to their numbered equations:

```
(6)  A = I - (g/d_max)(D - Adj)                     row-stochastic
(9)  K^{l+1} = sigma_b^2 11^T + sigma_w^2 A C^l A^T
(22) C = (2/pi) arcsin( (pi/2)K_gd / sqrt((1+(pi/2)K_gg)(1+(pi/2)K_dd)) )
(17) H_{ab,gd} = sigma_w^2 sum_tf (1/2)(1+delta_gd) A_at A_bf dC_tf/dK_gd
(20) max_i |lambda_i^p| > 1   <=>  non-oversmoothing
```

Linearization is at the constant-covariance state, which row-stochasticity makes
an exact fixed point (19) — that is what makes (20) well posed.

**Their eq. (22) assumes `phi(x) = erf(sqrt(pi) x / 2)`**, which is exactly our
`erf` activation, so no approximation enters there.

Two things the paper does not give were derived and verified:
`dC/dK` for a general graph (checked against central finite differences, max
deviation `1.0e-10`), and the fact that eq. (17) assembled from it acts on a
symmetric perturbation exactly as `d/dh T(K + hD)` (max deviation `2.1e-10`).

## The paper's printed complete-graph coefficients (35)–(38) are wrong

This is the substantive finding, and it is provable from the paper's own
equations rather than from any external derivation.

Eq. (19) states that in the zero-distance state row-stochasticity gives
`K^{l+1}_ab = sigma_b^2 + sigma_w^2 c` for every pair. Under the two-variable
parameterization that forces, identically,

```
g_a + g_c = sigma_w^2      and      h_a + h_c = sigma_w^2
```

The printed (35)–(38) violate both: at `N=5, g=0.3` they give `1.7575 sigma_w^2`
and `2.1569 sigma_w^2`. Using them yields critical values wrong by up to **46x**,
and qualitatively wrong — a gently rising O(1) curve instead of one diverging at
`g = (N-1)/N`.

**The authors' released code is correct.** In
`github.com/bepping/non-oversmoothing-gcns`, `src/GCN_methods/models.py`, class
`complete_graph_GCNGP`, with `b = 1-g` and `eps = g/(N-1)`:

```
g_a + g_c = h_a + h_c = sigma_w^2 [b + (N-1)eps]^2 = sigma_w^2 * 1^2   ✓
```

So (35)–(38) are **typos in the manuscript, not errors in their results**; their
published Figure 1 was generated from the correct code. We follow their code.
`theory/epping_gp.py --selftest` asserts both identities hold (`2.2e-16`).

## Validation

Two independent routes agree to `3.1e-13`: their complete-graph two-variable
reduction (`chaos_condition`, which reduces to `sigma_w^2 u^2 C'_c(K)/K = 1` with
`u = 1 - gN/(N-1)`), and the general eq. (20) eigenvalue test built from the
derived `dC/dK`.

`sigma_w,crit^2`, complete graph, `sigma_b^2 = 0`:

|  g  |  N=5 | N=10 | N=20 | N=100 |
|---|---|---|---|---|
| 0.05 | 2.145215 | 2.033700 | 1.987407 | 1.953951 |
| 0.10 | 3.310301 | 3.019850 | 2.903752 | 2.821456 |
| 0.20 | 7.363261 | 6.164211 | 5.722215 | 5.421284 |
| 0.30 | 17.070448 | 12.768771 | 11.338580 | 10.411626 |
| 0.50 | 149.593804 | 73.845648 | 56.498469 | 46.919632 |
| 0.70 | 12786.276613 | 1262.262548 | 636.473014 | 411.629780 |

Structural checks that also pass: the criterion depends on `(g,N)` only through
`u`, hence is symmetric under `u -> -u` (N=5 gives the same value at g=0.7 and
g=0.9); it diverges at `g=(N-1)/N`; and every value exceeds 1, independently
reproducing their Appendix D, because for `sigma_w^2 <= 1` at `sigma_b^2 = 0` the
only fixed point is `k = 0`.

## Two choices that are ours, not theirs — must be reported as such

1. **`g = 0.3`.** Their operator (6) carries a free smoothing parameter. They
   sweep it and prescribe none for an arbitrary graph (Cora uses 0.9, the CSBM
   figure 0.3). The criterion is strongly `g`-dependent — at N=20 it runs from
   1.99 at g=0.05 to 636 at g=0.7 — so this choice matters and is stated.
2. **Operator scope mismatch.** Their derivation assumes a row-stochastic shift
   operator; the network trained here applies `(A + I)`, which is not, and has
   spectral radius `rb`, not 1. We carry their `sigma_w^2` across by the same
   `rho_bar` bridge every other arm uses. They explicitly note that for
   non-row-stochastic operators the equilibrium "may look different in detail".
   **This is their prescription applied outside its derivation, exactly as the
   DeZoort–Hanin arm is**, and gets the same treatment in reporting.

Also carried forward: eq. (20) diagonalises an `N^2 x N^2` operator, so it is
`O(N^6)`. We average over 8 graphs with `N <= 20` per dataset. The paper hits the
same wall and falls back to thresholding `mu` for Cora.

## Measured

MUTAG: `rho_bar(A+I) = 3.4675`, `sigma_w^2 = 1.4077` at g=0.3, giving a weight
std of `0.06049` — between C_lin (`0.05098`) and the measured arm (`0.08922`),
ratio 1.186 over C_lin. End-to-end training runs.

## Grid results (run 2026-08-17, 672 cells, 7614 s, 32 procs)

Only the Epping arm was re-run; the existing 3840 results merge with it on
`(dataset, arch, L, arm, seed)`. Merged total **4512** = 4608 − DD's 96 Epping
cells.

> ⚠️ **Corrected 2026-08-17.** This paragraph originally justified the merge by
> calling the existing results "deterministic" because `run_cell` seeds per cell.
> **That is false** — `e11_out/e11_primary.json` is an earlier run of the primary
> cell and differs from the grid on 14 of their 40 shared `(arm, seed)` pairs.
> Per-cell seeding fixes the initial weights, not the arithmetic after them. The
> merge is still sound, on a checkable basis rather than an assumed one: both
> shards ran the same `_job` worker path with threads pinned, and the union
> carries **4512 rows with 4512 distinct keys — zero collisions**, so no cell is
> overwritten and no reported mean mixes two runs of one cell. Re-asserted by
> `experiments/check_prereg_init.py`; see `RESULT_init.md`. Coverage **7 of 8 datasets**; DD is
excluded because eq. (20) needs `N <= 20` and DD's smallest graph has 30 nodes.

**Method validation.** The merged analysis reproduces the published numbers:
`measured − c_lin = −0.0027 [−0.0072, +0.0020]` and `residual +0.0246
[+0.0115, +0.0390]` against the paper's `[+0.0114, +0.0389]` (last-digit CI drift
is bootstrap RNG; point estimates identical).

**Paired vs Kaiming, each arm on its own denominator:**

| arm | cells | mean diff | 95% CI | |
|---|---|---|---|---|
| c_lin | 96 | +0.0141 | [+0.0052, +0.0238] | resolved |
| measured | 96 | +0.0114 | [+0.0031, +0.0210] | resolved |
| dezoort_hanin | 96 | +0.0137 | [+0.0048, +0.0237] | resolved |
| residual | 96 | +0.0246 | [+0.0115, +0.0390] | resolved |
| **epping** | **84** | **+0.0084** | **[+0.0020, +0.0153]** | **resolved** |

**The same panel with every arm restricted to Epping's 84 cells — the only fair
comparison, and it inverts the ranking:**

| arm | cells | mean diff | 95% CI | |
|---|---|---|---|---|
| c_lin | 84 | +0.0057 | [−0.0013, +0.0129] | |
| measured | 84 | +0.0046 | [−0.0018, +0.0112] | |
| dezoort_hanin | 84 | +0.0063 | [−0.0003, +0.0133] | |
| residual | 84 | +0.0075 | [−0.0007, +0.0160] | |
| **epping** | **84** | **+0.0084** | **[+0.0021, +0.0151]** | **resolved — the only one** |

**The W7 null holds and extends to Epping:**

```
measured - c_lin           96 cells   -0.0027  [-0.0072, +0.0020]   not distinguishable
measured - dezoort_hanin   96 cells   -0.0023  [-0.0068, +0.0022]   not distinguishable
measured - epping          84 cells   -0.0039  [-0.0084, +0.0003]   not distinguishable
epping   - c_lin           84 cells   +0.0027  [-0.0020, +0.0078]   not distinguishable
```

Our corrected boundary does not beat Epping either, and the point estimate is the
most negative of the three. On a level playing field Epping is nominally the best
of the five principled arms — a result against our own interest, reported as
found.

## NEW FINDING: the residual result is concentrated in one dataset

Removing DD's 12 of 96 cells drops residual-vs-Kaiming from `+0.0246` (resolved)
to `+0.0075` (not resolved). Twelve cells cannot do that unless the effect is
concentrated, and it is. Mean `(arm − kaiming)` per dataset:

| dataset | c_lin | measured | dezoort_hanin | residual | epping |
|---|---|---|---|---|---|
| **DD** | +0.0728 | +0.0595 | +0.0657 | **+0.1442** | — |
| ENZYMES | +0.0017 | +0.0012 | +0.0000 | +0.0062 | +0.0017 |
| IMDB-BINARY | +0.0086 | +0.0059 | +0.0156 | **−0.0242** | +0.0148 |
| IMDB-MULTI | +0.0055 | +0.0076 | +0.0043 | **−0.0103** | +0.0046 |
| MUTAG | +0.0259 | +0.0118 | +0.0176 | +0.0639 | +0.0309 |
| NCI1 | +0.0068 | +0.0034 | +0.0045 | +0.0154 | +0.0052 |
| PROTEINS | −0.0048 | +0.0093 | +0.0063 | +0.0107 | +0.0042 |
| PTC_MR | −0.0037 | −0.0073 | −0.0045 | −0.0091 | −0.0023 |

**DD contributes 73.3% of residual's total effect from 12.5% of the cells**
(mean +0.1442 there, max +0.2550, against +0.0075 across the other seven). DD is
an outlier for *every* arm — it has by far the largest graphs (median 240 nodes),
so depth collapses hardest there and initialization matters most.

Residual is also **negative on both IMDB sets** (−0.0242, −0.0103): it does not
merely fail to help there, it hurts.

This does not make s8's `+0.0246` wrong — it is the correct 96-cell number — but
"changing the aggregation operator beats every initialization choice" rests
overwhelmingly on one dataset, and that belongs in the text.

## What this does NOT change

**The paper's reported results are unaffected.** §8 reports the W7 grid over
**5 arms**; adding a sixth changes the reported comparison only if the full
3840-cell grid is re-run, which took ~23 h across two shards. No manuscript claim
is currently false: nothing in the paper asserts the Epping arm was implemented,
and the AI-disclosure sentence ("where a prescription could not be extracted in
closed form we did not implement an approximation of it") remains true — the
prescription still has no closed form, and what was implemented is their actual
recursion, not an approximation of it.
