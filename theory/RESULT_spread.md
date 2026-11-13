# RESULT — W3 proof verification, and the 17-graph pilot

**Run 2026-08-15.** Pre-registration: `experiments/PREREG_spread.md` (written first).
Script: `theory/kronecker_spread.py`. Data: `theory_out/spread_pilot_17graphs.json`.

---

## Part A — the four an internal note §8 claims, verified

`python theory/kronecker_spread.py --selftest` → **SELFTEST: PASS**

| # | Claim | Result |
|---|---|---|
| A1a | Lemma 8.4, algebraic half (fixed weights) | max rel dev **2.63e-16** — an identity, not a tolerance |
| A1b | Lemma 8.4, moments `E[WsWsᵀ]=I`, `E[WsWnᵀ]=0` | dev 2.69e-03 / 2.46e-03 at 80k draws, against a 5-SE gate of 1.25e-02 / 8.84e-03 |
| A2 | **Theorem 8.5** one-step identity | rel dev **1.18e-03** at 200k draws |
| A3 | Lemma 8.7 power series | max rel dev **3.13e-16** — exact |
| A4 | the `σ_s > 1/√n` corollary | growth coefficient **1.0047** under N(0,1/F), **6.0136** under N(0,1) at F=6 |

### A1/A2 — the two `TODO` proofs are short, not long

The source calls Theorem 8.5's derivation *"quite long but not that difficult … it
requires calculating the expectation value of many cross terms"*. It does not. Condition
on the states `h₁ᵏ, h₂ᵏ`, which are independent of layer `k`'s weights:

```
Δ_{k+1} = σ_s (Wsᵀ ⊗ I)Δ_k + σ_n (Wnᵀ ⊗ I) u_k ,     u_k = vec(A₁H₁ᵏ) − vec(A₂H₂ᵏ)
```

`W_s ⊥ W_n` and both are mean zero, so the cross term drops in expectation and

```
E‖Δ_{k+1}‖² = σ_s²‖Δ_k‖² + σ_n²‖u_k‖²
```

which is Theorem 8.5 with `Q_k = ‖u_k‖²/‖Δ_k‖²`. Three lines. The source's `C·σ²` prefactor
is **1** under this repository's `N(0, 1/F)` normalization. Lemma 8.4 decomposes the same
way: one algebraic expansion (A1a) plus two elementary Gaussian moments (A1b).

### A3 — Corollary 8.8's flagged "notational mixup" is the product order

The power series holds exactly, but the weight product is **layer-ordered**, and the
direction depends on the convention. The source writes `T(P) = W^(k)…W^(1)`, correct for
its left-multiplied weights; under the backbone's right-multiplied convention the product
runs `W^(1)…W^(k)`. Verified to machine precision in our convention. **State the
convention explicitly wherever this is used.**

### A4 — the `σ_s > 1/√n` corollary is a weight-scaling artifact. Do not ship it.

The source derives `R_k = n(σ_s² + σ_agg² Q_{k−1})` and concludes that for
`σ_s > 1/√n` the graphs cannot contract regardless of `σ_agg`. Measured, the coefficient
multiplying `σ_s²` is:

- `1.0047` under `W ~ N(0, 1/F)` — this repository's convention (theory: **1**)
- `6.0136` under `W ~ N(0, 1)` at `F = 6` (theory: **F**)

The prefactor is the **width** `F`, not the graph size `n`. Under the standard
`1/F` normalization it is exactly 1 and **the threshold disappears entirely**. The
source's `n` conflates the channel count `C` with the node count; its own
`(TODO: verify)` flag was warranted. Recorded in `paper/PROVENANCE.md` as G12.

---

## Part B — the pilot regression. **It does not support H1.**

`python theory/kronecker_spread.py --pilot`

Primary: `σ_s,crit² ~ a + b·π`, predicted `b < 0`.

| predictor | R² | 95% BCa CI | slope | perm p |
|---|---:|---|---:|---:|
| **x1 π (primary)** | **0.128** | [0.000, 0.553] | **−1.578** | 0.160 |
| x2 gap ratio | 0.101 | [0.000, 0.532] | −0.659 | 0.216 |
| x3 1/n | 0.057 | [0.000, 0.334] | +2.708 | 0.351 |
| x4 degree dispersion | 0.013 | [0.000, 0.114] | +0.249 | 0.648 |
| x5 μ_max (incumbent) | 0.088 | [0.000, 0.434] | +0.047 | 0.245 |

Holm over the four secondaries: **all retain H0.**

**Verdict: the pilot does not support H1.** The sign is right (`b = −1.578`, as
predicted) and π does beat the μ_max incumbent (0.128 vs 0.088), but the CI runs to zero,
p = 0.16, and R² is nowhere near the 0.60 gate. Per `PREREG_spread.md` §7 this **does not
trigger the abort** — the gate is evaluated on the ≥40-graph E8 corpus only — but it is
weak evidence and must be reported as such.

### The pilot's real value: it tells us why the corpus cannot answer this

```
corr(π, μ_max) = +0.884
```

Just under the 0.9 threshold at which `PREREG_spread.md` §8 declares the test void. **On
this corpus π and μ_max are very nearly the same variable**, because the 17 graphs were
selected to span `μ_max = 2.387…11.466` and nothing else. That is exactly the confounding
structure that already caught this project once, with `E[φ′²]` vs `CV[φ′]` in Table 5 —
two predictors, one axis of variation, no separation.

π also never approaches 1: the range is 0.061…0.378. The two highest-π graphs (MUTAG-0 at
0.370, MUTAG-1 at 0.378 — both with gap ratio exactly 1.000, a symmetric bipartite
spectrum) carry the two **lowest** crossings, 1.223 and 1.386. That is the predicted
direction, and those two points are doing most of the work in a 17-point fit.

### Consequences for E8 — the decisive run

1. **Select the ≥40-graph corpus to span π, and to break the π–μ_max correlation.** The
   target is `|corr(π, μ_max)| < 0.5` on the E8 corpus. Concretely: add dense near-regular
   graphs (high μ_max, high π) and sparse trees/paths (low μ_max, low π) to fill the
   off-diagonal cells the current corpus leaves empty.
2. **Push π toward 1.** Regular graphs give the cleanest high-π points; complete graphs
   `K_n` give `π = 1/n·(n−1)²/(n−1)² …` — compute, do not guess, and record the achieved
   range before running the networks.
3. If the E8 corpus cannot break the correlation below 0.9, the test is **void**, and it
   must be reported as void rather than as evidence against the mechanism.

---

## Standing caution

None of Part A licenses the fusion. Part A establishes that an internal note §8's algebra is
correct (and that one of its corollaries is not). The fusion claim — that the same object
explains the per-graph spread in the displacement measurement — rests entirely on Part B,
which is currently **unsupported at R² = 0.128**.

`Q_k` governs a two-graph distance; `χ*` is a single-graph tangent exponent. The bridge
between them is the shared dependence on the sub-leading spectrum, and it is a
**hypothesis under test**, not a result.
