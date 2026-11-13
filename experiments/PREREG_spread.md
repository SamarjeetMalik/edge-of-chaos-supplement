# PRE-REGISTRATION — does a spectral functional beyond mu_max explain the per-graph spread?

**Written 2026-08-15, W3, BEFORE any fit is run.** This file is mtime-stamped and
append-only. Nothing below may be edited after the first regression is executed; results
go in a separate `RESULT_spread.md`.

Owning script: `theory/kronecker_spread.py`. Run E8 (the cluster) for the decisive corpus.

---

## 1. The open question this addresses

On the graph-active ray `sigma_n = 1/(2 mu_max)`, `C_lin` predicts `sigma_s = 0.8660`
for **every** graph — that is the point of the ray. The measured tanh crossings
nevertheless spread **1.223 to 1.672** (mean 1.513, sd 0.131) across 17 graphs, and
correlate with `mu_max` only at **r = 0.29** (R^2 ~ 0.08).

`START_HERE.md` §5.4: *"Nothing in the current theory explains that spread."*
`induced_boundary.py --table2` prints the same thing unprompted: *"on this ray BOTH
C_lin and C_ind are graph-independent by construction, so neither can explain the
per-graph spread."*

**This pre-registration is the merge's load-bearing test.** If it fails, the ICLR
submission reverts to the single-headline displacement paper (see the plan's Risks
table, abort date **Sep 10**).

---

## 2. The derivation that produces the predictor

This is a derived hypothesis, not a fishing expedition. The predictor below is written
down **before** looking at any crossing data.

Backbone Prop. 1 linearizes the tangent recursion and states the top second-moment
growth rate as `sigma_s^2 + mu_max(A)^2 sigma_n^2`, **"attained on the leading
eigenvector"**. That last clause is the hypothesis at issue.

In the exact vectorized form (an internal note Def. 8.1, re-derived in
`theory/kronecker_spread.py`), the layer map is

```
L_l  =  sigma_s (W_s^T (x) I_N)  +  sigma_n (W_n^T (x) A)
```

so the per-layer graph gain realized by a tangent direction `v` is the Rayleigh
quotient of `A^2`:

```
Q(v)  =  ||A v||^2 / ||v||^2  =  sum_i mu_i^2 c_i^2 ,     c = coords of v in the eigenbasis, sum c_i^2 = 1
```

`Q(v) <= mu_max^2`, with equality **iff** `v` is parallel to the top eigenvector. At
finite `N` (our graphs are `n = 8..37`) the tangent direction carries weight on every
mode, so the realized gain is strictly smaller than the linearization assumes. Under an
isotropic (unaligned) reference direction, `E[Q] = Tr(A^2)/N = sum_i mu_i^2 / N`.

Define the **spectral participation ratio**

```
pi(G)  :=  sum_i mu_i^2 / (N mu_max^2)  =  ||A||_F^2 / (N mu_max^2)   in (0, 1]
```

`pi = 1` iff all spectral mass sits in one mode; `1 - pi` is exactly the spectral mass
the `mu_max`-only linearization discards.

Criticality on the graph-active ray with realized gain `pi_eff * mu_max^2`:

```
sigma_s,crit^2  =  1 - pi_eff / 4          (C_lin is the pi_eff = 1 case: sqrt(3)/2 = 0.8660)
```

**Signed prediction.** Smaller `pi` ⇒ larger `sigma_s,crit`. So the slope of
`sigma_s,crit^2` on `pi` is **negative**. A positive slope refutes the mechanism even at
high R^2.

### What this does NOT claim

It does not claim to explain the **mean** displacement. The mean is a nonlinear effect —
the linear control lands at 0.947, and only the `phi'` damping carries 0.947 -> ~1.51.
**This test targets the spread about that mean, and nothing else.** Any writeup that
lets it drift into explaining the mean is wrong.

---

## 3. Hypotheses, fixed now

- **H1 (primary).** `sigma_s,crit^2 = a + b * pi(G)` with **b < 0**, and `R^2 >= 0.60`.
- **H0 (null).** No spectral functional in the closed list below beats `R^2 = 0.30`; the
  spread is not a spectral-deficit effect and the fusion fails.

## 4. Closed candidate list — no post-hoc additions

| id | functional | role | signed prediction |
|---|---|---|---|
| **x1** | `pi = sum mu_i^2 / (N mu_max^2)` | **PRIMARY** | **negative** |
| x2 | `mu_2 / mu_max` (spectral gap ratio) | secondary | none |
| x3 | `1 / N` | secondary | none |
| x4 | `Var(deg) / mean(deg)^2` | secondary | none |
| x5 | `mu_max` | incumbent baseline | none (r = 0.29 reported) |

Adding a sixth functional after seeing results voids this pre-registration and must be
declared as exploratory in the paper.

## 5. Analysis plan, fixed now

- **Response (primary):** `sigma_s,crit^2`, the derived-linear form. **Secondary:** raw
  `sigma_s,crit`. Both reported; no other transformation is permitted.
- **Model:** ordinary least squares, single predictor, intercept free. No interactions,
  no polynomial terms.
- **Uncertainty:** BCa bootstrap over graphs, 10,000 resamples, `seed=0`. Report R^2 with
  a 95% CI and the slope with a 95% CI.
- **Multiplicity:** x1 is primary. x2–x5 are secondary and reported with Holm correction.
  A secondary predictor that outperforms x1 is reported as such and **cannot be promoted
  to primary** in this paper.
- **Corpus:** the decisive test is E8 on **>= 40 graphs** chosen to span `pi`, since the
  existing 17 were selected to span `mu_max`, not `pi`.

## 6. Gates, fixed now

| Outcome on the >= 40-graph corpus | Verdict | Consequence |
|---|---|---|
| `R^2 >= 0.60` **and** slope `b < 0` with CI excluding 0 | **PASS** | The fusion holds. §6 of the paper is the unification section; the merge is a single paper. |
| `0.30 <= R^2 < 0.60`, correct sign | **PARTIAL** | Ship as "partially explained, and here is what it is not." §6 shrinks; the merge survives with a hedged claim in the abstract. |
| `R^2 >= 0.60` but slope `b > 0` | **REFUTED** | High fit, wrong direction ⇒ the mechanism is wrong and the correlation is confounded. Treated as FAIL. |
| `R^2 < 0.30` | **FAIL** | §6 becomes a negative result ("the spread is not a `mu_max` effect and is not explained by these five functionals"). **Part I moves to the appendix / ICML 2027 and the merge aborts.** |

## 7. The 17-graph pilot is explicitly non-decisive

`theory/kronecker_spread.py` will run this regression on the existing 17 graphs today.
That run is a **pilot**: 17 points, and — decisively — the corpus was assembled to span
`mu_max = 2.387..11.466`, not to span `pi`. It informs the E8 design and nothing else.
**The gate in §6 is evaluated only on the >= 40-graph corpus.** A positive pilot does not
license writing the section; a negative pilot does not trigger the abort.

## 8. What would make this test void

- If `pi` turns out near-constant across the corpus (range < 0.1), there is no
  variation to regress on and the test is **void** — report it as void, do not report a
  low R^2 as evidence against the mechanism.
- If the crossing measurements fail the Q0 fidelity gate on the new corpus.
- If `pi` is collinear with `mu_max` at `|r| > 0.9`, the two are not separable on this
  corpus and the test is **void** — the same confounding trap as `E[phi'^2]` vs `CV`
  in Table 5, which this project has already been caught by once.

---

*Both readings are publishable. A refutation of our own preferred mechanism is in
keeping with this project's record — three self-retractions are already on file, and the
`C_ind` gate failed as designed on 2026-08-15.*
