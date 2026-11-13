# RESULT — E8, the decisive run. **The fusion FAILS its gate. The merge aborts.**

**2026-08-15.** Pre-registration: `experiments/PREREG_spread.md` + `_amendment.md`, both
written before any fit. Script `experiments/e8_spread.py`. Data `e8_out/e8_spread.json`.
Corpus: 65 graphs staged by `experiments/e8_corpus.py` to span `r = d̄/μ_max`.
Q0 = `0.000e+00` on every graph. 8 seed-groups, `F = 6`, `L = 160`, `S = 8`, `res = 100`.

---

## Verdict

```
primary predictor r :  R^2 = 0.179   95% CI [0.005, 0.457]   slope -3.526
gate                :  R^2 >= 0.60
=> FAIL
```

Per `PREREG_spread.md` §6, `R² < 0.30` is **FAIL**: the fusion is not supported, §6 of the
paper collapses to a negative result, Part I moves to the appendix and the ICML 2027
paper, and **the submission reverts to the single-headline displacement paper**.

The abort date was Sep 10. The gate fired on Aug 15, with 41 days still on the clock.

| predictor | R² | 95% CI | slope | sign |
|---|---:|---|---:|---|
| **r (primary, amended)** | **0.179** | [0.005, 0.457] | −3.526 | correct |
| π (original primary) | 0.213 | [0.087, 0.365] | −6.266 | correct |
| μ_max (incumbent) | 0.139 | [0.015, 0.395] | +0.156 | — |
| 1/n | 0.040 | [0.000, 0.205] | +9.216 | — |

## What survives: the mechanism is real, and far too small

The nested test is the properly conditioned question — does the graph carry information
beyond its spectral radius?

```
R^2(mu_max)      = 0.139
R^2(mu_max, r)   = 0.243
Delta R^2        = +0.104        permutation p = 0.0140
```

**`r` carries statistically significant information beyond `μ_max` (p = 0.014), with the
predicted negative sign.** The spectral-deficit mechanism is not refuted — it is real and
it is small. It explains ~18% of the spread on its own and adds ~10 points of R² over the
incumbent.

That is a genuine, reportable finding. It is not a 0.60-R² unification, and the paper must
not pretend otherwise: a mechanism that adds 0.10 R² cannot carry a section claiming two
failures share one object.

## Honest notes on the run

- **59/65 graphs produced a crossing.** Six did not, and their absence is not random with
  respect to `r`: on the 59 with crossings `corr(r, μ_max) = −0.311`, against `+0.037` on
  the full staged 65. The corpus was decorrelated by design; the *measurable* subset is
  less so. Any future re-test must report this attrition rather than the design figure.
- The crossing range widened to **0.941–2.577** (sd 0.376) from the original 17-graph
  1.223–1.672 (sd 0.131), as intended — the corpus spans a much wider `μ_max` and `r`.
- `corr(π, μ_max) = −0.802`, again confirming Amendment 1: `π = r/μ_max` cannot be
  decorrelated from `μ_max`, so the marginal π regression was never the right test.
- π marginally out-scores `r` (0.213 vs 0.179). That does **not** rehabilitate π — π is
  partly re-encoding `μ_max`, which is exactly why the amendment made `r` primary. Report
  both, and report why.

## Consequences, per the plan's Risks table

1. **The merge aborts.** One paper, one headline: the measured order/chaos boundary lies
   41–93% outside its linearization, mean field predicts zero displacement, and the
   quenched bound explains it.
2. **§6 becomes a negative result**, not a unification: *"the per-graph spread is not a
   `μ_max` effect; a spectral-deficit functional `r` adds significant but small
   explanatory power (ΔR² = +0.10, p = 0.014); the spread remains substantially
   unexplained."* That is more than the backbone currently says — §5.4 of `START_HERE`
   says nothing explains it — so it is a small positive, honestly scoped.
3. **Part I (the metric half) moves below the bibliography** and to the ICML 2027 paper.
   Its own results stand and are unaffected: the collapse is total (`α = 0` exactly across
   a 13× range of spectral distance, machine zero in float64), and above-1-WL separation
   does **not** scale with spectral distance once graph size is controlled.
4. **Nothing measured is wasted.** W2, W4, W5 and W8 all produced results that belong in
   the reverted paper or its appendix; W3's Lemma 8.4 / Thm 8.5 proofs stand on their own
   and the refuted `σ_s > 1/√n` corollary is a recorded negative.

## Why this is the right outcome

The gate was set before the corpus was built, the corpus was built to give the hypothesis
its best chance (`corr(r, μ_max)` driven from −0.673 to +0.037), the predictor was derived
from Prop. 1's own "attained on the leading eigenvector" clause rather than fitted, and the
amendment that made `r` primary was filed before any crossing was read. The hypothesis had
every procedural advantage and still returned 0.179.

Four self-refutations are now on file for this project — `C_ind`, the identifiability
test, the two W4 thresholds — and this is the fifth. The paper is stronger for having run
the test than for having deferred it.
