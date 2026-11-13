# PRE-REGISTRATION — does E[phi'^2] or CV[phi'] order chi*?

**Written 2026-08-15, W4, BEFORE any activation family is constructed or measured.**
mtime-stamped, append-only. Results go in a separate `RESULT_identifiability.md`.

Owning script: `experiments/identifiability.py`. Decisive measurement: E10 on the cluster.

---

## 1. The confound

Report Table 5, at `sigma_s = 1.5`, `sigma_n = 1/(2 mu_max)`, `F = 6`, `L = 160`, 64 seeds:

| phi | chi* | E[phi'(Z)^2] | CV[phi'(Z)] |
|---|---:|---:|---:|
| erf | -0.0243 | 0.5186 | 0.4702 |
| tanh | -0.0269 | 0.5126 | 0.4427 |
| arctan | -0.0336 | 0.5032 | 0.3914 |
| sublinear | -0.0423 | 0.4953 | 0.3194 |
| softsign | -0.0473 | 0.4887 | 0.2604 |
| identity | +0.3687 | 1.0000 | 0.0000 |

**Both columns order `chi*` perfectly.** Five activations, two monotone predictors, one
operating point, one graph. Report section 7.1 says so itself and defers the fix:

> *"CV[phi'(Z)] also orders the activations perfectly on these data, and with five
> activations we cannot separate the two candidates ... the obvious test --- constructing
> activations with matched E[phi'(Z)^2] but different CV, or the reverse --- we leave to
> future work."*

This is the most predictable reviewer objection in the paper. It is now also on the
critical path for **W1**, whose measured slack correlates with CV at -0.843 while being
built from `E[phi'^2]` --- the identical confound. W4 resolves both or neither is claimed.

## 2. The activation family

```
phi(x) = sum_k a_k b_k tanh(x / b_k),      a_k >= 0,  sum_k a_k = 1,  b_k > 0
phi'(x) = sum_k a_k sech^2(x / b_k)
```

This is odd, `C^1`, has `phi'(0) = sum a_k = 1` and `sup|phi'| = 1`, so **Propositions 1
and 2 apply unchanged** and the constructed activations are admissible members of the
same class as the five already tested. Large `b_k` contributes a near-constant slope
(raises the mean, lowers the spread); small `b_k` contributes a sharply peaked one
(lowers the mean, raises the spread). Mixing the two is what buys independent control of
`E[phi'^2]` and `CV[phi']`, which no single-parameter family provides.

## 3. Design vs verification — fixed now

Design targets are computed under the **mean-field induced state law**: `Z ~ N(0, q*)`
with `q* = g E[phi(sqrt(q*) xi)^2]`, `g = sigma_s^2 + mu_max^2 sigma_n^2 = 2.5` at the
operating point, using the verified solver in `induced_boundary.py`.

**Mean field is a design tool here, not an estimator.** Checked against Table 5 on
2026-08-15, it reproduces the rank ordering of `E[phi'^2]`, `CV[phi']` and `mean|Z|`
**exactly** (5/5 each) but is biased in magnitude at `F = 6`: `E[phi'^2]` low by ~0.045,
`CV` high by ~0.06. That bias is expected and is the paper's own thesis --- `F = 6` is far
from the width limit.

**Consequence, fixed now:** the achieved decorrelation must be **re-reported at `F = 6`
from the measured state law**, not from the design targets. A family that decorrelates in
mean field and not at `F = 6` is a failed construction and must be reported as one.

## 4. The two families

| | matched | spread | tolerance on the matched quantity | required spread |
|---|---|---|---|---|
| **Family I** | `E[phi'^2]` | `CV[phi']` | +-0.5% relative | `CV` range >= 0.15 |
| **Family II** | `CV[phi']` | `E[phi'^2]` | +-2% relative | `E[phi'^2]` range >= 0.05 |

Both families are constructed at the same operating point and measured on the same
graph-active ray as Table 5. Minimum 5 members each.

## 5. Void conditions — fixed now

The test is **void**, and must be reported as void rather than as evidence either way, if:

- **V1.** Either family fails its tolerance or its required spread (section 4), at the
  design stage or after `F = 6` verification.
- **V2.** Across the union of both families, `|corr(E[phi'^2], CV[phi'])| > 0.7` at
  `F = 6`. The whole point is to break that correlation; if it survives, nothing has been
  separated.
- **V3.** The measured `chi*` confidence intervals within a family all overlap, i.e. the
  design is underpowered to resolve any effect. (Report the achieved resolution.)

`START_HERE.md` section 5.2 is explicit about this: *"Report the achieved decorrelation ---
if the families stay correlated the test is void and must be reported as void."*

## 6. Outcomes — both pre-registered, both publishable

Primary comparison: within each family, the extreme members' `chi*` with 8 seed-groups
and 95% bootstrap CIs.

| chi* varies in Family I (E matched, CV spread) | chi* varies in Family II (CV matched, E spread) | Verdict |
|---|---|---|
| yes | no | **`CV[phi']` is the driver.** `E[phi'^2]` falsified as the mechanism. Report section 7.1's stated preference is wrong; W1's slack story is the mechanism and the paper says so. |
| no | yes | **`E[phi'^2]` is the driver**, as section 7.1 prefers. The preference becomes a demonstration. |
| yes | yes | Both carry signal. Report jointly; neither is *the* mechanism. |
| no | no | Underpowered or the mechanism is neither. **Void under V3**; report the achieved resolution and what it excludes. |

"Varies" means the extreme members have **disjoint** 95% bootstrap CIs. Overlapping CIs
are reported as overlapping --- but note that on this apparatus the real intervals have
been +-0.004, an order of magnitude tighter than a previous revision assumed, and that
error wrongly retracted two correct conclusions. Small magnitude is not unresolved.

## 7. What would make this a rescue rather than a test

- Adding a third family after seeing results.
- Loosening a tolerance in section 4 after a construction fails it.
- Reporting only the family that came out significant.
- Dropping a member whose `chi*` is inconvenient.

None of these is permitted. The construction search is over `(a_k, b_k)` only and reads
**no `chi*` measurement whatsoever** --- `identifiability.py --design` imports the
mean-field solver and nothing else.

---

*This project has three self-retractions on file and refuted its own preferred `C_ind`
hypothesis on 2026-08-15 against a gate set in advance. Refuting `E[phi'^2]` here would be
the fourth, and the paper is stronger for having run the test than for having deferred it
again.*
