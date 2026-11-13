# Sensitivity of the fitted width exponent to the range of widths

**Status: post hoc, written 13 Nov 2026 during the discussion period. Not registered, not one of the twenty-two predictions (class D in `PROVENANCE_CLASSES.md`).**
The script is `theory/width_sensitivity.py`; it reads only `theory_out/eg_audit_analysis.json`, `theory_out/eg_chain_crosscheck.json` and
`theory_out/reduced_chain_true_std2048.json`, runs no network and no chain, and writes `theory_out/width_sensitivity.json`.

## The question

The paper reports a pooled zero-bias exponent of -0.56 [-0.66, -0.46] over 24 graphs (E-g), and says it is "a finite-range measurement, not the
asymptote" because the exact chain's own displacement has slope -0.61 over F in [16, 2048]. A reader may ask whether -1/2 survives any choice of
range or only the one reported. This file refits the slope on every contiguous range of at least three widths and sets it beside two references
over the same range: the leading-order law 100 (exp(sqrt(3/F)/2) - 1), and the exact chain's own stored C_q displacement.

## What it shows

MLP, tanh, zero bias, pooled estimator, depth L = 2560 (the converged depth). Slope with a 95% parametric-bootstrap interval, and the two references:

| widths | network slope | exact chain | leading-order law | contains -1/2 |
|---|---|---|---|---|
| 16 to 128 | -0.75 [-0.78, -0.72] | -0.715 | -0.535 | no |
| 16 to 1024 | -0.65 [-0.72, -0.61] | -0.618 | -0.523 | no |
| 48 to 512 | -0.59 [-0.65, -0.54] | -0.576 | -0.519 | no |
| 128 to 512 | -0.49 [-0.61, -0.39] | -0.552 | -0.514 | yes |
| 128 to 1024 | -0.56 [-0.72, -0.43] | -0.541 | -0.512 | yes |
| 256 to 1024 | -0.52 [-0.81, -0.29] | -0.529 | -0.510 | yes |

The full lists for L = 2560, 640 and 160 are in `theory_out/width_sensitivity.json` (script output).

1. **The exponent depends on the range, and it depends in the way the exact chain does.** Fits that include F = 16 or 48 give -0.6 to -0.75 and exclude
   -1/2; fits that start at F = 128 give -0.5 to -0.56 and contain it. Over every range the network slope is close to the exact chain's slope on the
   same range (the two differ by 0.01 to 0.12 at L = 2560, mostly under 0.07), and both move toward -1/2 as the range moves to larger widths. So the steepness at small
   widths is pre-asymptotic behaviour of the chain, which Theorem 3 does not claim to describe, and not a different law.
2. **The leading-order law alone does not reproduce the slope at small widths** (about -0.52 to -0.535 on every range). The paper's measured exponent is
   not evidence for -1/2 on the ranges that include F = 16; it is evidence that the network follows the chain.
3. **The network is steeper than the chain on three short ranges** (16 to 128, 16 to 256 and 48 to 256 at L = 2560; by 0.035, 0.066 and 0.118 in slope), and
   the crude interval excludes the chain's slope on each, by 0.005 to 0.03. We have no explanation beyond the interval being a stand-in (see below); these
   are the short ranges, where the fit has the fewest widths.
4. **At L = 160 the intervals are wide: no range that starts at F >= 128 excludes -1/2, and four ranges contain -1** (16 to 128, 16 to 256, 48 to 256 and
   512 to 2048). The conclusions above are therefore read from L = 2560, where the intervals are narrower; L = 160 does not contradict them but cannot test them.
5. **The 24-graph mean** has only four widths (16, 48, 128, 256). Its point slopes are -0.58 (16 to 128), -0.56 (16 to 256) and -0.59 (48 to 256), against the
   exact chain's -0.715, -0.674 and -0.592. Only the stored mean per width is kept in the analysis file, so no interval is given for these.

## What it does not show

- It does not establish -1/2 as the exponent on any measured range. It shows that the data cannot distinguish -1/2 from the chain's finite-range slope,
  which is what the paper says.
- The bootstrap is a crude stand-in: each stored pooled value is drawn from a normal law with standard deviation (hi - lo) / 3.92 taken from its stored
  95% percentile interval. The stored intervals are asymmetric in places and the draws ignore that. The widths of the reported intervals should be read as
  indicative, not as coverage statements.
- The exact-chain slopes come from stored C_q values of the chain at L = 160 (its stationary crossing is depth-independent in principle) and, for F = 2048,
  from a separate run; they carry their own Monte Carlo error, which is not propagated.
- It is a second look at data already analysed. It is reported whatever it showed.
