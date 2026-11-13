# E2-box: FALSIFIED as registered; what the windows contain (2026-09-23)

Pre-registration `PREREG_e2_boxcount.md` (31ead6a). 512 fresh realizations per window, nested budgets.

| S | W1 px / D | W2 px / D |
|---|---|---|
| 1 | 1606 / 1.45 | 4527 / 1.77 |
| 8 | 846 / 1.46 | 1602 / 1.59 |
| 32 | 406 / 1.53 | 768 / 1.49 |
| 128 | 206 / 1.45 | 491 / 1.31 |
| 512 | 127 / 1.31 | 318 / 1.23 |

**Verdict as registered: FALSIFIED.** H1 fails narrowly (W1 keeps 15% of its S = 8 pixels, threshold 10%). H2 fails:
W2's pixel count still falls with S, and its "resolved" fraction is 0.

**The registered "resolved" test was infeasible, a design error of mine.** It required both cells adjacent to a boundary
pixel to be more than 2 SE from zero, but at a gentle crossing those are exactly the near-zero cells. It returns 0 whether or
not a curve exists.

**Post-hoc diagnostic** (`experiments/e2_boxcount_diag.py`, S = 512, cells classed as > +2 SE, < −2 SE or ambiguous):
- W1 (around the infinite-width edge): 8931 clearly negative, 58 clearly positive (all at the far corner, where the real
  crossing clips in), 227 ambiguous. **There is no boundary near the conic**; its level set is speckle plus a corner fragment.
- W2 (around the finite-width crossing): 3534 positive, 5126 negative, 556 ambiguous. **A genuine boundary crosses 76 of 96
  rows**, but at S = 512 it sits in an ambiguous band about 5 cells (0.094 in σ_s) wide. Band width scales as S^{-1/2}, so
  resolving it to one cell needs S ≈ 1.3 × 10⁴ realizations.

**Reading.** Locating the crossing is necessary for box-counting and not sufficient. Aimed at the infinite-width edge, the
measurement has nothing to measure. Aimed correctly, at F = 6 it measures a band of noise unless the averaging budget is
about 25 times larger than any used so far. So neither window supports a claim about the frontier's fine-scale geometry at
this width.
