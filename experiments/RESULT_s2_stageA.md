# Result: S2 Stage A (exploratory pilot, not registered): reservoir GNNs against gain

Runner: `experiments/s2_reservoir.py` (commit a1eb831). Run on 2026-09-25: 432 jobs = 3 TU datasets (MUTAG, PROTEINS, IMDB-BINARY) ×
F ∈ {16, 32, 64} × L ∈ {F, 4F} × 3 arms (tanh; linear control; degree-preserving shuffle) × 8 reservoir seeds. CPU only. The datasets
were copied from the author's machine (no download).

## The plan's go/no-go rule: **NO-GO**

The plan (`PLAN_2028_SCORE_v2.md`, S2) asked for **a tanh accuracy peak at s\* ∈ [0.5, 2] at the pilot widths, with the linear control
peaking elsewhere or flat**. It is not met.

- The tanh curve has no sharp optimum. The accuracy gained at the peak over s = 0 is **0.000–0.025**, often with a bootstrap CI
  touching 0.
- The peak location is poorly determined, and differs by dataset:
  - MUTAG at L = F: 1.75–2.25;
  - MUTAG at L = 4F: 0.25–1.0;
  - **PROTEINS: −0.75 to +0.25 in every setting**;
  - IMDB: 0.25–0.75.
- So there is no evidence that a reservoir is best *at* C_q(F), and Stage B as planned (a peak tracking C_q, and C_q beating C_lin by a
  margin) is not justified.

## What the pilot did show (post hoc, to be tested before any claim)

At depth L = 4F the tanh accuracy is **a plateau on a band, with losses on both sides**. The range across s is 0.13–0.21, against
0.03–0.07 at L = F.

| | below s = 0 | plateau | beyond s ≈ 1.5 |
|---|---|---|---|
| IMDB, L = 4F | drops 0.02–0.05 (e.g. 0.649 → 0.616 at F = 32) | s ≈ 0 to 1–1.25 | down 0.10–0.14 by s = 4 |
| MUTAG, L = 4F | small dip | s ≈ 0 to 1–1.25 | down 0.15–0.19 by s = 4 |
| PROTEINS, L = 4F | flat | s ≈ −1 to 0.75–1.25 | down about 0.06 by s = 4 |

s = 0 is **C_lin(F)**, the exact finite-width linear boundary (Theorem 1), and the MLP C_q sits at s ≈ 1.15–1.56 for F = 64 down to 16 (the reservoir's normalized-adjacency graphs have their own C_q, not computed here). The
band [C_lin(F), C_q] is exactly where Corollary 1 proves |2Fχ*| ≤ 1: the depth-L log-gain is at most about L/(2F), which is ≤ 2 at
L = 4F.

That the losses appear at L = 4F and mostly vanish at L = F is what one expects if accuracy is governed by the total log-gain L·χ\*(s)
rather than by s.

**Degree-shuffle control.** On IMDB the shuffled graphs score as well as the originals (degree information suffices), and they show the
same band. The band is a property of the reservoir dynamics, not of graph-specific information.

**Linear control.** Its peaks sit at s ≈ 2.5–4 on most settings, with small ranges (0.006–0.07). There is no band.

## A revised hypothesis, for the author to decide on (not registered)

**S2′: "Reservoir accuracy is a function of the total log-gain L·χ\*(s)."** It plateaus while L·|χ\*| = O(1), which is the band
[C_lin(F), C_q] at L = O(F), and decays outside it. Predictions:
- (i) the curves at different (F, L) collapse when plotted against L·χ\*(s), with χ\* measured on the same reservoir;
- (ii) the band's lower edge sits at s = 0 = C_lin(F) at every F;
- (iii) the upper-edge location in s is F-independent to leading order.

This would give the paper's proved band a practical reading ("the usable band of a deep random reservoir"), without claiming that
C_q is an optimum. It needs its own registration, with the linear control and an L sweep (L ∈ {F, 2F, 4F, 8F}).

## Status
S2 as planned: **stopped (no-go)**. S2′: a proposal only.
