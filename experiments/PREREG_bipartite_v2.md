# Pre-registration: bipartite test v2 (control power fix)

Committed before any v2 run. v1 primary (0051930, F=1024, L=640): FALSIFIED by its own
rule; partners depth-limited (43-57% of exact C_q). v1 follow-up (f835ee2, F=512,
L=2560): INCONCLUSIVE -- bipartite graphs matched the chain (Q4 0.80 [0.16,1.84],
C16 0.84 [0.15,2.01] vs chain 0.92%) but the controls' 95% intervals straddled the
decision threshold (rr4-n16 3.82 [2.43,5.18], C15 2.93 [1.78,4.06], threshold 2.66%).
v2 fixes the diagnosed failure (control noise), not the rule.

## Hypothesis (unchanged from f835ee2)

Bipartite regular graphs at F=512, L=2560 are displaced per the exact chain's
bipartite branch (~0.92%), non-bipartite partners per the chain's standard branch
(~5.32%), and the two classes separate.

## Design change (the only one)

Re-run the two CONTROLS ONLY (rr4-n16, C15) at F=512, L=2560 with 32 seed groups
instead of 8 (protocol otherwise identical to f835ee2: node-uniform input, 8 groups
x S=8 -> 32 groups x S=8, interpolation identical). Bipartite values from v1 are
carried over unchanged (they are already tight relative to the threshold).

**Amendment (committed before launch, correcting a transcription error above):** v1
used 8 groups x S=4 (32 field evaluations, per `bipartite_followup.py`), not S=8.
v2 keeps S=4 and quadruples the groups: 32 groups x S=4 = 128 evaluations, seeds =
the v1 eight (42, 7, 13, 21, 37, 55, 71, 89) plus 24 primes (97..223), same
interpolation grid, same everything else.

## Decision rule (fixed now)

With the v2 control CIs and the v1 bipartite CIs:
- SUPPORT the bipartite branch if every bipartite mean lies strictly below every
  control's 95% lower bound AND every control's 95% lower bound exceeds the chain's
  bipartite prediction 0.92% by more than its own half-width.
- FALSIFY if any bipartite mean lies inside a control's 95% interval.
- Otherwise: INCONCLUSIVE, reported as such.

Either decisive verdict is a publishable outcome; no re-running after seeing data.

## Cost

~2,100 s per graph per 8 groups -> ~2.5 h per control, ~5 h total, CPU float64.

## Reporting

Paper reports v1 and v2 side by side with both rules; v2 never overwrites v1.
