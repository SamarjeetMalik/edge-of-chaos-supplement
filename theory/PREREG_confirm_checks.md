# Registration: confirmatory re-runs of two post hoc thresholds (2026-09-25)

**Approved by the author 2026-09-25** ("go ahead with ... confirmatory re-runs"). Committed with `theory/confirm_checks.py` before it ran.

Two `verify_proofs` checks have thresholds chosen after seeing data, as their names disclose:

- **C1: Prop [critical].** Rule: (1 − c_F(½))·log F ≤ 3, and c_F(½) ≤ 1 + 3/F + 3 SE, at F = 64 and 256. The value 3 was chosen after the
  exploratory R6 run.
- **C2: Prop [critical] Step 3.** Rule: min over 12 corner states × 20,000 draws of (1 − ρ′²)/q² ≥ 0.1. The value 0.1 was chosen after a probe
  that gave 0.24.

**Protocol.** Identical code paths, sizes and pass rules. Only the seeds are new: C1 uses base 530000, C2 uses 20270101. Neither seed
has been used before. Each check is run once, and the result is reported whatever it is.

**Consequence.**
- **Both pass:** the two check names change from "set post hoc" to "set post hoc, confirmed on fresh seeds (2026-09-25)".
- **Either fails:** the check is reported as failed in the Repro paragraph, and the threshold is not adjusted. For C1 a failure would
  mean the constant 3 is too small at these F. That does not falsify Proposition 8, whose C is not explicit, but the check would be
  withdrawn. For C2 a failure would contradict the floor as proved, and the proof would be re-examined.
