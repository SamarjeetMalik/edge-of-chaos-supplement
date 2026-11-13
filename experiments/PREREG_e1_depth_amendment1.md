# PREREG E1 — Amendment 1 (2026-09-18)

**Status when written: no outcome-bearing run has happened.** No MNIST run of any arm exists. The only
runs so far used the runner's `--synthetic` Gaussian-mixture stand-in with 20 steps, which the runner
refuses to use for a verdict. They were a mechanics test.

## What changes: the calibration gate needs the *predicted direction*

The original gate: **VOID** if at r = 8 the CI of Δ_lin includes 0 for 2 or more widths.

**The defect.** As worded, a CI lying entirely *below* 0 counts as "detecting". That is the positive control
coming out backwards: the linear network at g = 1 training *better* than at g_lin(F), against an exponent
gap known exactly. A control with the wrong sign does not show the protocol has power in the direction the
test needs. The synthetic mechanics run produced exactly this at F = 16, Δ_lin = −0.001 [−0.004, −0.000],
and the original rule would have counted it as a detection.

**Replacement gate.** At r = 8:
- **PASS** if Δ_lin's CI lies entirely **above** 0 for 2 or more of the 3 widths, **and** for no width does
  it lie entirely below 0.
- **VOID** otherwise.
- If any width's CI lies entirely below 0, the analysis additionally reports **CONTROL CONTRADICTS
  THEORY**. For a linear network with a known exponent gap, that result would be a finding in its own
  right, and would be written up rather than treated only as a failed gate.

Nothing else changes: H1, H2, the floor rule, the verdicts and the secondary list stand as written.
