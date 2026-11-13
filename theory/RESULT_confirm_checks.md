# Result: confirmatory re-runs of the two post hoc thresholds (2026-09-25)

Registration: `theory/PREREG_confirm_checks.md` (commit c319da6, before the run). Runner: `theory/confirm_checks.py`, checksum
329d5092…, identical on the server. Each check was run once.

| Check | Rule | Original seeds | Fresh seeds | Verdict |
|---|---|---|---|---|
| C1: Prop [critical] | (1 − c_F(½))·log F ≤ 3 and c_F ≤ 1 + 3/F + 3 SE | F = 64: 0.687, 1.30; F = 256: 0.740, 1.44 | F = 64: 0.685 ± 0.020, 1.31; F = 256: 0.679 ± 0.026, 1.78 | **PASS** |
| C2: Step 3 corner floor | min (1 − ρ′²)/q² ≥ 0.1 | 0.253 | 0.215 | **PASS** |

**Consequence (as registered):** both check names now read "confirmed on fresh seeds 2026-09-25".

The run was single-process, but the server was briefly oversubscribed by an unrelated job of mine (S3, many BLAS threads). That affects
wall time only, not results.
