# PREREG amendment 1: narrowing the scale grid

**Written 2026-09-02, before the reduced run is pushed.** `PREREG_scale.md` requires that
any narrowing be recorded here first, naming what was dropped. The predictions S1-S3 are
unchanged and are not restated; nothing about them is weakened or re-scoped by this.

## What happened

The registered grid was 84 cells. Version 2 of the `ip-scale` kernel ran for the full
hosted-notebook session and completed **4**, then hit the 12 h cap and was cancelled.

Diagnostics from that run, all healthy:

- `Q0 bit-identity vs reference: 0.000e+00 -> PASS`
- sources mounted and imported verbatim; nothing was ported
- all 14 graphs constructed as registered, n = 48-160

The failure was **cost estimation, not correctness**. The local smoke measured 38.6 s for
one cell at n=63, F=64, S=2 with 2 seed groups. Scaling by S (16x) and seed groups (4x)
predicted ~41 min per cell. The four cells that actually completed were the most expensive
corner, n in {150,160} at F=256, and took roughly 12 h each. Cost is close to linear in
both n and F, and the estimate did not carry that through to the corner the longest-first
ordering runs first.

## What is dropped, and why that is the right cut

**Dropped: F = 128 and F = 256. Kept: F = 64.**

This is the cut that costs the registration least, because F = 64 is the corner the
registration exists for:

- **S1** is a claim at F = 64 specifically.
- **S2** predicts the n in [100,200] band at F = 64.
- **S3** is about which families lose the crossing, and does not depend on width.

F = 128 and F = 256 were supporting breadth. On n >= 48 the paper already reports +10.1% at
F = 128 and +6.7% at F = 256 from `analyze_by_size.py`, so those widths are not empty;
F = 64 above n = 32 is.

Reduced grid: **14 graphs x 2 activations x F = 64 = 28 cells**, L = 160, S = 32, 8 seed
groups. Everything else is exactly as registered. **S = 32 is not reduced**, per the
original stop condition.

## The four cells already measured are kept and reported

They are at F = 256, outside the reduced grid, and they are retained rather than discarded:

| graph | n | act | crossing | displacement | groups |
|---|---:|---|---:|---:|---|
| ws-n150-k6 | 150 | tanh | 0.9867 | +13.6% | 8/8 |
| ws-n150-k6 | 150 | erf | 0.9840 | +13.3% | 8/8 |
| randtree-n160 | 160 | tanh | 0.9700 | +11.7% | 8/8 |
| randtree-n160 | 160 | erf | 0.9667 | +11.3% | 8/8 |

**Registered reading of these four, decided now, before the reduced run.** At F = 256 the
n >= 48 corpus band gives +6.7%. These two graphs at n = 150 and n = 160 give +11.3% to
+13.6%, which is **higher**, not lower. Under `PREREG_scale.md`'s outcome table that is
"S2 fails high": displacement growing with size, outside what the current theory predicts.

**This is two graphs and four cells. It is an open observation and no claim is made from
it.** It is written down here so that if the reduced run reproduces the direction it cannot
be presented as a discovery made afterwards, and if it does not reproduce, this record
stands as the thing that failed to replicate.

## Ordering change

Longest-first was correct for a grid that completes and wrong for one that is truncated: it
spent an entire session on four cells. The reduced grid runs **shortest-first**, so a second
truncation costs the expensive tail rather than everything.
