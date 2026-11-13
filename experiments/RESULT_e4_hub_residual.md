# Result: E4, the hub-graph residual at larger width

Pre-registration: `experiments/PREREG_e4_hub_residual.md` (commit c9d9b43; approved by the author before the run; checksum-identical runner).
Run on 2026-09-25, 15:49–19:20 server time: 100 cells (18 hub graphs and 6 ER controls × F ∈ {64, 128, 256, 512} at L = 1600, plus four
depth spot checks at L = 3200, F = 512), 32 fields each, CPU. Analysis: `theory_out/e4_hub_analysis.json`, `theory_out/e4_analysis.txt`.

## Registered verdict: **INCONCLUSIVE, depth-limited; F = 512 conclusions withdrawn**

R(F) = mean Δ× (hub) / mean Δ× (ER), with a 95% CI from a bootstrap over graphs and fields:

| F | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| R(F) | 1.197 [1.146, 1.248] | 1.393 [1.290, 1.514] | 1.246 [1.052, 1.352] | 0.994 [0.906, 1.212] **(withdrawn)** |

- **H1 / H2 (at F = 512):** neither holds as computed. The CI is neither inside [0.9, 1.1] nor above 1.2.
- **H3 (trend):** R(512) − R(128) had CI [−0.54, −0.14], but it uses F = 512 and is **withdrawn** too.
- **Depth validity fails.** At F = 512 the L = 3200 spot values differ from L = 1600 by more than 10% on one ER control (0.094 → 0.078,
  17%), and by 10% on BA m = 3. The hub spot values are stable (≤ 2% for BA m = 2 and PLC). So L = 1600 had not converged **for the ER
  controls** at F = 512. Their displacement was overestimated, which biases R(512) **down**: with the L = 3200 control, R(512) would be
  about 1.18. Per the registration, all F = 512 conclusions are withdrawn.

## What stands (F ≤ 256)
- Hub-dominated graphs are displaced **1.2–1.4×** as much as ER controls at F = 64–256. At F = 256 the CI excludes 1: [1.05, 1.35].
  This confirms E2's post hoc finding on 18 hub graphs (3 families × 2 sizes × 3 generator seeds), not just one graph per family.
- **Predictors** (registered as reported, not verdict): the Spearman correlation of each graph's excess with r₆ = π₆/π₄² is +0.46 at
  F = 256, which is the **registered positive direction**. With d_max/d_mean it is +0.58; with π₄, +0.32; with the gap, +0.21.

## Paper (the registered consequence for "INCONCLUSIVE, H3 not established")
- **Introduction:** "except on hub-dominated graphs" becomes "except on hub-dominated graphs, which are displaced more at the widths
  tested (App. J)". No claim about large F.
- **Table 2:** a row. **App. J:** a paragraph.

## If this is pursued further (not planned)
A converged F = 512 point needs L ≥ 3200 for the ER controls (about 2× the cost of this run). The E3b result (graph structure drops out
in the boundary layer) and the registered r₆ direction both suggest the window-scale residual is a next-order effect. Whether it
closes at large F remains open.
