# Result: E4b, the hub-graph residual at F = 512 with deeper runs

Pre-registration: `experiments/PREREG_e4b_hub_residual.md` (approved by the author, committed 6425b30 before the run). The runner is
checksum-identical on the server (3881df70…). Run 2026-09-25 23:28 → 2026-09-26 05:25: 52 cells (24 new graph instances × F ∈ {256, 512}
at L = 3200, plus 4 depth cells at L = 6400, F = 512), 32 fields each, CPU with one thread per process. Analysis:
`theory_out/e4b_hub_analysis.json`, `theory_out/e4b_analysis.txt`.

## Registered verdict: **DEPTH-LIMITED; F = 512 conclusions withdrawn**

The depth rule (L = 6400 within 10% of L = 3200 at F = 512, on all four families) **fails on two of the four**:

| Spot graph (n = 256, seed 21) | Δ× at L = 3200 | Δ× at L = 6400 | Change |
|---|---|---|---|
| BA m = 2 | 0.1123 | 0.0954 | −15% |
| BA m = 3 | 0.1047 | 0.1073 | +2% |
| power-law cluster | 0.1044 | 0.0997 | −4% |
| ER (control) | 0.0968 | 0.0824 | **−15%** |

So R(512) = 1.087 [0.969, 1.256] and H3's R(512) − R(256) = CI [−0.41, −0.04] are both **withdrawn**, as registered.

## What stands

- **F = 256 replication** (secondary, registered): **R(256) = 1.349 [1.227, 1.458]**, and the CI excludes 1. These are new instances
  (generator seeds 21–23; E4 used 11–13) at twice E4's depth. The hub residual at F = 256 is **replicated** (E4: 1.25 [1.05, 1.35]).
- **Predictors at F = 256** (reported, not verdict): Spearman correlation with excess is r₆ +0.82, d_max/d_mean +0.89, π₄ +0.66, gap +0.16.
  As the registration warned, in this corpus r₆, π₄ and d_max/d_mean all separate the arms, so these cannot single out one graph
  factor.

## Post hoc (not part of the verdict)

- The ER control's F = 512 displacement is still falling when depth doubles, as in E4 (E4: L = 1600 → 3200 moved 17%; E4b: L = 3200 →
  6400 moved 15%). At F = 512 the ER field converges more slowly than the hub fields, and L = 6400 may still not be enough.
- Among the four spot graphs alone at L = 6400, the hub/ER ratio is 0.1008/0.0824 = 1.22. That is one control and three hub graphs, with
  no interval; it is not evidence either way.
- A converged F = 512 point would need L ≥ 12800 for the controls. That is about 2300 core-hours for the full design at L = 6400, and more
  at 12800. Not proposed.

## Paper (the registered consequence for DEPTH-LIMITED)

- **Main text wording unchanged.** "Displaced 1.2–1.4× as much as ER from F = 64 to 256, the largest width at which that test resolves";
  E4b's 1.35 at F = 256 lies inside that range.
- **App. J:** a paragraph reporting E4b, including the replication.
