# Result: E2, the zero-bias width law on a larger graph corpus

Pre-registration: `experiments/PREREG_e2_corpus.md` (commit b7c9af6, approved by the author before any run). Runner:
`experiments/e2_corpus.py`. The run finished on 2026-09-25: 92 graphs × 5 widths × 64 fields on server CPUs, no GPUs. The analysis
is `theory_out/e2_corpus_analysis.json`.

## Registered verdict: INCONCLUSIVE

**H1**, the slope of log Δ× on log F over F = 16–256, family mean, with a field-bootstrap 95% CI. A family passes if the slope is in
[−0.8, −0.4] and the CI lies inside (−1, 0).

| family | graphs | slope [95% CI] | H1 |
|---|---|---|---|
| legacy (n = 8–97) | 40 | −0.485 [−0.505, −0.478] | pass |
| er6 | 3 | −0.538 [−0.584, −0.483] | pass |
| sbm2 | 3 | −0.586 [−0.636, −0.552] | pass |
| ws4 | 3 | −0.397 [−0.432, −0.372] | FAIL (point just above −0.4) |
| geo | 3 | −0.340 [−0.385, −0.296] | FAIL |
| ba3 | 3 | −0.157 [−0.299, −0.083] | FAIL |
| plc | 3 | −0.149 [−0.295, −0.050] | FAIL |
| ba2 | 3 | +0.002 [−0.234, +0.014] | FAIL (CI contains 0) |

**H2**, the between-graph SD of s× against F over the 61 non-bipartite graphs, requiring a slope CI below 0: the slope is
**+0.373** [+0.169, +0.498]. **FAIL**: the spread in s grows with width.

**REFUTED** needs a family CI lying entirely outside (−1, 0). None does; ba2's CI contains 0 but does not exclude the interval. The
verdict is therefore **INCONCLUSIVE**, and per the registration the n ≤ 97 limitation stays and the result is reported as registered.

## What the failures are (read off the stored fields; not part of the registered analysis)

- **Hub-dominated families** (BA m = 2 and 3, power-law cluster; max degree 6–15× the mean): Δ× ≈ 0.33–0.37, flat from F = 16 to
  128. At F = 256 it lands near the grid edge (s ≈ 3.2 against a grid ending at 3.5), and four of these graphs jump to about 0.13–0.17
  there, which looks like an edge artefact.
- **ER, SBM, WS, geometric** (max degree ≤ 2.2× the mean): Δ× falls from about 0.45–0.60 to 0.09–0.18.
- **Post hoc split by hubness** (dmax/dmean < 3 vs ≥ 3; `experiments/e2_posthoc.py split`):
  - the 45 low-hub graphs have Δ× 0.474 → 0.128, slope **−0.477**;
  - the 16 hub graphs have slope −0.27;
  - the between-graph SD of s× is flat among the low-hub graphs (slope −0.06) and grows among the hub graphs.

  So the F^{−1/2} law holds on the low-hub graphs up to n = 500. "Graphs matter less at large width" (H2) is not supported in
  either group.

## Depth diagnostic (post hoc; `experiments/e2_posthoc.py depth` and `depth6400`)

Two hub graphs (ba2-n256, plc-n256) and an ER control (er6-n256), 32 fields per cell, s-grid extended to [0, 6]. The table gives
Δ× = s×√(3/F) with a 95% field-bootstrap CI.

| graph | L | F = 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| ba2-n256 | 400 | 0.337 | 0.331 | 0.354 | 0.341 [0.07, 0.36] |
| ba2-n256 | 1600 | 0.331 | 0.339 | 0.300 | 0.159 [0.15, 0.20] |
| ba2-n256 | 6400 | – | – | 0.288 [0.28, 0.30] | 0.169 [0.15, 0.18] |
| plc-n256 | 400 | 0.344 | 0.339 | 0.342 | 0.323 [0.05, 0.34] |
| plc-n256 | 1600 | 0.338 | 0.329 | 0.303 | 0.161 [0.13, 0.20] |
| plc-n256 | 6400 | – | – | 0.273 [0.26, 0.28] | 0.159 [0.14, 0.17] |
| er6-n256 | 400 | 0.428 | 0.273 | 0.189 | 0.142 |
| er6-n256 | 1600 | 0.407 | 0.295 | 0.192 | 0.120 |
| er6-n256 | 6400 | – | – | 0.191 [0.18, 0.20] | 0.119 [0.11, 0.13] |

**Reading.**
- The registered L = 400 was too short for hub graphs at F ≥ 128. Their flat Δ× ≈ 0.34 there was largely a depth artefact.
- The values are depth-converged by L = 1600, since 1600 and 6400 agree.
- At convergence the hub graphs still sit about 1.4× above the ER control, with disjoint CIs: 0.16–0.17 against 0.12 at F = 256, and
  0.27–0.29 against 0.19 at F = 128.
- So a large-width difference persists on hub-dominated graphs, measured on one graph per family. Whether it closes at larger F is
  untested.
- On hub graphs the displacement is flat up to F ≈ 64 and then falls. The implied slope between F = 128 and 256 is about −0.8.

## What changed in the paper

- **Table 2:** row 13 added (inconclusive‡), and the counts updated to thirteen predictions, five inconclusive.
- **App J:** an E2 paragraph with the registered numbers and both post hoc diagnostics.
- **Introduction:** "at large width we find no difference that survives an audit of our estimator" now ends "…, except on hub-dominated
  graphs (Appendix J)".
- **Limitations:** now reads "graphs are small (n ≤ 97; a registered test to n = 500 was inconclusive)". As registered, n ≤ 97 stays.

