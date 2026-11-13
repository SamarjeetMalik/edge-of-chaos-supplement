# Pre-registration: do nearby inputs merge below the crossing on irregular graphs? (S-g on graphs)

Written 2026-11-12T13:07Z, during the discussion phase, before any registered cell was run. It was prompted by a reviewer's question:
is there a setting where the corrected boundary matters for information propagation beyond the linearized one, in
message-passing networks and not only in MLPs?

## What has been seen before writing this

- The MLP version of this test (`PREREG_sg_merge.md`, `experiments/sg_merge.py`): supported at F = 32 and 128.
- The crossings of the five graphs below at depth L = 160 from the width study (`iclr_out/scaling_graphs.jsonl`): at F = 16
  they read 26 to 33% above the linearized boundary and at F = 256 they read 3.0 to 7.4% (the MLP's exact crossing is 50.2% and 7.7%).
  So these graphs are known to sit at or below the regular-graph value at L = 160, ENZYMES-g7 well below it at F = 256.
- Of this script: only `selftest` (one node, F = 8, L = 48; equal to the MLP code to 0.0) and `smoke` (F = 8, L = 64 on
  ENZYMES-g7; it prints array shapes and finiteness, no value). No field of any registered cell has been computed or looked at.

## Design (fixed)

- Script: `experiments/sg_merge_graphs.py`, sha256 `87ad4682dd1daef07d6c456323ae81ebe1b47253009503fccd199f868fdd46e6`. It imports `experiments/sg_merge.py`
  (sha256 `905898b91fde8fe9924c653ec275836688d6abb0bee9a293dedf2c88889f8af1`) for the grid, the exact difference formula, the switch estimator and its bootstrap.
- Network: tanh message-passing network at zero bias on the graph-active ray, depth L = 16F, float64.
- Graphs: the regular control of the width study (rr4-n32) and **all four** non-bipartite irregular graphs of the eight-graph
  set of the width study: DD-g3, ENZYMES-g7, IMDB-BINARY-g5, PROTEINS-g0. No graph is left out by choice: the other four graphs
  of that set are bipartite trees, for which the theory predicts a different law and for which our crossing-location tests are
  inconclusive, so they are a different question.
- Widths: F = 32 and 128 (the widths of the MLP test). Ten cells in all, each with a linear control (activation = identity).
- Inputs: every node gets its own MNIST PCA-64 test vector; 64 input pairs per cell at 1 - cos = 1e-4 over all node features;
  16 weight draws (seeds 300 to 315); 32 grid points in s = nu sqrt(F/3) from -0.5 to 2.5, where s = 0 is the exact linearized
  boundary and s = 1 the leading-order law.
- Statistic: M(g) = median over pairs and draws of log(1 - c_L) - log(1 - c_0). Switch = first sign change of M, linear
  interpolation; 95% interval by bootstrap over the 16 draws (4000 resamples, seed 0).

## Predictions and rule

- **H1 (the corrected boundary, not the linearized one).** In every cell the pairs merge at the linearized boundary and the
  switch lies beyond it: the switch exists and its interval excludes s = 0.
- **H2 (at the regular-graph scale).** In every cell the switch is at least 0.7 of the exact crossing of the MLP and regular
  graphs at that width (1.264 at F = 32, 1.087 at F = 128, in units of s).

Per cell, in this order:
1. VOID if the linear control's median is not negative at every grid point, or fewer than 12 of 16 draws are finite.
2. FALSIFIED if there is no switch or its interval contains 0 (H1 fails).
3. SUPPORTED if the switch is at least 0.7 of the regular-graph crossing (H1 and H2 hold).
4. Otherwise DISPLACED (H1 holds, H2 does not).

Overall: VOID if any cell is void; else FALSIFIED if any cell is falsified; else SUPPORTED if all ten cells are supported;
else INCONCLUSIVE. The regular control rr4-n32 is expected to behave as the MLP did; if it does not, that is reported as a
failure of the test, not explained away.

## Reporting commitments

- The verdict, every cell's switch and interval, and the linear controls are reported in the paper whatever they are.
- Nothing is re-run with other graphs, widths, seeds, depths or thresholds to change a verdict. Any later analysis is
  labelled post hoc.
- What this test can and cannot show: the switch of M is close to the sign change of the finite-depth growth rate, so the
  test asks where that sign change sits on irregular graphs at depth 16F, not whether a sign change means what it means.
