# Result: E3b, boundary-layer universality (replication with the exact reference)

Pre-registration: `experiments/PREREG_e3b_layer.md` (commit 479138b; approved by the author before the run; checksum-identical runner).
Run on 2026-09-25 after S2′: 256 graph jobs (8 graphs × 2 widths × 32 independent seeds) plus 128 chain-reference jobs, CPU. Analysis:
`theory_out/e3b_layer_analysis.json`, `theory_out/e3b_analysis.txt`.

## Registered verdict: **SUPPORTED** (6/6 in-scope graphs equivalent at F = 256; 0 refute)

At F = 256, graph − exact chain, point value [95% CI], at x = 0.25, 0.6, 1, 2, 4:

| graph | gap | π₄ | d(2Fχ) |
|---|---|---|---|
| er6 | 0.60 | 0.031 | −0.023 [−.07,+.03], −0.043 [−.08,+.00], −0.020 [−.06,+.02], −0.030 [−.08,+.02], −0.009 [−.05,+.03] |
| ws4 | 0.89 | 0.028 | −0.029, −0.036, −0.026, −0.043, −0.021 (all CIs within [−0.08, +0.02]) |
| sbm2 | 0.63 | 0.030 | −0.013, −0.027, −0.001, −0.038, −0.008 |
| ba2 | 0.76 | 0.070 | −0.011, −0.019, −0.010, −0.020, −0.004 |
| ba3 | 0.61 | 0.066 | +0.001, −0.025, −0.015, −0.025, +0.006 |
| plc | 0.69 | 0.082 | +0.009, −0.025, −0.010, −0.025, −0.005 |

Every CI of d(2Fχ) lies inside [−0.08, +0.06], well within the ±0.1 margin, and every ρ² difference is inside ±0.05. Graphs whose π₄
differs by a factor of 3 and whose d_max/d_mean runs from 1.5 to 4.7 show the same boundary-layer statistics as the exact MLP chain.

## Reported, not in the verdict
- **F = 64:** three of the six in-scope graphs (er6, ws4, sbm2) fail the equivalence rule there. For example, er6 has d(2Fχ) = −0.073 [−0.11, −0.03] at
  x = 0.25, and ws4 has +0.05 at x = 2–4. This is consistent with O(Q²/F) corrections and slower relaxation at small F.
- **The operative scope condition is relaxation time ≪ F, not the 0.9 gap threshold** (post hoc):
  - the geometric graph (gap 0.952, excluded by the registered rule; relaxation about 4g/(1 − gap²) ≈ 43 layers) **passes at F = 256**
    (all CIs inside ±0.06) and **fails at F = 64** (d up to +0.40);
  - the star-plus-triangle probe (about 300 layers) fails at both widths (d up to +0.64).
  This is what the derivation predicts: the rank-one reduction holds once non-top modes relax within the F-layer time unit.

## Together with E3
- E3 was inconclusive, because its MLP network reference was underpowered.
- E3b, with new graphs, independent seeds and the exact reference, supports the prediction.
- E3's mechanism check (state variance ∝ 1/π₄, 0.94–1.06 for x ≤ 2) holds on the same family.

The paper may state: on irregular graphs with a spectral gap (non-top relaxation ≪ F), the boundary-layer statistics match the exact
chain, as the cubic reduction with a·π₄ predicts. **This is a measured regularity, not a theorem.**

## Note added 2026-11-11 (post hoc; no registered rule or verdict changed)
- The per-seed outputs (`theory_out/e3b_layer/`, 640 files) are now in the supplement, so `python experiments/e3b_layer.py analyze` runs.
- `analyze` used to read those files in directory order, which made the bootstrap interval ends depend on the machine. It now sorts them.
  Re-analysis gives the same verdict (6 of 6 at F = 256), the same point estimates, and interval ends within 0.004 of the ones above.
- The F = 64 statement above ("three of the six fail") is one bootstrap draw. Over 200 independent draws, er6 fails every time, ba3 and plc
  pass every time, and sbm2, ws4 and ba2 sit on the edge of the ±0.1 band: they pass in 38%, 35% and 82% of draws. Every in-scope F = 256
  cell passes in all 200 draws.
