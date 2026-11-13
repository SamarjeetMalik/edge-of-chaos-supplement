# E1b out-of-sample test: FALSIFIED (2026-09-19)

Pre-registration `PREREG_e1b_oos.md`, committed with its predictions (058a8b3) before any measurement.
32 fresh seeds (100–131) per setting. Measurements: `theory_out/e1b_oos_measurements.json`.

| setting | measured | predicted | z | measured / predicted | v measured / predicted |
|---|---|---|---|---|---|
| S1 F=128 | 0.00379 ± 0.00028 | 0.00267 | +4.01 | 1.42 | 0.0200 / 0.0167 |
| S2 L/F=8 | 0.01830 ± 0.00163 | 0.01513 | +1.94 | 1.21 | 0.0911 / 0.0809 |
| S3 L/F=24 | 0.01330 ± 0.00099 | 0.01034 | +2.98 | 1.29 | 0.0687 / 0.0809 |
| S4 B=32 | 0.01232 ± 0.00104 | 0.00989 | +2.35 | 1.25 | 0.0826 / 0.0809 |
| S5 B=512 | 0.01660 ± 0.00093 | 0.01381 | +3.01 | 1.20 | 0.0825 / 0.0809 |

χ² = 43.29 on 5 informative settings, against a critical value of 11.07. Every |z| exceeding 3 would also
have failed the rule. **FALSIFIED.**

## Reading it
- **The directions hold:** the slope falls with depth ratio (S2 > S3), and the largest batch gives the largest
  slope (S5).
- **The magnitude does not:** the model underpredicts in all five settings, by 20–40%, with every miss the
  same sign.
- **The error is structural, not in the variance.** At S4 and S5 the across-input variance matches (0.0826,
  0.0825 against 0.0809), yet the slopes are 25% high. The log-normal sum of *independent* inputs is the
  wrong model. The likely missing piece is the component common to all inputs through the shared weights,
  which at F = 32 is as large as the across-input part (0.071 against 0.073). S4 (B = 32) measured above the
  in-sample B = 128 value, which the independent-sum model cannot produce.
- **The in-sample match of step 2b (0.0 / 0.0 / 1.0 SE) was partly selection.** The nonlinear correction was
  chosen after a gap was seen. This test is what exposed that.

## Consequence
The tail rate remains **open**. The paper makes no claim about it; the appendix now records the registered test
and its failure.
