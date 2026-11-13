# T3 Perron test: FALSIFIED (2026-09-23)

Pre-registration `PREREG_t3_perron.md` (ba3b312), committed before the run. 512 fresh seeds per graph, Bonferroni
99.375% CIs. Output: `theory_out/t3_perron_test.json`.

| graph | hub e² | Perron slack [CI] | status | tangent | uniform |
|---|---|---|---|---|---|
| star-n16 | 0.500 | −0.0263 [−0.0337, −0.0189] | holds | −0.082 | −0.123 |
| star-n40 | 0.500 | −0.0003 [−0.0083, +0.0076] | tight | −0.122 | −0.150 |
| doublestar-24-24 | 0.275 | −0.0084 [−0.0160, −0.0007] | holds | −0.103 | −0.136 |
| ENZYMES-g5 | 0.199 | −0.0074 [−0.0132, −0.0015] | holds | −0.024 | −0.027 |
| NCI1-g2 | 0.279 | −0.0075 [−0.0135, −0.0016] | holds | −0.022 | −0.027 |
| ba-n48-m1 | 0.400 | −0.0017 [−0.0074, +0.0039] | tight | −0.037 | −0.044 |
| randtree-n48 | 0.333 | −0.0026 [−0.0081, +0.0028] | tight | −0.023 | −0.028 |
| **star-n64** | 0.500 | **+0.0252 [+0.0174, +0.0330]** | **VIOLATED** | −0.128 | −0.151 |

**FALSIFIED** on star-n64. The slack rises with star size (−0.026, −0.000, +0.025 at n = 16, 40, 64), so this is
systematic. The run printed numpy/Accelerate matmul overflow warnings; they are spurious. Across 16 seeds × 2
activations on star-n64, no χ is non-finite, and an einsum recomputation agrees to 7.6e-15.

Reading: the Perron vector puts half its mass on the hub, where φ'² is smallest; the tangent does not concentrate
there, so hub-weighting overstates the damping. The uniform and tangent-weighted forms hold with wide margins
everywhere. The tangent-weighted form remains the proof target and the sharpest form still standing.
