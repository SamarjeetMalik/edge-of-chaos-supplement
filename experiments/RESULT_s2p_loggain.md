# Result: S2′, reservoir accuracy and the total log-gain

Pre-registration: `experiments/PREREG_s2p_loggain.md` (commit 671a818; approved by the author before the run; checksum-identical runner).
Run on 2026-09-25 after E3: 288 jobs (6 TU datasets × 3 widths × 2 arms × 8 new seeds), CPU. Analysis: `theory_out/s2p_analysis.json`,
`theory_out/s2p_analysis.txt`. The first attempt at the analysis printout was cut by a dropped remote connection. It was re-run on the
server with an identical result for the rows already printed.

## Registered verdict: **INCONCLUSIVE** (H1 5/6, H1 refuted 1/6, H3 4/6)

SUPPORTED needed H1 **and** H3 on ≥ 5/6 datasets. H3 reached 4.

| dataset | ρ = R_Γ / R_Γlin [95% CI] | H1 | R_Γ / R_s | H3 | measured band edge s× (F = 16/32/64) |
|---|---|---|---|---|---|
| MUTAG | 0.924 [0.872, 0.975] | yes | 0.303 | yes | 1.02 / 0.23 / 1.07 |
| PTC_MR | 0.904 [0.884, 0.995] | yes | 0.958 | **no** | 1.02 / 0.96 / 1.04 |
| PROTEINS | 0.794 [0.752, 0.843] | yes | 0.544 | yes | 1.17 / 1.39 / 1.40 |
| NCI1 | 0.862 [0.753, 0.968] | yes | 0.280 | yes | 1.01 / 0.98 / 1.11 |
| IMDB-BINARY | 0.720 [0.667, 0.794] | yes | 0.368 | yes | 1.39 / 1.43 / 1.48 |
| IMDB-MULTI | 1.050 [1.030, 1.059] | **refuted** | 0.864 | no | 1.43 / 1.38 / 1.36 |

**What holds:**
- **H1, collapse on the measured log-gain,** holds on 5/6 datasets. On five datasets, accuracy is better explained by the reservoir's
  measured nonlinear log-gain than by the linear-theory log-gain L·ν/2 (residual ratio 0.72–0.92), and much better than by the gain s
  alone.
- **H3, the usable band,** holds on 4/6. At L = 8F the argmax lies in the measured band [0, s×] in ≥ 99% of bootstraps at most widths,
  and accuracy beyond s× + 0.5 is 0.06–0.15 lower. That is on MUTAG, PROTEINS, NCI1 and IMDB-B.

**What fails:**
- **PTC_MR.** The drop beyond the band is only 0.010–0.026, below the registered 0.02 lower-CI floor at most widths.
- **IMDB-MULTI** (3 classes). The accuracy curve is nearly flat (drop 0.004–0.012), and the linear proxy explains it slightly better
  (ρ = 1.05). A flat curve gives the log-gain nothing to organize.
- The measured band edge s× is itself about 1.0–1.5 at every width. It is the reservoir's own crossing, and it sits where the MLP C_q
  does. MUTAG at F = 32 is an outlier (0.23).

## Paper
- A Table 2 row: S2′, inconclusive (H1 5/6, H3 4/6).
- §8 keeps "the crossing is a diagnostic".
- One sentence in App. J: on four of six datasets the measured band is the usable band of a deep random reservoir, but the registered
  bar was five.
- Significance does not move.
