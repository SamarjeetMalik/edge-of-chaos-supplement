# Provenance classes of the registered predictions

`PREREG_INDEX.md` says what the records of each protocol can and cannot show (digests, commit times, gaps, flags). This file does something
different: it sorts the paper's twenty-two registered predictions (Table 4 of `SUPPLEMENT.pdf`, Table 5 of the camera-ready, "All twenty-two predictions registered before
measuring") by **where the prediction came from**, using the protocol's own text and the index's flags. It adds no new evidence about dates.

## The four classes

| Class | Meaning |
|---|---|
| **A. Prospective, from the theory** | The protocol was written down before its runs, and its text does not say that the design was chosen after a related result had been seen. |
| **B. Informed by a result seen earlier** | The protocol's own text says its design, its depth, its width or its direction was chosen after a related result of ours had been seen (index flag P), or it is explicitly a follow-up that repairs or extends an earlier test of ours. The prediction was still written down before this protocol's own runs. |
| **C. Discussion period** | Registered or completed after the reviews of 7 November 2026. |
| **D. Exploratory or post hoc** | Not registered. Reported in the paper as post hoc, or as a diagnostic. These are not among the twenty-two. |

A prediction can belong to two classes (for example B and C). Class A does **not** mean independently dated: for the eight protocol files of the
September batch the index flag S applies (the history cannot show that the protocol came first), and no protocol was time-stamped by a third
party when it was written. Whatever the class, the outcome is in Table 4 of `SUPPLEMENT.pdf`, including the falsified, void and inconclusive ones.

## The twenty-two predictions, by row of Table 4 of `SUPPLEMENT.pdf`

The mapping of rows to protocols is our reading of each protocol's header and of the paper's table; it was not generated. Where no protocol file
exists in the supplement, the row says so.

| # | Camera-ready row | Prediction (Table 4) | Outcome | Protocol (file or script header) | Class | Note |
|---|---|---|---|---|---|---|
| 1 | S1 | Simple root at sigma_b > 0 gives F^-1 | confirmed | no protocol file in the supplement (`experiments/bias_scaling.py`) | A | The claim that it was registered before the run rests on the submitted paper; the later audit `e2_step7_bias_softsign.py` and E-g pooled it with the verdict unchanged. |
| 2 | S2 | kappa_1 = pi/32 makes softsign 1.84x tanh | confirmed | no protocol file in the supplement (`experiments/softsign_prefactor.py`) | A | Same remark as row 1. |
| 3 | S3 | Layer law on irregular graphs | confirmed | `PREREG_e3b_layer.md` | B | Written after the post hoc result of E3 (which was inconclusive as registered); flag P. |
| 4 | S4 | F^-1/2 law on 61 graphs to n = 500 | inconclusive | `PREREG_e2_corpus.md` | A | Flags D (a draft preceded it). |
| 5 | S5 | Hub/ER gap closes by F = 512 | inconclusive | `PREREG_e4b_hub_residual.md` | B | Follow-up of E4, whose F = 512 conclusions were withdrawn because the controls had not converged. |
| 6 | S6 | Size: at F = 64, n >= 48 matches the pooled corpus | void | `PREREG_eb_large_graphs.md` | A | No pooled corpus at F = 64 existed. |
| 7 | S7 | n in [100, 200] stays in the band at F = 64 | confirmed | `PREREG_eb_large_graphs.md` | A | |
| 8 | S8 | Stars and wheels lose the crossing, other families keep it | falsified | `PREREG_eb_large_graphs.md` | A | |
| 9 | B1-B3 | Bipartite crossing: classes separate; equals the chain; survives irregularity | inconclusive | v1 primary and v1 follow-up (script headers `bipartite_test.py`, `bipartite_followup.py`), `PREREG_bipartite_v2.md`, `_v3.md`, `_irregular.md`; pooled by `PREREG_ef_bipartite_audit.md` and `PREREG_eh_audit.md` | A and B | The v1 follow-up is flag P (written after the primary test's falsified clause had fired); v2 and v3 repair the control power of v1. The verdict was changed by the pre-registered audit. |
| 10 | B4 | (i) at F = 1024, L = 640 | falsified | `experiments/bipartite_test.py` (script header) | A | |
| 11 | B5 | Bipartite branch removes the 1/F cost (field) | confirmed | `PREREG_e1_bipartite_field.md` | B | The file says "The design is motivated by post hoc results"; flag P and D. |
| 12 | B6 | Bipartite branch is a distinct rate | refuted twice | `PREREG_bipartite_rate.md`, `_v2.md`, `_v3.md`; pooled by `PREREG_eh_audit.md` (amendment 2, arm F) | A and B | v3 says it was chosen after seeing the direction of v2 (flag P); the re-run was added after the results of arms A to E of the audit. |
| 13 | T1 | Near inputs merge below C_q, separate above (MLP) | confirmed | `PREREG_sg_merge.md` | A | Registered after the E-g audit, which changed one justification; flags D, A, G (33 min between registration and first result). Four first runs with a code bug were discarded unanalysed; the records cannot show that they started after the registration. |
| 14 | T2 | The same on a regular and four irregular graphs | confirmed | `PREREG_sg_merge_graphs.md` | B and C | Registered 12 Nov 2026 during the discussion period, after a reviewer's question. The file says what had been seen: the crossings of these graphs at L = 160 from the width study. |
| 15 | T3 | Training cost at C_lin grows with L/F | void | `PREREG_e1_depth.md`, `PREREG_e1_depth_amendment1.md` | A | Amendment 1 corrects the calibration gate before any outcome run. |
| 16 | T4 | C_q's gradient spread slows SGD, not per-layer SGD | inconclusive | `PREREG_se_training.md` | B | Stage 1 direction fixed in Amendment 1 after the Stage 0 gate and before any Stage 1 run; it follows E1, which was void. Flags D, A, L, G. |
| 17 | T5 | Trainability collapses at C_q (L = 4F) | inconclusive | `PREREG_se2_sweep.md` | B | Depth 4F was chosen because S-e (post hoc) showed the effect there; flag P. |
| 18 | T6 | Reservoirs track the log-gain | inconclusive | `PREREG_s2p_loggain.md` | A | Motivated by the Stage A pilot, which is exploratory (class D); the file states its design before the run. Flag D. |
| 19 | R1 | ReLU shift at held-out F | inconclusive | `PREREG_relu_confirm.md` | A | |
| 20 | R2 | ReLU powered rerun, F = 1024 | confirmed | `PREREG_relu_power.md` | B | "This follow-up is registered after seeing that result"; flag P. |
| 21 | not listed | Backward signal switches at C_q, not at C_lin (a twenty-third prediction, added after Table 4) | supported | `PREREG_sh_backward.md` | B and C | Registered 13/14 Nov 2026 during the discussion period, after the reviews. Its digest was time-stamped by two RFC 3161 authorities and OpenTimestamps **before** the first run, the first time this was done for a protocol; the file discloses what had been seen (the forward results; one timing draw at F = 32). The first version carried a wrong time of day and was corrected and re-stamped before any run. |

Table 4 of `SUPPLEMENT.pdf` has twenty rows; row 9 holds three predictions, (i), (ii) and (iii), which makes twenty-two; row 21 is a twenty-third prediction, registered after Table 4 was fixed. The table above follows Table 4's rows, and
rows 7 and 8 continue row 6 in Table 4 (they are separate predictions with their own outcomes). If your reading of a mapping differs from the one
here, the protocol file is the authority, not this table.

## Protocols that are not among the twenty-two

These are registered, shipped and indexed, but are tests, audits or checks that Table 4 does not count as a prediction row: the spread test
and its amendment, the identifiability test and its two amendments, the initialization test (all of the September batch, flag S), the scale run and
its amendment (flag N: the reduced run was completed on 9 Nov 2026, during the discussion period, and is class C in its completion), E1b,
E2-box, T3, E-c (ReLU as an exact control), S1 Stage A', the three estimator audits E-f, E-g and E-h, the proof checks of
`theory/PREREG_confirm_checks.md`, and the E-a and E-d scripts registered in their headers.

## Class D: not registered, reported as post hoc or as diagnostics

- the larger post hoc run of the independent reimplementation (384 groups, L = 60,000);
- the finer monotonicity grid for the zero (`theory/monotone_grid.py`) and the small-width scan (`theory/small_width_scan.py`), both written during the discussion period and not predictions;
- the Stage A pilots (S-e pilot, S1 Stage A, S2 Stage A), which motivated several class A and B protocols above;
- the width-exponent sensitivity to the range of widths, reported in `WIDTH_SENSITIVITY.md` (post hoc);
- every statement of the paper marked post hoc in the appendix, for example the re-regression on the 45 converged crossings.

## What this file does not claim

- It does not date any registration earlier than the records do. See `PREREG_INDEX.md` and `TIMESTAMPS/README.md`.
- It does not call a class A prediction independent of what the authors had seen elsewhere. It only records that the protocol's own text does not say so.
- Classes A and B were assigned by us, from the protocols' own sentences. A reader who disagrees should read the protocol's "Why" section.
