# Index of registered protocols

This file lists every protocol in the supplement that was written down before its measurement, and says what the authors' version history can and cannot show about the order of events. It was generated when the supplement was built. Section 1 says how to read it, section 2 is the table, section 3 gives the details for each file, and section 4 lists four registrations that live in a script header.

## 1. What this index can and cannot show

- **No independent time stamps.** No protocol here was deposited with a registry or time-stamped by a third party. The column "independent evidence" is therefore "none" in every row but one, and that one is partial. All dates below are the authors' own records.
- **Commit times are self-reported.** They come from the authors' private version history, which is not shipped because its metadata identifies the authors. A commit time is set by the machine that makes the commit. Times are in UTC. The identifiers in `code font` are abbreviated commit hashes.
- **Dates inside the files** are local calendar dates typed by hand. They can differ from the UTC date of the commit by one day.
- **Digests.** Each SHA-256 is of the file as shipped here. A digest says which text is meant. It does not say when that text existed.
- **Redaction.** 13 of the 40 files (flag R) differ from the authors' working copies, for double-blind review. Names of hosts and institutions, one account name and the name of one internal note were replaced by neutral words. A file-name prefix taken from a host name was removed (the scripts were renamed the same way). In one file a platform label was replaced by `cuda`, and in one file the name of the venue of an earlier version was replaced by neutral words. Nothing else was changed, and the other files are byte-identical to the working copies.
- **What is computed and what is typed.** Digests, commit identifiers, commit times, gaps and the flags R, D, A, L and G are computed from the shipped files and the version history. Which scripts and result files belong to a protocol, the quoted dates, the labels of drafts and amendments, the flags S, P, N and C, and the notes were entered by hand.
- **"First result"** is the earliest commit that contains one of the listed result files. It bounds when the result was recorded, not when the run started. The gap is counted from the registration commit (for files with drafts, the commit labelled registered or approved).
- **Follow-ups.** Many later protocols follow up earlier ones (v2, v3, E3b, E4b, the estimator audits). They state their motivation in their own text. Flag P marks those whose own text says the design was chosen after a related result had been seen; section 3 quotes the sentence.
- **Outcomes** are not repeated here. The paper's appendix table of registered predictions gives the verdict of each test, including the falsified, void and inconclusive ones, and each `RESULT_*.md` file gives the numbers.

Flags:

- **S** The protocol and its results first appear in the version history in one batch of commits (2026-09-04, 22:00 to 22:02 UTC). The history therefore cannot show that the protocol came first. The files state dates in mid and late August; those dates are the authors' statement. Some of these files call themselves "mtime-stamped"; file modification times do not survive copying and are not offered as evidence. The authors hold working logs from those days that are consistent with the stated order, but they are held locally, are not independent, and identify the authors, so they are not offered either.
- **P** The file itself discloses that the design was chosen after a related result had been seen.
- **D** A draft of the protocol was committed before the registered text. Each revision is listed in section 3.
- **A** Amended in place. The shipped file is the final text, with the amendment marked inside it; earlier revisions are not shipped separately. Each revision is listed in section 3.
- **L** The protocol file was changed in or after the commit that first contains one of its results. Section 3 says what the change was.
- **G** Under one hour between the registration commit and the first result commit. The runs in question are short, but a short gap leaves the history little power to exclude an earlier look.
- **R** Redacted for double-blind review, as described under Redaction above. The digest is of the redacted text shipped here.
- **N** The registered run was completed during the discussion period and was not in the submitted paper.
- **C** See the note on PREREG_spread_amendment.md in section 3.

## 2. Table

| Protocol file | Date stated in the file | Registration commit (UTC, self-reported) | First result commit (UTC, self-reported) | Gap | Independent evidence | Flags |
|---|---|---|---|---|---|---|
| `experiments/PREREG_identifiability.md` | "Written 2026-08-15, W4, BEFORE any activation family is constructed or measured" | 2026-09-04 22:00 `50dc03e` | 2026-09-04 22:00 `50dc03e` | same batch | none | S R |
| `experiments/PREREG_identifiability_amendment.md` | "Written 2026-08-15, after the design stage, BEFORE any chi* is measured" | 2026-09-04 22:00 `50dc03e` | 2026-09-04 22:02 `eded2f3` | same batch | none | S R |
| `experiments/PREREG_identifiability_amendment2.md` | "Written 2026-08-15, after E10 Stage A. No chi* has been computed at any point" | 2026-09-04 22:00 `50dc03e` | 2026-09-04 22:00 `50dc03e` | same batch | none | S R |
| `experiments/PREREG_init.md` | "Written 2026-08-15, W7, BEFORE any arm comparison is run" | 2026-09-04 22:00 `50dc03e` | 2026-09-04 22:00 `50dc03e` | same batch | none | S R |
| `experiments/PREREG_scale.md` | "Written 2026-08-31, before the run is pushed and before any of its numbers exist" | 2026-09-04 22:00 `50dc03e` | run of 2026-11-09; output not committed when this index was built | n/a | partial, see section 3 | S N R |
| `experiments/PREREG_scale_amendment.md` | "Written 2026-09-02, before the reduced run is pushed" | 2026-09-04 22:00 `50dc03e` | run of 2026-11-09; output not committed when this index was built | n/a | none | S N R |
| `experiments/PREREG_spread.md` | "Written 2026-08-15, W3, BEFORE any fit is run" | 2026-09-04 22:00 `50dc03e` | 2026-09-04 22:01 `cfd480e` | same batch | none | S R |
| `experiments/PREREG_spread_amendment.md` | "Written 2026-08-15, after E8 corpus staging, BEFORE any fit of r against crossings" | 2026-09-04 22:00 `50dc03e` | 2026-09-04 22:01 `cfd480e` | same batch | none | S C |
| `experiments/PREREG_bipartite_v2.md` | no date; "Committed before any v2 run" | 2026-09-14 21:11 `93ab4c4` | 2026-09-16 08:23 `3bf5ec3` | 35 h 11 min | none | A |
| `experiments/PREREG_bipartite_v3.md` | no date; "Committed before any v3 run" | 2026-09-16 11:17 `0bb2aee` | 2026-09-16 13:41 `f64ed3d` | 2 h 23 min | none | A R |
| `experiments/PREREG_bipartite_irregular.md` | no date; "Committed before any run" | 2026-09-16 13:03 `a70fb24` | 2026-09-16 13:41 `f64ed3d` | 37 min | none | G R |
| `experiments/PREREG_bipartite_rate.md` | no date; "Committed before any run" | 2026-09-16 15:04 `3f5913f` | 2026-09-16 19:06 `c502d66` | 4 h 01 min | none | - |
| `experiments/PREREG_bipartite_rate_v2.md` | no date; "Committed before any v2 run" | 2026-09-17 12:07 `d27bc75` | 2026-09-17 14:42 `210daf7` | 2 h 35 min | none | R |
| `experiments/PREREG_bipartite_rate_v3.md` | no date; "Committed before the run" | 2026-09-17 14:50 `4d3548e` | 2026-09-17 18:32 `1be05b1` | 3 h 41 min | none | P |
| `experiments/PREREG_e1_depth.md` | "Written and committed 2026-09-18" | 2026-09-18 13:04 `6d97b08` | 2026-09-18 18:29 `9542802` | 5 h 25 min | none | - |
| `experiments/PREREG_e1_depth_amendment1.md` | 2026-09-18 (title) | 2026-09-18 14:18 `4684622` | 2026-09-18 18:29 `9542802` | 4 h 10 min | none | - |
| `experiments/PREREG_e1b_oos.md` | 2026-09-19 (title) | 2026-09-18 20:32 `058a8b3` | 2026-09-18 20:46 `eccdda6` | 13 min | none | G |
| `experiments/PREREG_t3_perron.md` | 2026-09-23 (title) | 2026-09-23 08:16 `ba3b312` | 2026-09-23 08:18 `ae66ce7` | 2 min | none | G |
| `experiments/PREREG_e2_boxcount.md` | 2026-09-23 (title) | 2026-09-23 08:51 `31ead6a` | 2026-09-23 09:26 `17ac057` | 34 min | none | G |
| `experiments/PREREG_ef_bipartite_audit.md` | "Written 2026-09-23" | 2026-09-23 14:27 `d44b928` | 2026-09-23 16:17 `bdc190d` | 1 h 49 min | none | - |
| `experiments/PREREG_eg_width_audit.md` | "Written 2026-09-23" | 2026-09-23 18:19 `1ba0b23` | 2026-09-23 19:04 `d5518ab` | 44 min | none | G R |
| `experiments/PREREG_sg_merge.md` | "REGISTERED 2026-09-24 ... Drafted 2026-09-23" | 2026-09-23 19:05 `c567109` | 2026-09-23 19:39 `41bef39` | 33 min | none | D A G |
| `experiments/PREREG_eh_audit.md` | "Written 2026-09-24" | 2026-09-23 20:12 `c3cd8fd` | 2026-09-23 23:35 `cbfd322` | 3 h 23 min | none | A L R |
| `experiments/PREREG_ec_relu.md` | 2026-09-24 | 2026-09-23 20:25 `1e79736` | 2026-09-23 23:35 `cbfd322` | 3 h 09 min | none | - |
| `experiments/PREREG_eb_large_graphs.md` | 2026-09-24 | 2026-09-23 21:07 `d73e0ae` | 2026-09-23 23:35 `cbfd322` | 2 h 27 min | none | - |
| `experiments/PREREG_se_training.md` | "REGISTERED 2026-09-24 (Stage 0 gate and Stage 1 design)" | 2026-09-24 00:45 `fa6f896` | 2026-09-24 01:31 `2e8fc19` | 46 min | none | D A L G |
| `experiments/PREREG_se2_sweep.md` | 2026-09-24 | 2026-09-24 07:52 `d5cf7f4` | 2026-09-24 13:11 `31ea4da` | 5 h 18 min | none | P |
| `experiments/PREREG_e1_bipartite_field.md` | "Approved by the author on 2026-09-24" | 2026-09-24 14:10 `3ebdff3` | 2026-09-24 17:23 `b69050f` | 3 h 12 min | none | P D |
| `experiments/PREREG_s1_stageAprime.md` | "author-approved 2026-09-24" | 2026-09-24 14:12 `35c3a2b` | 2026-09-24 20:19 `4f03a4e` | 6 h 06 min | none | - |
| `experiments/PREREG_e2_corpus.md` | "Approved by the author on 2026-09-25" | 2026-09-24 23:43 `b7c9af6` | 2026-09-25 01:26 `40aee90` | 1 h 43 min | none | D |
| `experiments/PREREG_e3_layer_universality.md` | "APPROVED by the author on 2026-09-25" | 2026-09-25 08:24 `c9d9b43` | 2026-09-25 08:40 `4d58851` | 15 min | none | D G |
| `experiments/PREREG_e4_hub_residual.md` | "APPROVED by the author on 2026-09-25" | 2026-09-25 08:24 `c9d9b43` | 2026-09-25 13:53 `de84d86` | 5 h 29 min | none | D |
| `experiments/PREREG_s2p_loggain.md` | "APPROVED by the author on 2026-09-25" | 2026-09-25 08:32 `671a818` | 2026-09-25 10:19 `044c0f4` | 1 h 47 min | none | D |
| `experiments/PREREG_e3b_layer.md` | "APPROVED by the author on 2026-09-25" | 2026-09-25 08:45 `479138b` | 2026-09-25 10:19 `044c0f4` | 1 h 34 min | none | P D |
| `theory/PREREG_confirm_checks.md` | "Approved by the author 2026-09-25" | 2026-09-25 17:34 `c319da6` | 2026-09-25 17:46 `36e11dd` | 12 min | none | G |
| `experiments/PREREG_e4b_hub_residual.md` | "APPROVED by the author on 2026-09-25" | 2026-09-25 17:57 `6425b30` | 2026-09-25 23:57 `276a814` | 5 h 59 min | none | D |
| `experiments/PREREG_relu_confirm.md` | "APPROVED by the author on 2026-09-26" | 2026-09-26 08:23 `b4d2f80` | 2026-09-26 08:32 `54afd0f` | 9 min | none | G |
| `experiments/PREREG_relu_power.md` | "APPROVED by the author on 2026-09-26" | 2026-09-26 08:35 `0b96be1` | 2026-09-26 09:00 `1c425db` | 25 min | none | P G |
| `experiments/PREREG_sg_merge_graphs.md` | "Written 2026-11-12T13:07Z, during the discussion phase, before any registered cell was run" | 2026-11-12 13:07 `361fb2e` | not committed when this index was built | n/a | none | P |
| `experiments/PREREG_sh_backward.md` | "Written on 2026-11-13 (evening UTC, 2026-11-14 in the authors time zone), during the discussion phase, before any registered cell was run." | 2026-11-13 19:29 `2a62eac` | 2026-11-13 19:39 `e109b25` | 9 min | none | P A G N R |

## 3. Details per file

### `experiments/PREREG_identifiability.md`

- SHA-256 of the shipped file (redacted text): `119b70c0fe6d64980385e77aee2159a6d6c2e338aed9c492c28f63d282c2da84`
- Date stated in the file: "Written 2026-08-15, W4, BEFORE any activation family is constructed or measured"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/identifiability.py`, `experiments/e10_identifiability.py`, `experiments/redesign_f6.py`
- Results, by the commit that first contains them:
  - 2026-09-04 22:00 UTC, `50dc03e`: `experiments/RESULT_identifiability.md`
  - 2026-09-04 22:02 UTC, `eded2f3`: `w4_out/identifiability_design.json`, `w4_out/identifiability_reach.json`, `w4_out/family_f6.json`, `w4_out/screen_f6.json`
- Note: Protocol and results first enter the version history in one batch (flag S); the history cannot show which was written first.

### `experiments/PREREG_identifiability_amendment.md`

- SHA-256 of the shipped file (redacted text): `06b56f98836bfa6e0557146d7eec65fec2a30501eb0307d04eafb2ca130aea03`
- Date stated in the file: "Written 2026-08-15, after the design stage, BEFORE any chi* is measured"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/identifiability.py`
- Results, by the commit that first contains them:
  - 2026-09-04 22:02 UTC, `eded2f3`: `w4_out/identifiability_reach.json`
- Note: Amends PREREG_identifiability.md. Protocol and results first enter the version history in one batch (flag S); the history cannot show which was written first.

### `experiments/PREREG_identifiability_amendment2.md`

- SHA-256 of the shipped file (redacted text): `215a6602f554c42f56870da035c45e5d07849b5abbd85282a664ff1b36dde20e`
- Date stated in the file: "Written 2026-08-15, after E10 Stage A. No chi* has been computed at any point"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/e10_identifiability.py`, `experiments/redesign_f6.py`
- Results, by the commit that first contains them:
  - 2026-09-04 22:00 UTC, `50dc03e`: `experiments/RESULT_identifiability.md`
- Note: Amends PREREG_identifiability.md. Protocol and results first enter the version history in one batch (flag S); the history cannot show which was written first.

### `experiments/PREREG_init.md`

- SHA-256 of the shipped file (redacted text): `ec887529c2429b0ad93ddb2610868bf3d7c3fa25c1d195d2eb9e70d47882e4b3`
- Date stated in the file: "Written 2026-08-15, W7, BEFORE any arm comparison is run"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/e11_init.py`
- Results, by the commit that first contains them:
  - 2026-09-04 22:00 UTC, `50dc03e`: `experiments/RESULT_init.md`
  - 2026-09-04 22:02 UTC, `eded2f3`: `e11_merge/e11_out.jsonl`, `e11_merge/e11_out_epping.jsonl`, `e11_merge/e11_out_s2.jsonl`
- Note: The protocol says its runner was still "to be written". RESULT_init.md records that an earlier probe predates the fourth arm and a correction to the runner, and is superseded by the reported grid. Protocol and results first enter the version history in one batch (flag S); the history cannot show which was written first.

### `experiments/PREREG_scale.md`

- SHA-256 of the shipped file (redacted text): `fdf84a3f2ec7be59a21440431e0a0edadf78493621df8ffd23a7e851720d3597`
- Date stated in the file: "Written 2026-08-31, before the run is pushed and before any of its numbers exist"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/scale_run.py`
- Results, by the commit that first contains them:
  - not committed when this index was built: `iclr_out/scale_run/cells.jsonl`
- Note: Flag S applies here to the first hosted session, which finished 4 of 84 cells in its time limit (reported in the amendment) and predates the first commit of this file. The reduced grid of the amendment was first run to completion on 2026-11-09, during the discussion period; the submitted paper did not report it. There is no RESULT file: the outcome is in the paper's appendix. Partial independent evidence: the hosted notebook service keeps a version history of the hosted runs. It dates those runs, not this protocol text, and it is not included because it identifies the account. experiments/scale_run.py is the registered runner with neutral paths; it was checked against the script that produced cells.jsonl by comparing the code and by a start-up test (import, the Q0 gate and the graph selection), not by a second full run.

### `experiments/PREREG_scale_amendment.md`

- SHA-256 of the shipped file (redacted text): `d0231cf9be364c6d030b67deeea17425a2fa191f8b97c984f763c417b4b08dd2`
- Date stated in the file: "Written 2026-09-02, before the reduced run is pushed"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/scale_run.py`
- Results, by the commit that first contains them:
  - not committed when this index was built: `iclr_out/scale_run/cells.jsonl`
- Note: Reduces the grid from 84 to 28 cells and reports the 4 cells of the first session, which predates the first commit of this file (flag S). The reduced run itself was completed on 2026-11-09. See PREREG_scale.md.

### `experiments/PREREG_spread.md`

- SHA-256 of the shipped file (redacted text): `6c7657f74127b5aa3df7ef8d81f45387c7c3192160a2f4c3a6e03dff3f929877`
- Date stated in the file: "Written 2026-08-15, W3, BEFORE any fit is run"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `theory/kronecker_spread.py`
- Results, by the commit that first contains them:
  - 2026-09-04 22:01 UTC, `cfd480e`: `theory/RESULT_spread.md`
- Note: Pilot regression on 17 graphs, which the protocol itself calls non-decisive. Protocol and results first enter the version history in one batch (flag S); the history cannot show which was written first.

### `experiments/PREREG_spread_amendment.md`

- SHA-256 of the shipped file: `d2ada9c67a93ac3a42283c57bccb90e5623fcaa2e34c4b510355f8d879804089`
- Date stated in the file: "Written 2026-08-15, after E8 corpus staging, BEFORE any fit of r against crossings"
- Commits that touched the file:
  - 2026-09-04 22:00 UTC, `50dc03e`: registered
- Scripts: `experiments/e8_corpus.py`, `experiments/e8_spread.py`
- Results, by the commit that first contains them:
  - 2026-09-04 22:01 UTC, `cfd480e`: `theory/RESULT_spread_E8.md`
  - 2026-09-04 22:02 UTC, `eded2f3`: `e8_out/e8_spread.json`, `e8_out/e8_corpus.json`
- Note: Flag C: the amended predictor r equals pi times mu_max, and both factors were already in the pilot table of RESULT_spread.md when the amendment was written. Its relation to the pilot crossings could therefore have been computed by hand beforehand; the amendment is not blind to the 17 pilot graphs. Protocol and results first enter the version history in one batch (flag S); the history cannot show which was written first.

### `experiments/PREREG_bipartite_v2.md`

- SHA-256 of the shipped file: `10b6c30dac55581b6a38900f67c6dcbad604f13d9f735f638f2bfacef1f97605`
- Date stated in the file: no date; "Committed before any v2 run"
- Commits that touched the file:
  - 2026-09-14 21:11 UTC, `93ab4c4`: registered
  - 2026-09-14 22:24 UTC, `d99db12`: amendment (in the file: corrects a transcription error, before launch)
- Scripts: `experiments/bipartite_v2.py`
- Results, by the commit that first contains them:
  - 2026-09-16 08:23 UTC, `3bf5ec3`: `iclr_out/bipartite_followup_v2.jsonl`, `iclr_out/bipartite_v2_verdict.json`

### `experiments/PREREG_bipartite_v3.md`

- SHA-256 of the shipped file (redacted text): `617137d39696a479971d84834b7fcfc15adca3bd3b354435b90aed4332edc26c`
- Date stated in the file: no date; "Committed before any v3 run"
- Commits that touched the file:
  - 2026-09-16 11:17 UTC, `0bb2aee`: registered
  - 2026-09-16 13:20 UTC, `8f37fc0`: amendment (in the file: before any v3 result was observed)
- Scripts: `experiments/bipartite_v3.py`, `experiments/bipartite_v3_gpu.py`
- Results, by the commit that first contains them:
  - 2026-09-16 13:41 UTC, `f64ed3d`: `iclr_out/bipartite_v3.jsonl`, `iclr_out/bipartite_v3_verdict.json`
- Note: The first result follows the amendment by 21 min.

### `experiments/PREREG_bipartite_irregular.md`

- SHA-256 of the shipped file (redacted text): `4e1742a76699ddf18d0bf0b0c2f970edd155ac021e17f3dde431121f64fdb5b2`
- Date stated in the file: no date; "Committed before any run"
- Commits that touched the file:
  - 2026-09-16 13:03 UTC, `a70fb24`: registered
- Scripts: `experiments/bipartite_irregular.py`, `experiments/gpu_field.py`
- Results, by the commit that first contains them:
  - 2026-09-16 13:41 UTC, `f64ed3d`: `iclr_out/bipartite_irregular.jsonl`, `iclr_out/bipartite_irregular_verdict.json`

### `experiments/PREREG_bipartite_rate.md`

- SHA-256 of the shipped file: `4a27f10e3e75ce79ccfe5a47002ac3b5a2cf2a6c46282325dc952f3b5a878581`
- Date stated in the file: no date; "Committed before any run"
- Commits that touched the file:
  - 2026-09-16 15:04 UTC, `3f5913f`: registered
- Scripts: `experiments/bipartite_rate.py`, `theory/bipartite_rate_estimator.py`
- Results, by the commit that first contains them:
  - 2026-09-16 19:06 UTC, `c502d66`: (verdict first recorded (in the paper source); the data files were committed later)
  - 2026-09-17 11:46 UTC, `20b2f6e`: `iclr_out/bipartite_rate.jsonl`, `iclr_out/bipartite_rate_verdict.json`

### `experiments/PREREG_bipartite_rate_v2.md`

- SHA-256 of the shipped file (redacted text): `644d0109dce3953c1708251b68ee9a029b8793082da87855b65575a1b97d4cd6`
- Date stated in the file: no date; "Committed before any v2 run"
- Commits that touched the file:
  - 2026-09-17 12:07 UTC, `d27bc75`: registered
- Scripts: `experiments/bipartite_rate_v2.py`, `theory/bipartite_rate_estimator.py`
- Results, by the commit that first contains them:
  - 2026-09-17 14:42 UTC, `210daf7`: `iclr_out/bipartite_rate_v2.jsonl`
  - not committed when this index was built: `iclr_out/bipartite_rate_v2_verdict.json`
- Note: One analysis choice departs from the registration (resampling per width), as the paper states.

### `experiments/PREREG_bipartite_rate_v3.md`

- SHA-256 of the shipped file: `87aac94eb7bfa802c93e74551c003051485016b89ec0f8f8b67d2dfda53528e4`
- Date stated in the file: no date; "Committed before the run"
- Commits that touched the file:
  - 2026-09-17 14:50 UTC, `4d3548e`: registered
- Scripts: `experiments/bipartite_rate_v3.py`
- Results, by the commit that first contains them:
  - 2026-09-17 18:32 UTC, `1be05b1`: `iclr_out/bipartite_rate_v3.jsonl`, `iclr_out/bipartite_rate_v3_verdict.json`
- Note: The file says: "This extension was chosen AFTER seeing v2's direction". Its per-group verdict was later replaced by a pooled one under PREREG_eh_audit.md, Amendment 2 (arm F).

### `experiments/PREREG_e1_depth.md`

- SHA-256 of the shipped file: `2141a939b1d47e977fd271f1adaf51cfac2e10ef4ad90605a4be8c6c5f64cdbc`
- Date stated in the file: "Written and committed 2026-09-18"
- Commits that touched the file:
  - 2026-09-18 13:04 UTC, `6d97b08`: registered
- Scripts: `experiments/e1_depth.py`
- Results, by the commit that first contains them:
  - 2026-09-18 18:29 UTC, `9542802`: `experiments/RESULT_e1_calib.md`, `iclr_out/e1_calib/`
- Note: The runner was committed 14 min after the protocol, as the protocol requires ("before the runner exists").

### `experiments/PREREG_e1_depth_amendment1.md`

- SHA-256 of the shipped file: `2fe1cae88c6b4f7cfdd2995dc2639f4a7b2de8a84a0294fcc3f725d4e0643596`
- Date stated in the file: 2026-09-18 (title)
- Commits that touched the file:
  - 2026-09-18 14:18 UTC, `4684622`: registered
- Scripts: `experiments/e1_depth.py`
- Results, by the commit that first contains them:
  - 2026-09-18 18:29 UTC, `9542802`: `experiments/RESULT_e1_calib.md`, `iclr_out/e1_calib/`
- Note: Amends PREREG_e1_depth.md.

### `experiments/PREREG_e1b_oos.md`

- SHA-256 of the shipped file: `5ae7167ff17360239f6c648d76024a097b73976c93195f870e904046c264a637`
- Date stated in the file: 2026-09-19 (title)
- Commits that touched the file:
  - 2026-09-18 20:32 UTC, `058a8b3`: registered
- Scripts: `experiments/e1b_oos.py`
- Results, by the commit that first contains them:
  - 2026-09-18 20:46 UTC, `eccdda6`: `experiments/RESULT_e1b_oos.md`, `theory_out/e1b_oos_analysis.json`

### `experiments/PREREG_t3_perron.md`

- SHA-256 of the shipped file: `4adc3e82df6f50ce12d7a81d7a12f0274527f37004219dd6f1903176595cef69`
- Date stated in the file: 2026-09-23 (title)
- Commits that touched the file:
  - 2026-09-23 08:16 UTC, `ba3b312`: registered
- Scripts: `theory/t3_perron_test.py`
- Results, by the commit that first contains them:
  - 2026-09-23 08:18 UTC, `ae66ce7`: `experiments/RESULT_t3_perron.md`, `theory_out/t3_perron_test.json`

### `experiments/PREREG_e2_boxcount.md`

- SHA-256 of the shipped file: `4ac14e65460d2558c5a18508d2b218e109cf07a4328783921a034d954ac90f53`
- Date stated in the file: 2026-09-23 (title)
- Commits that touched the file:
  - 2026-09-23 08:51 UTC, `31ead6a`: registered
- Scripts: `experiments/e2_boxcount.py`
- Results, by the commit that first contains them:
  - 2026-09-23 09:26 UTC, `17ac057`: `experiments/RESULT_e2_boxcount.md`, `theory_out/e2_boxcount.json`

### `experiments/PREREG_ef_bipartite_audit.md`

- SHA-256 of the shipped file: `152d9c946edd7f7667a042ce4e94b15c6f6bd774a2c53758b1620c118c516ca6`
- Date stated in the file: "Written 2026-09-23"
- Commits that touched the file:
  - 2026-09-23 14:27 UTC, `d44b928`: registered
- Scripts: `experiments/ef_bipartite_audit.py`
- Results, by the commit that first contains them:
  - 2026-09-23 16:17 UTC, `bdc190d`: `theory_out/ef_audit_analysis.json`

### `experiments/PREREG_eg_width_audit.md`

- SHA-256 of the shipped file (redacted text): `ab57643361c5b495ef56753c4a2ade0bab45d22c3dd31e55a0bf9f734bd12ed8`
- Date stated in the file: "Written 2026-09-23"
- Commits that touched the file:
  - 2026-09-23 18:19 UTC, `1ba0b23`: registered
- Scripts: `experiments/eg_width_audit.py`
- Results, by the commit that first contains them:
  - 2026-09-23 19:04 UTC, `d5518ab`: `theory_out/eg_audit_analysis.json`

### `experiments/PREREG_sg_merge.md`

- SHA-256 of the shipped file: `033827e1b79a3cc69def4b0641ead9264ace745b20fe6c4ccd224605447c7538`
- Date stated in the file: "REGISTERED 2026-09-24 ... Drafted 2026-09-23"
- Commits that touched the file:
  - 2026-09-23 14:34 UTC, `beb678d`: draft (file then named `PREREG_sg_merge_DRAFT.md`)
  - 2026-09-23 19:05 UTC, `c567109`: registered
  - 2026-09-23 19:07 UTC, `d624c72`: amendment 1 (in the file: written before any Stage 1 outcome was inspected)
- Scripts: `experiments/sg_merge.py`
- Results, by the commit that first contains them:
  - 2026-09-23 19:39 UTC, `41bef39`: `theory_out/sg_merge_analysis.json`
- Note: Amendment 1, committed 2 min after the registration, records that the first Stage 1 runs (all four cells) finished with a code bug, and says that the analysis was never run on those files. The version history cannot show that those runs started after the registration commit. The discarded output files on the compute server carry modification times (another machine's clock, minute resolution) in the same minute as that commit and the minute after it, so those runs may have started before it. The amendment says the discarded outputs are kept as sg_merge_*_invalid.npz; they are on the compute server and are not in this supplement. The reported runs are the later, corrected ones.

### `experiments/PREREG_eh_audit.md`

- SHA-256 of the shipped file (redacted text): `1636f565106efca853aa7801d25f8ea3c681ceca0dd8242eaf95d41b147ad6d3`
- Date stated in the file: "Written 2026-09-24"
- Commits that touched the file:
  - 2026-09-23 20:12 UTC, `c3cd8fd`: registered
  - 2026-09-23 21:18 UTC, `394ed25`: amendment 1 (in the file: before any arm-D result was analysed)
  - 2026-09-24 08:26 UTC, `e038ddb`: amendment 2 (adds arm F; after the results of arms A-E, in the file: before any arm-F field exists)
- Scripts: `experiments/eh_audit.py`
- Results, by the commit that first contains them:
  - 2026-09-23 23:35 UTC, `cbfd322`: `theory_out/eh_audit_analysis.json`
  - 2026-09-24 10:21 UTC, `700d926`: (arm F result)
- Note: Amendment 1 says seven arm-D cells computed before the change of executor were discarded unanalysed and names them theory_out/eh_audit/D_*. Those files were not kept: they are in neither the authors' working copy nor the compute server's copy, and they are not in this supplement. The arm-D cells that were analysed are in theory_out/eh_audit_cpu/.

### `experiments/PREREG_ec_relu.md`

- SHA-256 of the shipped file: `07cfdd42fd0eb25ef7e99b9bd24905c263a450f86ebb16283f32b9be1705de06`
- Date stated in the file: 2026-09-24
- Commits that touched the file:
  - 2026-09-23 20:25 UTC, `1e79736`: registered
- Scripts: `experiments/ec_relu.py`
- Results, by the commit that first contains them:
  - 2026-09-23 23:35 UTC, `cbfd322`: `theory_out/ec_relu_analysis.json`

### `experiments/PREREG_eb_large_graphs.md`

- SHA-256 of the shipped file: `d32e4d2b4c970c82ea12d2339930cbf2f7395cfc362cc3f4772c211abd6961f4`
- Date stated in the file: 2026-09-24
- Commits that touched the file:
  - 2026-09-23 21:07 UTC, `d73e0ae`: registered
- Scripts: `experiments/eb_large_graphs.py`
- Results, by the commit that first contains them:
  - 2026-09-23 23:35 UTC, `cbfd322`: `theory_out/eb_large_graphs_analysis.json`

### `experiments/PREREG_se_training.md`

- SHA-256 of the shipped file: `b68310b4ed386f84323857fa9a15d17082e7001a55e3b4f869f9e87744c8c438`
- Date stated in the file: "REGISTERED 2026-09-24 (Stage 0 gate and Stage 1 design)"
- Commits that touched the file:
  - 2026-09-23 20:19 UTC, `33fa5e5`: draft (file then named `PREREG_se_training_DRAFT.md`)
  - 2026-09-24 00:45 UTC, `fa6f896`: registered
  - 2026-09-24 01:31 UTC, `2e8fc19`: amendment 1 (Stage 0 result; fixes the Stage 1 direction and rule, in the file: before any Stage 1 run)
- Scripts: `experiments/se_stage0.py`, `experiments/se_train.py`
- Results, by the commit that first contains them:
  - 2026-09-24 01:31 UTC, `2e8fc19`: `theory_out/se_stage0.json`
  - 2026-09-24 07:45 UTC, `63db5d4`: `iclr_out/se_train/`
- Note: By design the Stage 1 direction is fixed in Amendment 1 after the Stage 0 gate. The Stage 0 result and Amendment 1 enter the history in the same commit, 46 min after the registration; the Stage 1 results follow 6 h 13 min after the amendment.

### `experiments/PREREG_se2_sweep.md`

- SHA-256 of the shipped file: `46dc2cab73b6f475f85cb5fc5ae0f71a2d51a2c836818484e021147b042cb052`
- Date stated in the file: 2026-09-24
- Commits that touched the file:
  - 2026-09-24 07:52 UTC, `d5cf7f4`: registered
- Scripts: `experiments/se2_sweep.py`
- Results, by the commit that first contains them:
  - 2026-09-24 13:11 UTC, `31ea4da`: `theory_out/se2_sweep_analysis.json`
- Note: The file says: "The depth L = 4F was chosen because S-e showed the effect there".

### `experiments/PREREG_e1_bipartite_field.md`

- SHA-256 of the shipped file: `c1d0daac88666c60f06a3d25112c649a1ed1a51da048a4c2847ebc80badbe0e7`
- Date stated in the file: "Approved by the author on 2026-09-24"
- Commits that touched the file:
  - 2026-09-24 14:06 UTC, `2569e02`: draft (file then named `PREREG_e1_bipartite_field_DRAFT.md`)
  - 2026-09-24 14:10 UTC, `3ebdff3`: registered
- Scripts: `experiments/e1_field.py`
- Results, by the commit that first contains them:
  - 2026-09-24 17:23 UTC, `b69050f`: `experiments/RESULT_e1_bipartite_field.md`, `theory_out/e1_field_analysis.json`
- Note: The file says: "The design is motivated by post hoc results."

### `experiments/PREREG_s1_stageAprime.md`

- SHA-256 of the shipped file: `e6686d1abf75c950ba81709f7a2c2e6c35250ddcd62b7f1ba7a506a68ed2a5f9`
- Date stated in the file: "author-approved 2026-09-24"
- Commits that touched the file:
  - 2026-09-24 14:12 UTC, `35c3a2b`: registered
- Scripts: `experiments/s1_stageAprime.py`
- Results, by the commit that first contains them:
  - 2026-09-24 20:19 UTC, `4f03a4e`: `experiments/RESULT_s1_stageAprime.md`, `theory_out/s1_stageAprime.json`

### `experiments/PREREG_e2_corpus.md`

- SHA-256 of the shipped file: `98b7857fe98ec069a194f4448b66245088946ffe24d3b9738903fabba29903dd`
- Date stated in the file: "Approved by the author on 2026-09-25"
- Commits that touched the file:
  - 2026-09-24 23:41 UTC, `4f1d22f`: draft (file then named `PREREG_e2_corpus_DRAFT.md`)
  - 2026-09-24 23:43 UTC, `b7c9af6`: registered
- Scripts: `experiments/e2_corpus.py`
- Results, by the commit that first contains them:
  - 2026-09-25 01:26 UTC, `40aee90`: `experiments/RESULT_e2_corpus.md`, `theory_out/e2_corpus_analysis.json`

### `experiments/PREREG_e3_layer_universality.md`

- SHA-256 of the shipped file: `b535c567d56ee663153be765c2aff5d99dd91bb926996a42ae57ec9e7de8cfb9`
- Date stated in the file: "APPROVED by the author on 2026-09-25"
- Commits that touched the file:
  - 2026-09-25 08:14 UTC, `7b5c5ae`: draft (file then named `PREREG_e3_layer_universality_DRAFT.md`)
  - 2026-09-25 08:15 UTC, `e571eef`: draft revised (file then named `PREREG_e3_layer_universality_DRAFT.md`)
  - 2026-09-25 08:24 UTC, `c9d9b43`: registered
- Scripts: `experiments/e3_layer.py`
- Results, by the commit that first contains them:
  - 2026-09-25 08:40 UTC, `4d58851`: `experiments/RESULT_e3_layer_universality.md`, `theory_out/e3_layer_analysis.json`

### `experiments/PREREG_e4_hub_residual.md`

- SHA-256 of the shipped file: `260eede0c1d6d4f6975685aff44dc84154cf5bb788453c3ac12d7cb9e5411435`
- Date stated in the file: "APPROVED by the author on 2026-09-25"
- Commits that touched the file:
  - 2026-09-25 08:14 UTC, `7b5c5ae`: draft (file then named `PREREG_e4_hub_residual_DRAFT.md`)
  - 2026-09-25 08:15 UTC, `e571eef`: draft revised (file then named `PREREG_e4_hub_residual_DRAFT.md`)
  - 2026-09-25 08:24 UTC, `c9d9b43`: registered
- Scripts: `experiments/e4_hub.py`
- Results, by the commit that first contains them:
  - 2026-09-25 13:53 UTC, `de84d86`: `experiments/RESULT_e4_hub_residual.md`, `theory_out/e4_hub_analysis.json`

### `experiments/PREREG_s2p_loggain.md`

- SHA-256 of the shipped file: `c4f04a41a82b1ad52b93a6635e7c491e4842b2388741857f1a9ce0c16960ee5c`
- Date stated in the file: "APPROVED by the author on 2026-09-25"
- Commits that touched the file:
  - 2026-09-25 08:31 UTC, `6fb6cc9`: draft (file then named `PREREG_s2p_loggain_DRAFT.md`)
  - 2026-09-25 08:31 UTC, `eb38b72`: draft revised (file then named `PREREG_s2p_loggain_DRAFT.md`)
  - 2026-09-25 08:32 UTC, `671a818`: registered
- Scripts: `experiments/s2p_reservoir.py`
- Results, by the commit that first contains them:
  - 2026-09-25 10:19 UTC, `044c0f4`: `experiments/RESULT_s2p_loggain.md`, `theory_out/s2p_analysis.json`

### `experiments/PREREG_e3b_layer.md`

- SHA-256 of the shipped file: `343028dbf954ed20216856468a689c67efcb352dc5765c1375130e7c4ee5c660`
- Date stated in the file: "APPROVED by the author on 2026-09-25"
- Commits that touched the file:
  - 2026-09-25 08:42 UTC, `b9fd0e2`: draft (file then named `PREREG_e3b_layer_DRAFT.md`)
  - 2026-09-25 08:45 UTC, `479138b`: registered
- Scripts: `experiments/e3b_layer.py`
- Results, by the commit that first contains them:
  - 2026-09-25 10:19 UTC, `044c0f4`: `experiments/RESULT_e3b_layer.md`, `theory_out/e3b_layer_analysis.json`
- Note: The file says: "This registration is written after seeing that post hoc result."

### `theory/PREREG_confirm_checks.md`

- SHA-256 of the shipped file: `a329b10e4ab444d26aae69a92933744aa205143f5ce1ce1f7c684d2c77707f88`
- Date stated in the file: "Approved by the author 2026-09-25"
- Commits that touched the file:
  - 2026-09-25 17:34 UTC, `c319da6`: registered
- Scripts: `theory/confirm_checks.py`
- Results, by the commit that first contains them:
  - 2026-09-25 17:46 UTC, `36e11dd`: `theory/RESULT_confirm_checks.md`

### `experiments/PREREG_e4b_hub_residual.md`

- SHA-256 of the shipped file: `3f7aac436ba43d6ab36fcfad8ca681a9e0bd893b5a46e5e63cb668191ae02d9e`
- Date stated in the file: "APPROVED by the author on 2026-09-25"
- Commits that touched the file:
  - 2026-09-25 17:46 UTC, `36e11dd`: draft (not approved, not run)
  - 2026-09-25 17:57 UTC, `6425b30`: approved
- Scripts: `experiments/e4b_hub.py`
- Results, by the commit that first contains them:
  - 2026-09-25 23:57 UTC, `276a814`: `experiments/RESULT_e4b_hub_residual.md`, `theory_out/e4b_hub_analysis.json`

### `experiments/PREREG_relu_confirm.md`

- SHA-256 of the shipped file: `c84e156af336cbfbef75eb713cbcde322d681b176a044c71b6c52a81715d210b`
- Date stated in the file: "APPROVED by the author on 2026-09-26"
- Commits that touched the file:
  - 2026-09-26 08:23 UTC, `b4d2f80`: registered
- Scripts: `experiments/relu_confirm.py`
- Results, by the commit that first contains them:
  - 2026-09-26 08:32 UTC, `54afd0f`: `experiments/RESULT_relu_confirm.md`, `theory_out/relu_confirm_analysis.json`

### `experiments/PREREG_relu_power.md`

- SHA-256 of the shipped file: `c326ef0f11c20d5ba496e2a255379ee6895ec5dc65baa075fb2d8d8c61c61300`
- Date stated in the file: "APPROVED by the author on 2026-09-26"
- Commits that touched the file:
  - 2026-09-26 08:35 UTC, `0b96be1`: registered
- Scripts: `experiments/relu_power.py`
- Results, by the commit that first contains them:
  - 2026-09-26 09:00 UTC, `1c425db`: `experiments/RESULT_relu_power.md`, `theory_out/relu_power_analysis.json`
- Note: The file says: "This follow-up is registered after seeing that result".

### `experiments/PREREG_sg_merge_graphs.md`

- SHA-256 of the shipped file: `4c93ac4f7f688938915c1e770320f3ec54fc8cba89db49cd1cf9d59c6d2394cb`
- Date stated in the file: "Written 2026-11-12T13:07Z, during the discussion phase, before any registered cell was run"
- Commits that touched the file:
  - 2026-11-12 13:07 UTC, `361fb2e`: registered
- Scripts: `experiments/sg_merge_graphs.py`
- Results, by the commit that first contains them:
  - not committed when this index was built: `theory_out/sg_merge_graphs_analysis.json`
- Note: Registered during the discussion period, after a reviewer's question, and committed alone before any registered cell ran. The result file was produced after that commit and is first committed with the revision, so the commit history shows the order only through the protocol's own commit. The protocol says what had been seen before it was written: "these graphs are known to sit at or below the regular-graph value at L = 160".

### `experiments/PREREG_sh_backward.md`

- SHA-256 of the shipped file (redacted text): `0ef01d026ee24d3c2cf76d01119f1215d58ff062a6ed3a9e5b3703b7cee3ec6a`
- Date stated in the file: "Written on 2026-11-13 (evening UTC, 2026-11-14 in the authors time zone), during the discussion phase, before any registered cell was run."
- Commits that touched the file:
  - 2026-11-13 19:29 UTC, `2a62eac`: registered (first version; its stated time of day was wrong and later than its first time stamp)
  - 2026-11-13 19:30 UTC, `5453050`: amendment (time of day corrected; before any run)
- Scripts: `experiments/sh_backward.py`
- Results, by the commit that first contains them:
  - 2026-11-13 19:39 UTC, `e109b25`: `theory_out/sh_backward_analysis.json`
- Note: Registered during the discussion period. Its digest was time-stamped by two RFC 3161 authorities and OpenTimestamps before the first run (TIMESTAMPS/receipts/prereg_sh_backward.*; the receipts are of the unredacted file, which differs from the shipped copy in one phrase, a time-zone name removed for double-blind review; the receipts of the first version are in TIMESTAMPS/earlier/). The protocol discloses what had been seen before it was written: the forward results, and one timing draw at F = 32.

## 4. Registrations held in a script header

Four early tests state their hypothesis and decision rule in the docstring of the script that runs them, not in a separate file. The registration commit is the commit that first contains the script. "Later edits" lists every later commit that touched the script; the shipped script is its final text.

| Script | Registration commit (UTC) | First result commit (UTC) | Gap | Later edits to the script | Note |
|---|---|---|---|---|---|
| `experiments/bipartite_test.py` | 2026-09-13 19:53 `0051930` | 2026-09-13 20:55 `bf1721b` | 1 h 02 min | none | Bipartite test v1 (primary). Hypothesis and decision rule are in the script's docstring. |
| `experiments/bipartite_followup.py` | 2026-09-13 20:27 `f835ee2` | 2026-09-14 20:26 `31cdc7d` | 23 h 58 min | none | Bipartite test v1 (follow-up). Flag P: its docstring says it was written after the first completed pair of the primary test had triggered that test's FALSIFIED clause. |
| `experiments/e2_step7_bias_softsign.py` | 2026-09-23 13:15 `e1be3e4` | 2026-09-23 13:17 `08d40c7` | 1 min | none | E-a, estimator audit of the nonzero-bias and softsign tests on the exact chain. |
| `experiments/ed_reimpl.py` | 2026-09-24 07:59 `29bf215` | 2026-09-24 09:01 `7125593` | 1 h 01 min | none | E-d, independent reimplementation; pass rules are in the script's docstring. |

- `experiments/bipartite_test.py`: SHA-256 of the shipped file `7c2edad782adcb8541813369c3c22bc4a08b7307c557da15475e94ed4f68a880`; results `iclr_out/bipartite_verdict.json`, `iclr_out/bipartite_K44.jsonl`, `iclr_out/bipartite_Q4.jsonl`, `iclr_out/bipartite_C16.jsonl`, `iclr_out/bipartite_linear.jsonl`
- `experiments/bipartite_followup.py`: SHA-256 of the shipped file `05ed1c7712b5fece03e9901c0e7986bc11aa2cd87c5fe284305c8fa3360e0265`; results `iclr_out/bipartite_followup.json`, `iclr_out/bipartite_followup.jsonl`
- `experiments/e2_step7_bias_softsign.py`: SHA-256 of the shipped file `f93a7eac677f81a67b9a300c7c50f19bca32e42d719364cb6ab1b5129ef31cbe`; results `theory_out/e2_step7_bias_softsign.json`
- `experiments/ed_reimpl.py`: SHA-256 of the shipped file `afcca4c59f7fb87c8956b4892b5caeb20ce22f4dcd0b497b005c654ec0b441b0`; results `theory_out/ed_reimpl.json`
