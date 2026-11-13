# RESULT — W8. The tracking table, and three corrections to the plan's numbers

**2026-08-15.** Pure reuse: `ci_out/*.jsonl` (168 rows = 21 cells × 8 seeds) and
`out_ogb_track_s{7,13,42}/summary.json`. Script `experiments/tracking_table.py`.
No new computation.

---

## The claim the table supports

> `ρ(S)` — the graph functional the boundary law names — is the functional that
> propagation actually follows.

Spectral distance leads **20/21** TU cells on the point estimate, of which **17/21** are
resolved with disjoint 95% bootstrap CIs, and **3/3** OGB seeds (but see the caveat).

**Quote the 17/21.** The 20/21 is a point-estimate count and three of those leads have
overlapping CIs.

## Three corrections to the plan's exception list

`PLAN_iclr2027.md` W5 says: *"spectral leads in 17/21 TU cells and 3/3 OGB seeds. Name the
exceptions honestly (IMDB-BINARY, where effres leads on all three architectures; DD,
underfit; PTC_MR-gcn, heat by 0.003)."* Measured against the data, that is wrong in three
places.

| Plan says | Data says |
|---|---|
| IMDB-BINARY: effres leads on **all three** architectures | **Only on `gin`** (effres 0.825 vs spectral 0.809, and it *is* resolved). On `gcn` spectral leads 0.860 vs 0.847 (resolved); on `sage` spectral leads 0.862 vs 0.843 (**unresolved**). |
| PTC_MR-gcn: **heat** leads by 0.003 | **Spectral** leads by **0.001** — sign reversed. Heat is the runner-up at 0.924 vs 0.925, CIs overlap, so it is unresolved either way. |
| DD, underfit | **DD is not in `ci_out` at all.** The datasets are ENZYMES, IMDB-BINARY, IMDB-MULTI, MUTAG, NCI1, PROTEINS, PTC_MR. The DD observation belongs to the trained-vignette runs (`out_tv_DD/`), a different experiment. |

The plan's headline **17/21 is right, but for the wrong reason** — it matches the
disjoint-CI count, not the point-estimate count it is attributed to.

## The four cells that are not a clean spectral win

| cell | what happens | resolved? |
|---|---|---|
| IMDB-BINARY-gin | **effres leads** by 0.015 | yes — a genuine exception |
| IMDB-BINARY-sage | spectral leads by 0.019 over effres | **no** — CIs overlap |
| MUTAG-gcn | spectral leads by 0.056 over WL | **no** — CIs overlap |
| PTC_MR-gcn | spectral leads by 0.001 over heat | **no** — CIs overlap |

## Small margins can still be resolved — and that cuts both ways

NCI1 gives spectral 0.979 vs heat 0.969, a margin of **0.009**, and the CIs are
**disjoint** on all three architectures. MUTAG-gcn gives a margin of **0.056** and the CIs
**overlap**. Margin size and resolution are independent — which is the same lesson that
cost this project two valid conclusions when a ±0.05 "noise band" was asserted over real
±0.004 intervals. Report the CI, never the margin alone.

## ⚠️ The OGB "3/3" is close to n = 1

| seed | spectral | heat | WL | effres | train_acc |
|---|---|---|---|---|---|
| s7 | 0.9840 | 0.8822 | 0.7696 | 0.7647 | 0.96 |
| s13 | 0.9840 | 0.8822 | 0.7695 | 0.7646 | 0.96 |
| s42 | 0.9840 | 0.8822 | 0.7696 | 0.7647 | 0.96 |

**Three seeds agreeing to four decimal places are not three independent confirmations.**
The seed varies the network, but the tracked correlation is evidently dominated by the
fixed 400-graph pool, which is shared. There is no within-seed CI either — one run per
seed.

Report it as **three point estimates on a shared graph pool**, not as 3/3 replication.
Anyone reading "3/3 seeds" will assume seed-level independence that this design does not
provide. If real replication is wanted, the pool must be resampled per seed — that is a
new run, not a reanalysis.

## Scope — hold the line

One table. No effective-resistance theorem, no distance taxonomy beyond §3, no
oversmoothing section beyond one sentence. The narrow claim above is all this supports,
and widening it is exactly the over-scoping both earlier reviews flagged.
