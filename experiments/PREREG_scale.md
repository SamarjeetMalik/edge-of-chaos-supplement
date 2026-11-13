# PREREG: the scale run (R30)

**Written 2026-08-31, before the run is pushed and before any of its numbers exist.**
Nothing below may be edited after the first result lands. Amendments go in a separate
`PREREG_scale_amendment.md` with their own date, as `PREREG_spread_amendment.md` does.

## What this run is, and what it is not

This is a **confirmation run**, and it must be labelled as one in the paper. It is not
discovery. The existing evidence already answers the question the reviews asked; this
extends it to two corners that are genuinely empty rather than merely unreported:

- **F = 64 exists nowhere above n = 32.**
- **Nothing at all exists above n = 97.**

`experiments/analyze_by_size.py`, run 2026-08-30 (`RESULT_R23_by_size.txt`), established
from data already on disk that the displacement does not shrink with graph size over the
range the corpus covers. The width sweep, tanh, over the finite-width-corrected boundary:

| subset | graphs | F=16 | F=48 | F=128 | F=256 |
|---|---:|---:|---:|---:|---:|
| all | 24 | +30.6% | +15.3% | +9.5% | +6.8% |
| n >= 48 | 11 | +30.0% | +17.0% | +10.1% | +6.7% |

## Registered predictions

**S1 (primary).** At **F = 64**, the n >= 48 subset is indistinguishable from the pooled
corpus, in the same sense the table above is indistinguishable at every width already
measured: the two means differ by less than the width of the pooled bootstrap interval.

**S2.** At **F >= 64**, graphs with **n in [100, 200]** show displacement in the same band
as n in [48, 97] at the same width. Concretely, the large-n mean at F = 64 lands between
**+10% and +25%**, interpolating the +17.0% at F = 48 and +10.1% at F = 128 already
measured on n >= 48.

**S3.** The three hub-dominated no-crossing cases (star-n40, star-n64, wheel-n48,
regularity ratio r = 0.25-0.50) are a **degree-concentration** effect, not a size effect.
So among the new synthetic families, **stars and wheels at n in [100, 200] lose the
crossing while trees, BA, WS and ER retain it**. Lollipops and barbells are not predicted
either way; they were the highest-displacement graphs at F = 6 and are recorded as
exploratory.

## What each outcome means, decided now

| outcome | reading |
|---|---|
| S1 and S2 hold | The headline is not a small-graph effect. Report as confirmation, one sentence, no new claim |
| **S2 fails low** | **A real scope limit on the headline.** The displacement does shrink with size beyond n = 97, and the paper must say so in the body, not a footnote. **This is reported, not tuned away** |
| S2 fails high | Displacement grows with size. Interesting, but outside what the current theory predicts; record as an open observation, claim nothing |
| S3 fails | The regularity-ratio account in `body.tex` is wrong or incomplete. It is a load-bearing sentence and would have to be withdrawn |

**The failure mode this registration exists to prevent:** running the grid, seeing the
large-n numbers come in low, and reframing the headline as "F >= 16 on n <= 97" without
saying that the restriction was chosen after seeing the result.

## Protocol, fixed here

- **Widths** F in {64, 128, 256}. **L = 160. S = 32.** Activations tanh and erf. **8 seed
  groups.**
- **Graphs:** ~8 from the existing corpus at n in [48, 97], embedded in graph6 form from
  `e8_out/e8_corpus.json`; ~6 synthetic at n in [100, 200] generated in-script (BA, WS,
  ER, tree, lollipop, star/wheel as the S3 control).
- **Estimator:** the interpolated, resolvability-gated crossing from
  `r1_convergence.py`. **Not** `e1_width.py`'s midpoint bisection: its +/-0.0136
  quantisation is +/-23% of the F = 256 residual, which is exactly the corner this run
  lives in.
- **Baseline:** the finite-width-corrected boundary `sqrt((1 + 0.5632/F)^2 - 1/4)`. The
  law corrects the conic RADIUS, not the ray crossing. Settled 2026-08-30.
- **Coverage is reported per cell.** `groups` is the number of seed groups producing a
  crossing; a mean over fewer than 8 is censored and upward biased, because graphs too
  weak to cross are dropped rather than counted low. **A censored cell is marked, never
  silently averaged.**
- **Backend: CPU, `enable_gpu: false`.** Decided on a scientific ground, not a speed one:
  the Q0 gate asserts bit-identical agreement with the reference implementation
  (`max|delta| = 0.000e+00`), and GPU BLAS uses a different reduction order, so the gate
  would have to be downgraded to "agrees to ~1e-12" and that wording is load-bearing in
  `body.tex`, `appendix.tex` and `aidisclosure.tex`. float32 was never a candidate: this
  project has measured chi^L-amplified float32 error of 2.4 against a float64 truth of
  1e-9, three separate times.
- **Q0 fidelity gate runs first** and must print `0.000e+00` before any measurement. If it
  does not, the run is void and no number from it is usable.
- `enable_internet: false`, `is_private: true`. Corpus embedded, nothing downloaded.
- Threads pinned to 1 (`OMP`, `MKL`, `OPENBLAS`, `NUMEXPR`, `torch.set_num_threads`).
  The hosted notebook gives ~4 vCPU; oversubscription hurts more here than on a 32-core box.
- **Resumable.** JSONL checkpoint per cell, so a session that hits the 12 h limit resumes
  rather than restarts.

## Stop conditions

- Q0 does not print `0.000e+00` -> void, fix, re-register nothing (the predictions stand).
- The 12 h limit is hit mid-grid -> resume; do **not** silently narrow the grid to fit.
- If the grid must be narrowed for any reason, the narrowing is recorded here as an
  amendment **before** the reduced run, naming what was dropped.

## Credential note

A note about handling an access token was removed from this copy.
