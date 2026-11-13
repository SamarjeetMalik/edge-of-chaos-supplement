# The cluster campaign E1, E3-E7 — run 2026-08-16

Closes the W6 remainder listed as "prepared and unlaunched" in `RUN_ON_FOX.md`.

Run on the cluster from a cold start, 16 procs per job, all BLAS threads pinned to 1
(`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`). The box was carrying load 400-530
from other users throughout, which is why the run book's `--procs 72` was not
used. Every runner passed its Q0 gate at `max|ours - reference| = 0.000e+00`
before measuring anything.

**Headline: this is a reproduction result.** Five of the six experiments
reproduce numbers already in the manuscript, exactly, on a different machine
from a clean checkout. One (E4) is new.

---

## Reproductions — measured value vs. the value already in the paper

| Exp | Quantity | Paper | Measured | Verdict |
|---|---|---|---|---|
| E0 | Prop. 2 worst excess `chi*_phi - chi*_lin` | `+0.0042` / range 5.14 = 0.08% ([body.tex:190](../paper/body.tex)) | `+0.0042`, 0.08% | exact |
| E7/G1 | crossing range, 17 graphs, graph-active ray | `[1.223, 1.672]`, 41-93%, mean 75% ([body.tex:206](../paper/body.tex)) | `[1.2232, 1.6721]`, 41.2-93.1%, mean 74.7% | exact |
| E7/G2 | distinct `max chi*` over (graph, operator) | 15 of 16 cells ([body.tex:140](../paper/body.tex)) | 15 of 16 | exact |
| E7/G3 | activation family, F=6, derivative tails | fig11: ordering does not follow the tail | softsign (tail 2.27e-03) loses the crossing; arctan (tail 2.49e-03) has the largest at 2.2955 | confirms |
| E7/G4 | (L, F) phase map | fig12: absent at F=4, present at F>=6, every depth | largest non-crossing F = 4 at each of L = 20..640 | exact |
| E3, E5 | box dimension vs averaging budget | 1.466 / 1.289 / 1.170 / **1.167**, px 368/204/123/92 ([appendix.tex:234](../paper/appendix.tex)) | identical to the last digit, twice | exact |
| E6 | finite-width law `sigma_crit(F)` | 1.14304 / 1.06674 / 1.03430 / 1.01621 / 1.00834, fit `1 + 0.5632/F` ([appendix.tex:271](../paper/appendix.tex)) | identical; fit `1 + 0.5632/F` | exact |

E5 is `sweep --only E3` re-run: it returns the four box-count rows
bit-identically, differing only in wall time (19/69/295/579 s vs 17/67/264/569 s).
So the box-counting pipeline is deterministic, and **the cost is the finding**:
33x the compute between S = 32 and S = 1024 buys a 0.30 reduction in D and still
excludes the analytic target.

## The one new result — E4, the initialization control

Not in the manuscript. Appendix D currently explains the inflated box dimension
through the averaging budget alone. E4 varies the *initialization* instead:

```
init    L    S      D              95% CI          excess over 1.073
ones    40   32     1.278  [1.147, 1.407]          +0.205
ones    160  32     1.445  [1.405, 1.482]          +0.373
small   40   32     1.444  [1.417, 1.470]          +0.371
small   160  32     1.347  [1.328, 1.366]          +0.275   <- best cell
small   40   1      1.748  [1.732, 1.765]          +0.675
```

Pre-registered verdict: **STILL FAILS — init is not the whole story.** At matched
S = 32 the excess survives either initialization, so the inflation is not an
artifact of the all-ones start. E4's best cell (1.347) is worse than E3's 1.167
only because E4 stops at S = 32 where E3 reached 1024; the comparison is at fixed
S, not across.

Sharpest single number: `small / L=40 / S=1` gives **D = 1.748 against a
structureless-noise null of 1.744** — at low averaging the level set is
indistinguishable from noise.

## Supporting data measured but not currently in the paper

- **The trap, demonstrated.** The `sigma_n = 0` sweep (`sweep --only E1`)
  over the same 17 graphs: tanh loses the crossing on **17/17**, while the linear
  crossing is graph-independent at `1.0951 +/- 0.0068` against the C1 prediction
  `1 + 0.5632/6 = 1.0939`. On the graph-active ray the same activation and the
  same graphs give a crossing on **0/17 missing**. Same everything but the ray.
  This also confirms the E6 finite-width constant a third time, independently.
- **Non-odd activations.** G3 also ran relu and gelu, which the paper excludes by
  the oddness argument in s2. relu (`odd=False`, `phi'(0)=0`) gives
  `max chi* = -344.3`; gelu (`odd=False`, `phi'(0)=0.5`) loses the crossing.
  Empirical backing for what is currently an analytic-only argument.
- **Random-walk operator.** G2's 4 no-crossing cells are all `rw`, which has
  `mu_max = 1.000`. Symmetric-normalized also has `mu_max = 1.000` but does cross.

## Bug found and fixed in the E1 runner

`experiments/e1_width.py` crashed at 205 s with
`TypeError: ufunc 'divide' not supported`. Cause: it passed the activation *name*
into `verify.growth_field`'s `sat` argument, but `sat` is the saturation scale
of `phi_a(x) = a tanh(x/a)` — a float. That routine implements only the tanh
family plus a `"sublinear"` string special case; **erf, arctan and softsign have
no branch there**, so they fell through to `sat * tanh(Z/sat)` and did arithmetic
on a string. The selftest passed because it exercised only tanh and the inverter,
never the field for the other four.

Fixed by adding the three missing branches in a mirrored copy (`growth_field_act`)
rather than editing the shared `verify.growth_field`. The tanh and sublinear
branches keep the reference's own expressions verbatim: the algebraically
identical forms differ in the last ulp — sublinear's derivative is
`(1+x^2)^-1/4 - x^2/2 (1+x^2)^-5/4` there against `u^-5/4 (1 + x^2/2)` here — and
Q0 is a bit-identical gate, not an approximate one. `q0()` now also asserts the
two shared branches still agree at `0.000e+00`, so a future copy-edit cannot
silently change every measurement while the old gate still passes.

Second defect, not a crash: `pool.map` fanned out over `S = 8` seeds only, so
every worker above `--procs 8` sat idle (observed as 50% per-core CPU). Flattened
to all `len(SEEDS)*S = 64` tasks in group-major order; the seed-to-group mapping
is unchanged.

## E1 — completed, and its pre-registered gate FAILED

Full write-up in `RESULT_E1_width.md`. Summary: `sigma_b_eff(F)` is non-monotone
for all five activations, so per the pre-registration the effective-bias analogy
is **dropped**. The s5 mean-field refutation does not rest on it.

Two things worth carrying forward:

* A second pre-registered check resolved cleanly in the negative. The docstring
  warned that `sigma_b_eff(tanh, F=6) = 0.5636` sitting next to the finite-width
  constant `0.5632` was probably chance, and said to revisit only if F = 16 and
  F = 48 tracked it. They do not — `0.5632/F` predicts `0.0352` at F = 16 against
  a measured `0.1895`. **Chance, as suspected.**
* The displacement itself falls monotonically with width, from `+64.0%` at F = 6
  to `+6.8%` at F = 256 for tanh (against the finite-width-corrected linear
  boundary), and similarly for the other four. That is consistent with s5: mean
  field predicts zero displacement, and the measured displacement decays toward
  zero as width grows.

G4's prediction was borne out and exposed a design error of mine: F = 4 has no
crossing at any depth, yet F = 4 was included in the monotonicity grid without the
resolvability gate the plan's own caveat requires. The single monotonicity
violation is the F = 4 -> F = 6 step, between the only two widths with censored
coverage (10/24 and 21/24 against 24/24 elsewhere). Recorded as a protocol error,
not repaired by deleting the column.

## Not run

**E6 ran locally, not on the cluster** — `matplotlib` is absent from the cluster venv and
that venv belongs to another user, so it was not modified. E6's numeric core
needs only numpy/networkx; only its two PNGs need matplotlib.
