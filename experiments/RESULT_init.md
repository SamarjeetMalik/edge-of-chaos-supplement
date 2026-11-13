# RESULT — the initialization experiment (W7)

**Written 2026-08-17.** `PREREG_init.md:4` names this file as the destination for the
result and it was never written; every other pre-registration in this directory has its
`RESULT_*.md` pair. Reconstructed here from the executed grid, with
`experiments/check_prereg_init.py` as the reproducing script. Nothing below is a new
measurement — it is the pre-registration's own conditions evaluated against data that has
been on disk since 2026-08-16.

## The headline, which is already in the paper

4512 runs: 8 datasets × 3 architectures × depths `L ∈ {8,16,32,64}` × 6 arms × 8 seeds.
Outcome is accuracy minus the majority-class rate, contrasts paired within matched
(dataset, arch, depth) cells, bootstrapped over cells at 10,000 resamples.

```
measured - c_lin           -0.0027  [-0.0072, +0.0020]   not distinguishable
measured - dezoort_hanin   -0.0023  [-0.0067, +0.0023]   not distinguishable
measured - epping          -0.0039  [-0.0084, +0.0003]   not distinguishable
```

The corrected boundary does not beat the boundary it displaces. §8 reports this.

---

## V2 — satisfied, and worth recording as satisfied

> *"If any arm's initialization scale produces NaN/Inf activations, that arm is reported as
> numerically infeasible at that depth, not as a null."*

**0 infeasible rows in all 4512.** No arm was ever excluded on numerical grounds, so no
null in this experiment is a disguised numerical failure. `e11_init.py:295` implements
the check; nothing recorded that it came back clean, which is the half of a void condition
people forget to report.

## V1 — fired, and was never evaluated

> *"If the majority-class floor is not reproduced on a dataset (i.e. the default-init
> baseline trains above it at `L = 8` with 150 epochs), that dataset's primary cell is void
> and must be re-sited at a greater depth, with the re-siting reported."*

Recomputing the default-init baseline at `L = 8` from the merged grid, **V1 fires on 18 of
24 (dataset, architecture) cells**, including the pre-registered primary cell:

```
MUTAG   gin   L=8   kaiming, acc - floor = +0.0492  [+0.0133, +0.0851]   above floor
```

`e11_init.py` implements V2 and **has no V1 check anywhere**. So the condition was
written, the data to evaluate it was collected, and the evaluation never happened.

### Why it was missed, which is the part worth keeping

The primary cell was probed separately on 2026-08-15 and that probe is still on disk as
`e11_out/e11_primary.json`. **The two sources disagree about V1:**

| source | kaiming, acc − floor, MUTAG/gin/L=8 | V1 |
|---|---|---|
| `e11_out/e11_primary.json` (2026-08-15) | `-0.0086  [-0.1090, +0.0572]` | does not fire |
| `e11_merge/*.jsonl` (the reported grid) | `+0.0492  [+0.0133, +0.0851]` | **fires** |

They disagree because they are different runs, not two readings of one run: **14 of the 40
shared (arm, seed) pairs differ**, e.g. `kaiming` seed 21 gives `0.335106` in the primary
probe and `0.664894` in the grid. `e11_primary.json` predates both the Epping arm and the
`residual_operator` correction recorded at `e11_init.py:258-268`, so it is
**superseded, not a second measurement**, and it should not be read as corroboration of
anything.

The sequence, then, is: V1 was checked informally against the probe, came back negative,
and was not re-checked when the probe was superseded by the grid. That is a real
protocol lapse and it is recorded here as one.

### What follows from it, and what does not

**It does not move any number in the paper.** The reported estimands are paired arm-vs-arm
contrasts within matched cells; the majority-class floor is a per-(dataset, cell) constant
that cancels identically in every one of them. Every interval quoted above is unchanged
whether V1 fired or not.

**V1's own remedy is already satisfied by the design.** V1 asks that a void primary cell be
"re-sited at a greater depth". The reported analysis is not the primary cell — it is the
full grid, which already spans `L ∈ {8,16,32,64}`. There is no re-siting left to do; there
is only a disclosure that was owed.

**What it does cost is a claim about process.** The paper advertises pre-registration as a
contribution (`body.tex` contributions list, item 6) and the AI-use statement leans on the
same discipline. A pre-registered condition that fired unevaluated is exactly the thing
that claim is supposed to rule out. Disclosed in Appendix F.

## The §5 secondary diagnostics were never collected

`PREREG_init.md` fixes **effective rank** as the primary secondary diagnostic and Dirichlet
energy alongside it. All 4512 records carry the single field signature

```
(L, acc, arch, arm, dataset, floor, infeasible, seed)
```

`effective_rank` (`e11_init.py:245`) and `dirichlet_energy` (`:258`) are invoked only
inside `selftest()` at `:557-567`, on synthetic arrays. **Neither was ever recorded on a
real run.**

Backfilling costs a full grid re-run (~23 h) and is **not warranted**: the paper explicitly
declines the oversmoothing identification these diagnostics were meant to support
(`body.tex`, "We do not claim the crossing governs oversmoothing"), so they would support a
claim the paper does not make. Recorded as not-collected rather than quietly dropped.

## Merge integrity

4512 rows, **4512 unique `(dataset, arch, L, arm, seed)` keys, 0 collisions**. The three
shards compose cleanly. See `analyze_e11_merged.py` for the justification actually
supported by this check.

## Reproducing

```
python experiments/check_prereg_init.py
```

Reads `e11_merge/*.jsonl` and `e11_out/e11_primary.json`; no compute, no GPU. One trap
worth naming, because it cost a wrong answer once here: `e11_primary.json`'s rows carry an
`accs` **array aligned to the top-level `seeds` list**, not per-seed records. Reading it as
per-seed records yields an empty join, which looks exactly like perfect agreement.
