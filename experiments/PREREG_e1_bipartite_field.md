# Pre-registration: E1, a field-level bipartite test

Approved by the author on 2026-09-24 and committed together with `experiments/e1_field.py` **before any network run**. The
chain predictions below were computed first (`e1_field.py chain`) and are fixed here.

## Why

Three bipartite rows of Table 2 are inconclusive ("classes separate", "irregular suppression", "magnitude") because each
tried to locate a root on a field that is almost flat near C_lin. E-f, E-d (post hoc, 384 groups) and E-h arm F all showed
the location is ill-conditioned. The field itself is well-conditioned. Theorem 3 predicts it, and the exact chain gives it
at finite F.

**Disclosure.** The design is motivated by post hoc results. E-f found non-bipartite fields 6–9 SE below zero and
bipartite fields within 2.3 SE of it at 1–3% above C_lin. The E-d post hoc found network = chain pointwise for Q4. Every
graph and width below is fresh.

## Predictions

Theorem 3, with s = ν√(F/3):
- (i) bipartite regular graphs: 2Fχ* = s² + o(1);
- (ii) non-bipartite regular graphs: s² − 1 + o(1).

The class gap is therefore 1 + o(1), and it is the alignment cost itself.

Finite-F values come from the exact chain (reduced_chain `true_exponent`, bip = True / False, 64 seeds, L = 4×10⁴). They
are computed and written here **before** any network run.

## Design

**Band.** s ∈ {0.30, 0.45, 0.60, 0.75, 0.90} (5 gains). The statistic is the band mean
B = mean over these s of F·2χ̂, which lies below C_q throughout for non-bipartite graphs.

**Graphs, all 32-ish nodes and never used before:**

| pair | bipartite | non-bipartite partner |
|---|---|---|
| R1 | Q5 (5-regular hypercube) | rr5-n32 (random 5-regular, seed 11, checked non-bipartite) |
| R2 | double cover of rr3-n16 (seed 7), 3-regular, n = 32 | rr3-n32 (seed 7, checked non-bipartite) |
| R3 | bipartite double cover of rr4-n16 (seed 5), 4-regular, n = 32 | rr4-n32 (seed 5, checked non-bipartite) |
| I1 (irregular, secondary) | random tree, n = 32 (seed 3) | the same tree plus one edge closing a 3-cycle |

**Change from the draft, made before any run.** R2 was C32 against C33. C33's smallest eigenvalue is −1.991 against a
top of 2, so its bottom eigen-block is only (1 − μ_min²/μ_max²)/4 = 0.0022 below the top in log-gain. At F = 128 that is
about 0.28 in F·2χ, less than the unit alignment cost, so that block, not the top one, would set C33's exponent at small F.
It would test a near-bipartite crossover, not the class separation. The partners now have bottom-block deficits of 0.116
(rr5-n32), 0.014 (rr3-n32, about 1.8 in F·2χ at F = 128, so the top block still dominates) and 0.083 (rr4-n32), and the
irregular tree-plus-triangle has 0.045. The seeds are the first at or above the stated one that give a connected,
non-bipartite graph: rr5 11, rr3-n16 7, rr3-n32 7, rr4-n16 5, rr4-n32 5. The triangle closes nodes (7, 12) at hub 30.

**Settings.** F ∈ {128, 256, 512}; tanh; σ_b = 0; node-uniform input; graph-active ray σ_n = 1/(2μ_max). F = 1024 was
considered and left out. The author allowed it only if the whole run fit in 6 hours on the host CPUs, and it did not: the
timing was 37.5 min per group, about 6.2–6.5 h in total.

**Estimator.** `ed_reimpl.chi_graph` (the independent Benettin estimator) with L = 4×10⁴, burn-in 5000, 192 groups, and
common random numbers across the 5 gains within a group. SE of B from the across-group spread.

**Executor.** Host CPUs, ≤ 128 processes. Estimated ≈ 300 CPU-hours, about 2.5 h wall. No GPU.

## Rules (fixed before running)

1. **Chain agreement (regular pairs R1–R3).** At every width, each network B lies within 3 SE + 0.05 of the chain's B for
   its class.
2. **Class gap (R1–R3).** At every width, B_bip − B_nonbip has a 95% CI above 0.5.
   - Leading order predicts 1.
   - The chain predicts 0.787, 0.841 and 0.876 at F = 128, 256 and 512.

**Chain predictions** (64 seeds, L = 4×10⁴, burn-in 5000; `theory_out/e1_field_chain.json`):

| F | B, bipartite | B, non-bipartite | gap |
|---|---|---|---|
| 128 | +0.1620 ± 0.0015 | −0.6247 ± 0.0032 | 0.787 |
| 256 | +0.2303 ± 0.0017 | −0.6111 ± 0.0038 | 0.841 |
| 512 | +0.2767 ± 0.0016 | −0.5991 ± 0.0042 | 0.876 |

The leading order gives +0.39, −0.61 and 1.
3. **Irregular (I1, secondary).** B_bip − B_nonbip has a CI excluding 0 at F = 512.

**Verdicts.**
- **SUPPORTED:** rules 1 and 2 hold for all three regular pairs at all widths.
- **REFUTED:** rule 2 fails for any pair at F = 512, meaning the classes do not separate.
- **INCONCLUSIVE:** otherwise, for example when the gap is clear but rule 1 misses by more than its tolerance.
- Rule 3 is reported separately.

## What it changes in the paper

**If SUPPORTED:**
- Table 2's three bipartite rows ("classes separate", "irregular", "magnitude") become one row, "the bipartite branch
  removes the alignment cost (field test)".
- The old rows and their audits move to the appendix.
- The abstract's sentence on bipartite graphs is rewritten to report it.

**Otherwise:** the result is reported as registered, and the existing rows stay.

## Execution

`python experiments/e1_field.py run --procs 200`, then `analyze`. The runner prints nothing about outcomes while running.
