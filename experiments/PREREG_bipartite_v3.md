# Pre-registration: bipartite test v3 (bipartite arm at matched power)

Committed before any v3 run. History: v1 primary (0051930, F=1024, L=640) FALSIFIED by its own
rule, partners depth-limited; v1 follow-up (f835ee2, F=512, L=2560) INCONCLUSIVE, controls straddled
the threshold; v2 (d99db12, controls only at 32 groups x S=4) SUPPORTED. v2 carried the v1 bipartite
values over at 8 groups x S=4, which its pre-registration states and justifies (their upper bounds
already lie below the threshold). v3 removes that asymmetry and, because 32 groups roughly halves the
interval, upgrades the bipartite arm from a threshold test to a QUANTITATIVE test of the chain.

## Hypothesis

The exact two-state chain's bipartite branch predicts a displacement of 0.92% over C_lin(F) at
F = 512 (theory_out/reduced_chain_true_bip512.json, computed before v1 ran). The measured
displacement of a bipartite regular graph should agree with that number, not merely fall below the
class-separation threshold T = 2.66%.

## Design

Re-run the two BIPARTITE graphs only (Q4 = hypercube on 16 nodes, C16 = 16-cycle) at F = 512,
L = 2560, S = 4, with the same 32 seed groups as v2 (the v1 eight plus the 24 primes 97..223),
the same 48-point grid [0.98, 1.15] x exact baseline, tanh, sigma_b = 0, node-uniform input.
Controls are NOT re-run: v2's 32-group controls (rr4-n16 3.92 [3.25, 4.58], C15 3.60 [2.98, 4.21])
stand as measured. Nothing else changes. Runs execute on the GPU server (RTX 6000 Ada)
(OpenBLAS) rather than the laptop (Accelerate); field values there agree with the
laptop to ~2 ulp at F = 256 but are NOT bit-identical, so v3 rows are labelled platform=cuda
and no row mixes platforms.

## Decision rule (fixed now, evaluated by experiments/bipartite_v3.py --analyze)

Two separate verdicts, reported both ways:

1. QUANTITATIVE: supported if BOTH bipartite 95% bootstrap CIs contain the chain's 0.92%;
   refuted if either CI excludes it. A refutation here does not by itself overturn the branch:
   it would mean the chain predicts the right class but the wrong magnitude, and must be reported
   in those words.
2. QUALITATIVE (class separation, the v2 rule re-applied at matched power): supported if both
   bipartite CI upper bounds lie below T = 2.66 while both v2 control CI lower bounds lie above it;
   falsified if either bipartite mean lies inside its partner's v2 CI (Q4 vs rr4-n16, C16 vs C15).

VOID if fewer than 30 of 32 seed groups yield a finite crossing for either graph.

No other analysis of these runs will be reported as confirmatory.

## Amendment (2026-09-16 18:55, committed before any v3 result was observed)

The two CPU runs launched at 16:48 were killed after 2h05m without producing output. Diagnosis: each
process had consumed 212,691 CPU-seconds, about twice the ~109,000 CPU-seconds an identical completed
run (v2 control, same F, L, S, groups, grid) required in total, at a constant 3199% CPU. The work is
identical in size, so the excess is OpenBLAS thread contention (2 jobs x 32 threads on a machine at
load 72 shared with other users), not extra computation. No row, no crossing and no partial result was
written or inspected: `iclr_out/bipartite_v3.jsonl` did not exist at the time of this amendment.

The bipartite arm is therefore re-run unchanged in every respect except the executor: float64 CUDA
(`experiments/gpu_field.py`) on the same host, instead of host OpenBLAS. The port is validated against
the CPU reference on identical weights at worst |dchi| = 3.7e-15 (rel 1.2e-13), which is twelve orders
of magnitude below the seed-group spread that sets the decision intervals. Graphs, F, L, S, the 32 seed
groups, the grid and the decision rule are unchanged. Rows are labelled platform="cuda"; the v2
controls they are compared against remain CPU rows, and that cross-platform comparison is disclosed
here and in the paper rather than hidden. Seed groups are never pooled across platforms within a row.
