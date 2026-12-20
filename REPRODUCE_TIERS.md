# Reproduction tiers

This file says what can be checked in how much time, with which software, and which command produces which result. Appendix M of the paper
has the full command lists; `PREREG_INDEX.md` maps each registered protocol to its scripts and output files; `TIMESTAMPS/README.md` says what the
time stamps prove.

## Software that was used

| Where | Python | numpy | scipy | networkx | torch | matplotlib |
|---|---|---|---|---|---|---|
| Clean-environment check of the proof suite (13 Nov 2026; fresh virtual environment, only the four packages below installed) | 3.12.14 | 2.5.4 | 1.18.1 | 3.7 | not needed | not needed |
| Laptop (analyses, figures, the scaling-study rerun) | 3.9.6 | 2.0.2 | 1.13.1 | 3.2.1 | 2.8.0 (CPU) | 3.9.4 |
| GPU server (the measurements) | not recorded here | 2.4.6 | not recorded | not recorded | 2.6 with CUDA 12.4 | not recorded |

`requirements.txt` gives version ranges, not exact pins. The first two rows are exact. The proof suite and the analyses ran on different numpy
major versions (2.5, 2.4 and 2.0) with identical conclusions; the one case where equality did not hold on a different processor is described in Appendix N. Bit-identity of the measurement runners to the reference implementation holds on the machine that produced the stored outputs.

## Tier 0: integrity (about 1 minute, no Python packages)

> The integrity check below works only on a git clone after `git checkout timestamped-record`; on a later
> version of the files, or on a zip download, it reports failures.

```
bash TIMESTAMPS/verify.sh          # every file against SHA256SUMS.txt; the RFC 3161 receipts; needs OpenSSL 3 for the receipt check
```

## Tier 1: the numerical checks of the proofs (about 2 minutes, CPU, numpy + scipy + networkx)

```
python theory/verify_proofs.py            # the fast checks
python theory/verify_proofs.py --full     # adds the chain checks for Theorem 3 and Propositions 5-6
```

Result in a fresh environment (13 Nov 2026, Python 3.12.14): **43 of 43 checks pass** with `--full`, in 2 min 4 s. A first attempt in a fresh environment that had only numpy and scipy failed
at the check that imports networkx, which is why `networkx` is listed above.

## Tier 2: the analyses, from the shipped raw outputs (minutes to an hour, CPU)

The commands under "Commands that analyse" in Appendix M read the stored outputs and print the numbers in the paper's tables. Examples:

```
python experiments/eg_width_audit.py analyze        # the pooled width audit (Tables 1 and 4, the bias, softsign and rate rows)
python experiments/ef_bipartite_audit.py analyze    # the pooled bipartite crossings
python experiments/sg_merge.py analyze              # input merging, MLP
python experiments/sg_merge_graphs.py analyze       # input merging on graphs (registered during the discussion period; byte-identical when rerun from this repository)
python theory/monotone_grid.py 64                   # the finer monotonicity run (also 256, 1024, 4096), then --merge
python theory/small_width_scan.py                   # the small-width scan (post hoc)
python theory/width_sensitivity.py                  # the width exponent on every range of widths (post hoc; see WIDTH_SENSITIVITY.md)
python experiments/sh_backward.py analyze         # the backward-signal test (registered in the discussion period; the runs: `run --F 32|128 [--linear] --device cpu`, minutes on a CPU)
python theory/uniqueness_pieces.py --merge          # the two pieces of the uniqueness proof on the exact chain (post hoc; one width per call: `F`)
```

Spot check (13 Nov 2026, fresh environment above, `python -I experiments/eg_width_audit.py analyze`, 5 s): the printed numbers equal the paper's (pooled exponent -0.560 [-0.664, -0.459]; outcome "CLAIM CHANGED" as in Table 5). The regenerated `eg_audit_analysis.json` differs from the shipped file only in the last digits of some floats (about 1e-16 relative, a numpy-version effect); no value differs by more than 1e-9. Only this one Tier 2 command was run in a clean environment; the others were not.

The per-realization fields behind every cell of Tables 1 and 4 and the audited tests are in `theory_out/` and `iclr_out/` (Appendix M, "Which raw outputs are shipped").
Checksums of all of them are in `TIMESTAMPS/SHA256SUMS.txt`.

## Tier 3: re-running the measurements (hours to days, GPU recommended)

The commands under "Commands that measure" in Appendix M, for example `python experiments/sg_merge_graphs.py run --graph DD-g3 --F 32` (ten cells, about 1 h 18 min
in total on one GPU) and `python sweeps/sweep.py --only E0,E1,E3`. The MNIST and CIFAR-10 caches are rebuilt by the commands listed under "data caches" and agree with the originals
to 1e-12.

Spot check (13 Nov 2026, from this repository's final zip, CPU only, 32 threads, in the lab server's usual environment (numpy 2.4 and torch 2.6 as recorded on 23 September; not re-checked in this pass); the GPUs were busy). Run: the four self-tests (all pass), `induced_boundary.py --table2` and `boundary_extensions.py --quick` (both complete without error; their printed tables were not compared line by line), `sg_merge.py run --F 32` and its `--linear` control (46 s and 26 s), `sg_merge_graphs.py run --graph DD-g3 --F 32` and its `--linear` control (6.6 min and 3.9 min). The stored fields were **not** reproduced bit for bit, and could not be: `torch.Generator(device)` seeded identically gives different random numbers on CPU and on CUDA, so a CPU rerun draws different weights and different input pairs from the original CUDA runs. What can be compared is the statistic and the verdict:

| Cell | Merging threshold, CPU rerun (95% interval) | Shipped CUDA run (95% interval) | Registered rule |
|---|---|---|---|
| MLP, F = 32 | 1.149 [1.034, 1.233] | 1.226 [1.158, 1.298] | interval excludes 0 and the value is at least 0.885: met on both |
| DD-g3, F = 32 | 1.111 [1.023, 1.252] | 1.149 [1.040, 1.220] | interval excludes 0 and the value is at least 0.885: met on both |

The intervals overlap in both cells and the verdicts agree; the point estimates differ by 0.08 (MLP) and 0.04 (DD-g3), which independent draws can give. The linear controls were run but their output was not examined in this pass. Only these commands were run in Tier 3; the other commands of Appendix M under "Commands that measure" (the width sweeps, the bipartite field and rate runs, the scale run, the initialization grid) were not re-run in this pass.

## Which paper element comes from which script

Figure and table numbers in this section are those of the camera-ready paper. Elsewhere in this repository they are those of
`SUPPLEMENT.pdf`, the long version, unless a line says otherwise.

| Camera-ready element | Script or file |
|---|---|
| Figures 1, 2 | `paper/make_figure_schematic.py` |
| Figures 3, 4, 7 (constant, width law, softsign) | `paper/make_figure_widthlaw.py` |
| Figure 5 (ReLU) | `paper/make_figure_relu.py` |
| Figure 6 (outcomes) | drawn in the paper's LaTeX source from the outcomes in Table 5; no script |
| Tables 1 and 4 (width audit) | `experiments/eg_width_audit.py`, `experiments/scaling_study.py` |
| Table 2 (known and new) | text; no script |
| Table 3 (irregular graphs) | `experiments/eh_audit.py` |
| Table 5 (the 22 predictions) | one protocol, script and result file per row, listed in `PREREG_INDEX.md`; row IDs in `PROVENANCE_CLASSES.md` |
| Table 6 (bias) | predicted: `theory/t2_bias_expansion.py --predict`; measured: `experiments/bias_scaling.py`, pooled by `experiments/eh_audit.py` |

| Elsewhere | Script or file |
|---|---|
| Four figures of `SUPPLEMENT.pdf` (width decay, forest plot, four-graph field, alignment scatter) | `paper/make_figures_revision.py` |
| Three figures of `SUPPLEMENT.pdf` (mean-field null, Conjecture 1 check, bias panel) | `paper/make_figures_2027.py` |
| Four figures of `SUPPLEMENT.pdf` (speckle, averaging, displacement, activations) | generated under `sweeps/`, copied unchanged |
| Numerical checks of Theorems 1-4 and the lemmas and propositions of Appendix C of `SUPPLEMENT.pdf` | `theory/verify_proofs.py --full` |
| Existence and uniqueness (Corollary 2, Theorem U1) illustrations | `theory/continuity_grid.py --big`, `theory/monotone_grid.py`, `theory/small_width_scan.py` |
| Width exponent against the range of widths | `theory/width_sensitivity.py` (note: `WIDTH_SENSITIVITY.md`) |
| Where each registered prediction came from | `PROVENANCE_CLASSES.md` (with `PREREG_INDEX.md`) |
| Propositions G1, G2 | no numerical script (proofs only) |

Figure check (13 Nov 2026): in a fresh environment with matplotlib 3.9.4, numpy 2.0.2, scipy 1.13.1 and networkx 3.2.1, `paper/make_figures_revision.py`, `paper/make_figures_2027.py` and `sweeps/make_final_figures.py` regenerate the width-decay, forest, sigma_b, multi-graph field and displacement figures pixel-for-pixel (at 100 dpi) as shipped before four axis labels were reworded ("boundary" to "threshold"); the reworded versions are the shipped ones. Only these scripts were run; the other figure scripts were not.

## What is not reproduced by a command

The proofs themselves (Appendix C) are read, not run; the numerical checks above test their stated inequalities. The uniqueness proof (Theorem U1 to Lemma U18) was checked by two
AI referees and is not machine-checked.
