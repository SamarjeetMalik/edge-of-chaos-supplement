# Reproduction record

Moved here from the appendix of the paper. Cross-references such as `\ref{...}` point into the paper; some symbols are in LaTeX notation.

The supplement's `REPRODUCE_TIERS.md` gives the exact software versions used, a quick tier (integrity and the proof checks, minutes, no GPU) and a full tier, and a table from each figure and table to its script; in a fresh environment all $43$ proof checks pass in about two minutes. Most headline numbers come from a command below, and the other scripts the paper relies on are listed after them. The commands use the fixed seed set
$[42, 7, 13, 21, 37, 55, 71, 89]$, with $95\%$ bootstrap confidence intervals from
$10{,}000$ resamples at a fixed RNG ($4000$ for the pooled statistic of the two audits, below). The bipartite and irregular-graph runs of \S\ref{sec:measured} used a float64 CUDA port of the estimator
(`experiments/gpu_field.py`); on identical weights it agrees with the CPU reference to within $4\times10^{-15}$ in
$\chis$, and CPU and CUDA rows are never pooled within one measurement.


## Checking the proofs numerically.
 `python theory/verify_proofs.py --full` runs one check for each of the following results
(Theorems 1--4 and \ref{thm:layerlimit}(a), Lemmas L1(d), L3a--L3c (including the interlacing and trace steps of L3b), L3b$'$, L4 and \ref{lem:localize}, and Propositions \ref{prop:bound}--\ref{prop:nextorder}, \ref{prop:tradeoff} and \ref{prop:bias}), each against a
stated pass rule, on instances the proof covers and independently of the scripts that produced the paper's numbers. Other proved results, such as Theorem \ref{uq:main}, have no such check. All 43 pass
(about 35\,s on 8 CPU threads, a few minutes with `--full`). A pass shows that a displayed statement holds where it was tested, not that its proof is correct. Two checks use thresholds chosen after seeing data, as their names say; both passed again on fresh seeds in a registered re-run
(`theory/PREREG_confirm_checks.md`).


## The registration records and their limits.
 The supplement's `PREREG_INDEX.md` lists every protocol: 40
protocol files and four registrations written in script headers. Two of the 40, an input-merging test on irregular graphs (`PREREG_sg_merge_graphs.md`) and a test of the backward signal (`PREREG_sh_backward.md`), were registered during the discussion period, after the reviews and before any of their runs (Appendix \ref{app:e1}). For each it gives the SHA-256 digest of the shipped file,
every commit that touched it, the first commit that holds one of its results, and the scripts and output files. These records
have limits, and the index flags each one per file. No protocol was deposited with a registry; only the last was time-stamped by a third party before its run. Commit times come from our own machines, and a digest fixes a text, not a date. On 12 November 2026 (UTC) we obtained RFC 3161 time stamps from two authorities, and OpenTimestamps receipts, for a manifest of the digests of every file in the supplement and for the supplement's commit (the supplement's `TIMESTAMPS/` folder). They show that these files, the protocols among them, existed in that form on that date. They do not date the registrations earlier. Eight protocol files entered the
version history in one batch in early September. For six of them (the spread, identifiability and initialization tests and
their amendments) results are in the same batch, so the order of protocol and run rests on the dates written in the files.
The other two are the scale protocol and its amendment, whose reduced run was completed in November
(Appendix \ref{app:tables}). Twelve protocol files and one script-header registration have under one hour between the
registration commit and the first commit that holds a result (the shortest gaps are one and two minutes). Two were changed in or after the commit that first holds one of their results; the index says what each change
was. For one (S-g) the first runs had a code bug and were discarded without analysis, and the records cannot show that those
runs started after the registration. Seven say in their own text that the design was chosen after a related result had been
seen; the index quotes the sentence, and `PROVENANCE_CLASSES.md` sorts the predictions by origin. Outcomes are in Table \ref{tab:testsfull}, including the falsified, void and
inconclusive ones.


## Pooling and interpolation rules.
 A \emph{field} is the measured exponent on a fixed grid of gains for one draw of
the weights. A \emph{group} is the set of $S$ draws that share a group seed, and its field is the mean of their fields.

Three rules locate a crossing, and each script uses one. The early sweeps (`sweeps/sweep.py`, and
`e1_width.py`, `e2_sigma_b.py`, `e8_spread.py` and `make_field2d.py` under
`experiments/`) report the midpoint of each grid interval across which the field changes sign. They do not interpolate,
so their resolution is the grid step. The later measurements (`scaling_study.py`, `bias_scaling.py`,
`gpu_field.py` and the scripts that import its estimator, among them the bipartite runs and the two audits named below)
take the first sign change along the grid, scanning upward in the gain, and report the zero of the straight line through the
two grid points on either side of it. In `e2_corpus.py` and `e4_hub.py` the sign change must be from negative
to non-negative. The $(F, L, S)$ study and the scale run (`r1_convergence.py`, `scale_run.py`) add a gate to that rule:
a group's change from negative to non-negative counts only if some grid point below it lies more than one standard error below zero
and some grid point above it more than one standard error above, the standard error being taken over the group's $S$ draws. A group
with no such change is reported as unresolved and left out of the mean.

The \emph{per-group} statistic is the mean over groups of each group's crossing, with a percentile bootstrap over groups
($10{,}000$ resamples). The \emph{pooled} statistic of the two audits (`ef_bipartite_audit.py`,
`eg_width_audit.py`) averages the group fields first and takes the crossing of that mean field. Its interval
resamples the groups with replacement $4000$ times, averages each resample's fields, locates the crossing again, and takes
the $2.5$ and $97.5$ percentiles; resamples whose mean field has no sign change on the grid are left out. For the $F = 6$
corpus, `eg_width_audit.py` keeps the midpoint rule of the script it audits.


## An independent reimplementation (E-d; targets and pass rules fixed in `experiments/ed_reimpl.py` before any run).

Written from the paper's equations alone, it imports none of our simulation code and uses a different estimator: Benettin
averaging after a burn-in, common random numbers across a fine bracket of gains, and the root of the realization-averaged
exponent by interpolation. It also uses a different, equal-in-law weight parametrization for the MLP. Each target passes if
it lies within two standard errors (16 realization groups). Six of seven pass (table below). The bipartite target failed: $Q_4$ at $F = 256$ gave $0.29 \pm 0.14\%$ against the chain's registered $1.67\%$. Post hoc, the
failure is the statistic, not the chain (`experiments/ed_q4_posthoc.py`). A jackknife, which the registered rule used, cannot see that
instability, because dropping one group rarely moves a first sign change. The chain's variance-reduced field is smooth per seed (no seed changes sign twice), and
over $32$ seeds its crossing is $1.78\%$ $[1.71, 1.86]$ at $L = 2\times10^4$ and $1.86\%$ $[1.81, 1.92]$ at $L = 6\times10^4$, against
the $1.67\%$ from $8$ seeds that the target used (`theory/bip_chain_pooled.py`).

\begin{center}
\small\renewcommand{\arraystretch}{1.12}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}p{9.6cm}@{}}
\toprule
\textbf{Question} & \textbf{What was found} \\
\midrule
Different estimator? & Yes: Benettin averaging after a burn-in, common random numbers over a fine bracket of gains, the root of the realization-averaged exponent, and an equal-in-law weight parametrization; none of our simulation code is imported. \\
Six of seven targets? & Pass: $\chis_{\mathrm{lin}}(g_{\mathrm{lin}}) = 0$ at $F = 6$ (irregular 7-node graph) and at $F = 64$ ($-5\times10^{-5} \pm 5.5\times10^{-4}$, $-2.2\times10^{-4} \pm 1.5\times10^{-4}$); the MLP's $\Cq$ at $s = 1.147 \pm 0.019$ ($F = 64$; chain $1.150$) and $1.055 \pm 0.008$ ($F = 256$; $1.042$); rr4-n16 at $F = 256$, $7.41 \pm 1.05\%$ (chain $7.65\%$); Proposition \ref{prop:bias} at $\sbias = 0.3$, $F = 128$: $2.00 \pm 0.06\%$ against $1.95\%$. \\
The seventh? & Failed as registered: $Q_4$ at $F = 256$, $0.29 \pm 0.14\%$ against the chain's registered $1.67\%$. \\
Does a larger run resolve it? & Post hoc: with $384$ groups at $L = 60{,}000$ the network's $F\cdot2\chis$ agrees with the chain's at every gain above $0.25\%$ ($|z| \le 1.9$, differences $\le 0.013$); both fields lie within $0.02$ of zero from $0.25\%$ to about $1.6\%$, as Theorem \ref{thm:window}(i) predicts for a bipartite graph. A root located on so flat a field is ill-conditioned: the network's first sign change is at $0.25\%$ and its last near $1.6\%$, bootstrap interval $[0.19, 1.95]$. \\
Was the verdict changed? & No. The registered failure stands; the post hoc analysis explains it (the statistic, not the chain) and does not turn it into a pass. \\
\bottomrule
\end{tabular}
\end{center}


## The six checks, with their diagnostics.

\textbf{P1. Use a graph-active ray} --- never sweep $\signbr = 0$; diagnostic:
$\max\chis$ should differ across (graph, operator) cells, and on the degenerate ray it
does not. \textbf{P2. Locate before you count} --- a dimension can agree while the
location does not. \textbf{P3. Run the linear control} --- replace $\phi$ by the identity,
where $\Clin$ is exact, and require the pipeline to recover it; one that fails this is
broken independently of graphs. \textbf{P4. Put error bars on every binary call} --- this
reversed two of our own conclusions, because small magnitude is not the same as
unresolved. \textbf{P5. Gate on resolvability and report the noise null} --- below roughly
$50\%$ of the level set resolved, a dimension is not a measurement; and a per-cell gate
applied \emph{at} a zero set rejects almost everything by construction, so test that the
field is significantly negative on one side and positive on the other instead.
\textbf{P6. Report the averaging budget against a convergence curve} --- achievable
accuracy is set by $S$.


## Errors the checks caught.
 Among others: a float32 accumulation artifact of
$2.4$ that would have read as signal against a float64 truth of $10^{-9}$; a selection
effect that inflated a fit by a factor of two on re-measurement with independent seeds; a
confound that produced an apparently strong trend which vanished when the confounder was
held fixed; a plumbing failure being silently recorded as a scientific outcome; a
resolvability gate that tested whether $\chis$ differed from zero \emph{at} the crossing,
where it is near zero by construction, caught by a pilot before the run; and the
grid-dependence of the first sign change along a ray, which is why
Figure \ref{fig:fieldmain} reports a transition band. Each was found by a check written before
the result it examined.


## The fidelity gate.
Some measurement runners (for example `experiments/e1_width.py` and `e2_sigma_b.py`) assert a zero difference
from the reference field implementation before measuring. **Not every runner does**: `scaling_study.py`,
`bias_scaling.py`, `gpu_field.py`, `e1_field.py`, `eb_large_graphs.py`, `ef_bipartite_audit.py` and
`bipartite_rate_v3.py` have no such assertion. Where the assertion exists, reproducing it requires matching the
reference's operation order.

## Commands that measure.
 Grouped by kind.


```bash
# --- self-tests
python fractal_frontier.py    --selftest  # counter 0.994/1.196/1.982
python induced_boundary.py    --selftest  # 27 checks, mean-field null
python theory/epping_gp.py --selftest   # the GP criterion, validated

# --- theory checks (theory/)
python theory/certify_quenched_bound.py --full   # Conjecture 1 check
python theory/state_tangent_alignment.py --measure  # the obstruction
python theory/supermartingale_bound.py --all  # Prop 11 checks

# --- data caches
python experiments/e1_depth.py --prepare --data DIR  # MNIST cache
python experiments/se_train.py build-cifar           # CIFAR-10 cache

# --- measurements
python induced_boundary.py    --table2    # C_ind vs C_lin
python boundary_extensions.py --quick     # finite-width law, F=4..64
python experiments/e2_sigma_b.py --full  # sigma_b > 0
python experiments/e8_spread.py  --full  # the spread regression
python experiments/e1_width.py --full --graphs 24  # width sweep
python sweeps/sweep.py --only E0,E1,E3  # Prop 2, families
python sweeps/control.py  # init control (App F)
python sweeps/sweep3.py --only G1,G2,G3,G4  # 17 graphs
python experiments/e11_init.py --full  # the init null (s8)
python experiments/r1_convergence.py --full  # the (F,L,S) study
python experiments/make_field2d.py --graph BA-n16  # 2-D field
python experiments/redesign_f6.py --screen  # 200 activations at F=6
python experiments/scale_run.py             # scale run, F = 64 (CPU)
python experiments/sg_merge.py run --F 32   # also --F 128, --linear
python experiments/sg_merge_graphs.py run --graph DD-g3 --F 32 # x10
python experiments/e1_field.py chain        # bipartite field: prediction
python experiments/e1_field.py run          # bipartite field: networks
python experiments/e3b_layer.py run         # boundary layer vs the chain
python experiments/relu_edge.py             # ReLU shift
python experiments/bipartite_rate_v3.py Q4 256   # one (graph, F) cell
python experiments/ef_bipartite_audit.py run Q4 --device cuda:0 # audit
```



## Commands that analyse.
 The analyses below read those outputs rather than re-running the sweeps, and
are listed separately because the split matters for reproduction --- the measurement half
runs on a cluster, the analysis half runs anywhere:


```bash
python experiments/analyze_e11_merged.py      # init null, all arms
python experiments/analyze_init_by_arch.py    # same, by symmetry
python experiments/analyze_alignment_slack.py # r = -0.81
python experiments/analyze_r1.py              # the (F,L,S) tables
python experiments/analyze_by_size.py         # large-graph subsets
python experiments/redesign_f6.py --select    # identifiability
python experiments/width_exponent.py          # per-group fit, -0.54
python experiments/eg_width_audit.py analyze  # pooled: -0.56
python experiments/sigma_b_reanalyze.py       # sigma_b > 0 errors
python experiments/fig1_fig2_reconcile.py     # 1-D vs 2-D crossings
python experiments/wide_width.py              # F = 48..256 persistence
python experiments/noise_null.py              # D = 1.744 noise null
python experiments/mlp_control.py             # MLP, width-sweep protocol
python experiments/scaling_study.py mlp    # MLP width x depth
python experiments/scaling_study.py graphs # 8 graphs, F<=1024
python experiments/bias_scaling.py         # bias falsification
python experiments/width_models.py            # competing width laws
python theory/regular_graph_theorem.py        # Theorem 4 checks
python theory/degenerate_crossing.py          # Lemma, closure prediction
python theory/conjecture_adversarial.py       # adversarial search
python theory/continuity_grid.py --big        # grid after Cor. 2
python theory/monotone_grid.py 64             # also 256, 1024, 4096
python theory/monotone_grid.py --merge        # its summary
python theory/small_width_scan.py             # small widths
python experiments/sg_merge.py analyze        # the merging threshold
python experiments/sg_merge_graphs.py analyze # the same on graphs
python experiments/e1_field.py analyze        # bipartite field test
python experiments/e3b_layer.py analyze       # boundary layer
python experiments/bipartite_rate_v3.py --analyze  # bipartite rate
python experiments/ef_bipartite_audit.py analyze   # pooled crossings
python experiments/ef_zero_region.py          # zero regions (post hoc)
```



## Other scripts the paper relies on.
 Each is named where its result is reported, or draws a figure. In `experiments/`: `bipartite_rate.py`, `bipartite_rate_v2.py`, `e2_corpus.py`, `e2_posthoc.py`, `e2_step1_field.py`, `e2_step2_field2d.py`, `e2_step4_converge.py`, `e2_step6_e8_converge.py`, `e3_layer.py`, `e4_hub.py`, `e4b_hub.py`, `eb_large_graphs.py`, `ec_relu16_posthoc.py`, `ed_q4_posthoc.py`, `ed_reimpl.py`, `eg_chain_crosscheck.py`, `gpu_field.py`, `s2p_reservoir.py`, `sa_ntk_explore.py`, `se2_sweep.py`, `sg_ntk_explore.py`, `sh_backward.py`. In `paper/`: `make_figure_relu.py`, `make_figure_schematic.py`, `make_figure_widthlaw.py`, `make_figures_2027.py`, `make_figures_revision.py`. In `sweeps/`: `make_figures.py`, `make_final_figures.py`, `make_sweep_figures.py`. In `theory/`: `bip_chain_pooled.py`, `bipartite_estimator.py`, `bipartite_rate_estimator.py`, `corrected_quenched_bound.py`, `t2_bias_expansion.py`, `t3_ratio_step.py`, `t3_ratio_visited.py`, `t3_tradeoff.py`, `tc_diagnose.py`, `verify_proofs.py`.


## Notes on running them.
 A layout note, so the commands above are runnable rather than merely
nominal: `e11_init.py` was executed in three shards, whose records are collected
into one directory that the two `analyze_*` scripts above read; a single
`--full` invocation writes one shard, not that collected layout. Likewise `bipartite_rate_v3.py` itself ran only
the $F = 2048$ cells and reads the narrower ones from the stored output of its predecessor; the listed $F = 256$ cell reproduces that
stored row exactly. The commands added for the revision were each run from the supplement on the machine that produced the stored
outputs. The exception is the pair for the graph merging test, registered last: its cells were run once, on that machine, from the registered script; they were re-run once on a CPU (13 November, different random draws, same verdict; `REPRODUCE_TIERS.md`), and its analysis was re-run from the supplement and is identical. The scale run, the boundary-layer replication (all $640$ per-seed files), the bipartite field test (all $24$ field files), the ReLU
measurement, the audit fields of one graph and that bipartite cell came back identical to the stored values; the merging runs are identical when given the original MNIST
cache, and agree in both merging thresholds to three decimals when the cache is rebuilt (it differs from the original by $5\times10^{-13}$).
The two commands of the interpolated width study (`scaling_study.py mlp` and `graphs`) were instead rerun from scratch on a second machine,
with the stored files removed: all $29$ graph cells and $27$ of the $28$ MLP cells came back identical. The exception is the MLP cell at $F = 2048$. Its stored
value, $2.73\%$ $[2.00, 3.80]$, was produced with $S = 8$ and a grid ending at $1.35$ times the baseline, and it is reproduced exactly with those settings; the job line in
the submitted script had $S = 4$ and $1.25$, which gives $2.68\%$ $[1.94, 3.55]$, and is corrected to the stored settings. The stored files also stopped one registered linear-control cell short each (MLP, $F = 1024$,
$L = 2560$; IMDB-BINARY-g5, $F = 1024$); the reruns give $-0.01\%$ $[-0.03, +0.01]$ and $-0.02\%$ $[-0.06, +0.02]$ for them, and the two cells are appended to the stored files, marked as added. The paper prints the stored $F = 2048$ value
($2.7$, per group, in the width-audit table of Appendix \ref{app:tables}); the two control cells are new and enter no printed number.


## Which raw outputs are shipped.
 For each measurement the supplement holds either the per-realization \emph{fields} (the measured
exponent at every grid point, for every seed group and every weight draw) or, for the earliest runs, only each seed group's crossing.
Fields are shipped for every cell of Table \ref{tab:width} (`theory_out/eg_audit/`, $153$ files: the width audit of
Appendix \ref{app:tables} re-measured each MLP, eight-graph and corpus cell and stored its fields); for the bias, softsign, large-width,
activation and bipartite-rate cells (`eh_audit/`, `eh_audit_cpu/`); for the bipartite crossing tests
(`ef_audit_*.npz`); for the ReLU and GELU controls and the larger graphs (`ec_audit/`, `eb_audit/`); for the
bipartite field test (`e1_field/`); and for the merging runs (`sg_merge_*.npz`, and `sg_merge_graphs/` for the graph version). The boundary-layer and reservoir tests
ship one file per seed, and the initialization grid one row per training run (`e11_merge/`). Only per-group crossings are stored for
the first runs of the interpolated width study, of the softsign prefactor and of the bipartite rate (`iclr_out/*.jsonl`) and for the
registered run at $F = 64$ (`iclr_out/scale_run/cells.jsonl`). Most of those cells were re-measured with fields in the audits just
listed; the registered run at $F = 64$ was not.


## Data.
 The benchmark graphs used for the displacement measurements are
embedded as `graph6` strings, so that pipeline requires no data files. The
initialization experiment of \S\ref{sec:protocol} is the exception: it trains on eight
TU benchmark collections \citep{morris2020tudataset}, which must be present locally in
the standard TU layout (`DS_A.txt`, `DS_graph_indicator.txt`, `DS_graph_labels.txt`); absent datasets are skipped with a printed notice. The merging and depth tests of Appendix \ref{app:e1} read a 64-component PCA of MNIST. The \texttt{-{}-prepare} command above builds it once from the four MNIST IDX files in `DIR` (cache 36\,MB, not in the supplement). The training test reads the same projection of CIFAR-10, built by `build-cifar` from `data/cifar10/cifar-10-python.tar.gz` (cache 31\,MB, not in the supplement). Both caches, rebuilt for the revision, equal the originals to within $10^{-12}$.


## Figures.
 All twenty figures regenerate, and none is hand-edited: eighteen from scripts, and two (the mechanism figure and one appendix panel) drawn by \LaTeX{} from values in the source. Figures \ref{fig:schematic} and \ref{fig:profile} come from `paper/make_figure_schematic.py`; Figure \ref{fig:constant} and the width-law figure from `paper/make_figure_widthlaw.py`; the ReLU panel of Figure \ref{fig:widthlaw} from `paper/make_figure_relu.py`. Four appendix figures (width decay, initialization forest plot, four-graph field, alignment scatter) come from `paper/make_figures_revision.py`, and three (mean-field null, check of Conjecture 1, $\sbias$ panel) from `paper/make_figures_2027.py`. The remaining four are generated under `sweeps/` (`make_figures.py`, `make_sweep_figures.py`, `make_final_figures.py`) and copied unchanged.

