# From Double Root to Square Root: The Finite-Width Edge of Chaos in MLPs and Non-Bipartite Uniform-Input Regular Graphs

Samarjeet Malik, ICLR 2027.


Code, measured outputs and supplementary material for the paper.

**Proofs:** [`SUPPLEMENT.pdf`](SUPPLEMENT.pdf) holds every proof in full, the experimental records and the supplementary notes the paper cites. Theorem, proposition and lemma numbers are the same as in the paper.

**Updates (December 2026).** Conjecture 1 is stated for connected non-bipartite graphs at gains close enough to the
linear threshold; the wider statement does not hold (`theory/conjecture_counterexample.c`, `theory/conjecture_graphs.c`).
The first page of `SUPPLEMENT.pdf` lists the other updates; where the older pages differ, the camera-ready paper applies.

For the code, start with the first three files below; you do not need to open the data folders.

1. `corrections/README.txt`: environment and how to run.
2. `REPRODUCE_TIERS.md`: a quick tier (minutes, no GPU), a full tier, and which script makes each figure and main table.
3. `PREREG_INDEX.md`: every written protocol, its amendments, its results, and what its date can and cannot show.
4. `REPRODUCTION.md`: every command, the pooling rules and the notes on re-running (moved here from the paper's appendix). Some older files call it "Appendix M".

| Folder | What it holds | Files |
|---|---|---|
| `theory/` | proof checks and exact-model computations (`verify_proofs.py` is the check suite) | 56 |
| `experiments/` | measurement runners, their protocols (`PREREG_*.md`) and result notes (`RESULT_*.md`) | 172 |
| `theory_out/` | outputs of both, mostly one JSON file per seed, graph and width, so that pooled numbers can be recomputed; indexed in `theory_out/README.md` | 2467 |
| `iclr_out/` | outputs of the full-network width and graph runs | 135 |
| `e1_out/ e2_out/ e8_out/ e11_merge/ r1_out/ w4_out/` | outputs of individual studies | 18 |
| `sweeps/` | earlier sweeps and their figure scripts | 19 |
| `paper/`, `log_paper/` | figure scripts | 6 |
| `TIMESTAMPS/` | dated records for the protocols | 134 |

The large number of JSON files is the raw per-run output. You do not need to read them: each analysis command in `REPRODUCTION.md`
reads the ones it needs.

## Code comments edited after the time-stamped record

Comments and docstrings in the Python files were later rewritten for readability. No code changed: each file parses to the same syntax tree once docstrings are set aside. The hashes in `TIMESTAMPS/` refer to the original files, which are kept at the tag `timestamped-record`. To verify the record:

```
git checkout timestamped-record
bash TIMESTAMPS/verify.sh
```

## Corrections made after the time-stamped record

The original files are left unchanged. Newer versions are in `corrections/`:

- `README.txt`: the original gives the submission title and calls `REPRODUCTION.md` "Appendix M of the paper".
- `degenerate_crossing.json`: the original predates a fix to the softsign quadrature in `theory/degenerate_crossing.py` (it gives c_phi = 5.58 for softsign; the current code gives 0.101).
- `e3b_layer_analysis.json`: same estimates and verdicts; bootstrap interval ends differ because input files are now read in sorted order.

On a different machine `theory_out/regular_graph_theorem.json` regenerates with differences up to 0.0067 in chi at large gain. All 48 cells still satisfy the bound.

## Licence

The code and outputs are released under the MIT licence (`LICENSE`). Benchmark graphs taken from the TU collections (Morris et al., 2020), embedded as `graph6` strings, remain under the terms of their sources.
