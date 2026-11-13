# PREREG T3 — is the Perron-weighted quenched bound valid? (2026-09-23)

**Committed with `theory/t3_perron_test.py` before it is run.** Seeds 5000–5511 have never been used.

## Candidate (from the exploratory probe, `theory/t3_weighted_probe.py`, 1e13e1e)
On an irregular graph, with m_i the late-layer E[φ'(Z_i·)²] at node i and e the Perron vector of A,

  χ*_tanh ≤ χ*_lin + ½ log Σ_i e_i² m_i .

This is sharper than the certified conjecture, which averages m_i uniformly. The probe found it unviolated on 20
graphs but within ~1 SE of zero on stars. This test tries to break it where it is tightest.

## Graphs (fixed)
From `e8_out/e8_corpus.json`: star-n16, star-n40, doublestar-24-24, ENZYMES-g5, NCI1-g2, ba-n48-m1, randtree-n48
(the 7 with the smallest |slack| in the probe), plus **star-n64** (`networkx.star_graph(63)`, new; the Perron
vector puts mass 1/2 on the hub, the extreme case).

## Protocol
The probe's estimator unchanged (`t3_weighted_probe.run`): σ_s = 1.5, graph-active ray σ_n = 1/(2μ), F = 6, L = 160,
H⁰ = ones, random unit tangent, tanh and identity on the SAME weight draws (paired by seed). 512 realizations per graph.
Per seed: slack = (χ_tanh − χ_lin) − ½ log m_per, with m_per = Σ_i e_i² m̄_i and m̄_i pooled over all seeds and late
layers. Its sampling error is negligible next to that of the χ difference, which the SE covers.

## Decision rule
Per graph, a two-sided 99.375% CI (Bonferroni over 8 graphs, z = 2.73) for the mean slack.
- **FALSIFIED** if any graph's CI lies entirely **above** 0.
- **SUPPORTED** otherwise. Graphs whose CI contains 0 are reported as **tight**.
Power: SE ≈ 0.003 at S = 512, so a violation of about +0.008 or larger would be detected.

## Secondary (no verdict)
The tangent-weighted and uniform forms on the same runs.
