# E1 result: field-level bipartite test (registered 3ebdff3). Verdict: SUPPORTED

Run on 192 groups per cell, L = 4×10⁴ after a 5000-layer burn-in, host CPUs, 2026-09-24 19:40–22:50.
B is the band mean of F·2χ̂ over s ∈ {0.30, 0.45, 0.60, 0.75, 0.90}.

## Regular pairs R1 (Q5 / rr5-n32), R2 (dc-rr3-n16 / rr3-n32) and R3 (dc-rr4-n16 / rr4-n32)

| F | B bipartite | B non-bipartite | gap [95% CI] | chain B (registered) | chain gap |
|---|---|---|---|---|---|
| 128 | +0.167 ± 0.007 | −0.616 ± 0.006 | 0.783 [0.765, 0.801] | +0.162 / −0.625 | 0.787 |
| 256 | +0.228 ± 0.010 | −0.614 ± 0.008 | 0.842 [0.819, 0.867] | +0.230 / −0.611 | 0.841 |
| 512 | +0.278 ± 0.013 | −0.604 ± 0.012 | 0.883 [0.846, 0.921] | +0.277 / −0.599 | 0.876 |

The table shows R3; R1 and R2 agree to the third decimal.

- **Rule 1** (network within 3 SE + 0.05 of the chain): passes at every cell. The actual agreement is within about 1 SE.
- **Rule 2** (gap CI above 0.5): passes at every cell. The gap rises toward the leading-order 1, as the chain predicts.

**Caveat, which the pre-registration should have foreseen.** With node-uniform input on the graph-active ray (σ_n d = 1/2),
every d-regular graph reduces exactly to the same two blocks:
- the +d block is the MLP recursion;
- the −d block is the same recursion with correlation β.

That is the paper's own block reduction (Appendix "regular"). With the registered common seeds, R1, R2 and R3 therefore
replicate one test. They are not three independent tests; only the transient from the initial tangent differs. The verdict
stands as registered, and the paper must say this.

## Irregular pair I1 (tree-n32 / the same tree with a triangle): the secondary rule

| F | B bipartite | B non-bipartite | gap [95% CI] |
|---|---|---|---|
| 128 | −0.171 ± 0.003 | −0.669 ± 0.005 | 0.498 [0.486, 0.509] |
| 256 | −0.147 ± 0.005 | −0.709 ± 0.007 | 0.562 [0.544, 0.580] |
| 512 | −0.110 ± 0.007 | −0.672 ± 0.013 | 0.563 [0.535, 0.592] |

**Rule 3** (gap CI excludes 0 at F = 512): passes. This is the genuinely new information. On an irregular graph the
bipartite field is negative (unlike the regular bipartite +s²), but it stays about 0.5–0.56 above its non-bipartite partner,
and the gap is not closing with F.

## Note

The first `analyze` call printed this verdict and then crashed writing the JSON (a numpy bool was not serializable). The
fix touches serialization only. The re-run is deterministic and printed identical numbers.
