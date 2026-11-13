# Pre-registration: power extension of the bipartite rate test to F = 2048

Committed before the run. **This extension was chosen AFTER seeing v2's direction**, and that must be
weighed when reading it. v2 (d27bc75) returned point estimates on the predicted -1 and -1/2 with the
bipartite CI excluding -1/2, but overlapping intervals, so its rule refused; a post-hoc difference of
slopes was -0.56 [-1.14, +0.01], i.e. it missed at 95% by a hair. Adding a width to a test that just
missed is exactly the move a sceptical reader should discount, so:

  * v1's and v2's verdicts stand as recorded in the paper's table, unchanged;
  * this run is reported separately as an exploratory power extension, never as "the" rate result;
  * whatever it returns, the paper's claim about the branch stays "suppressed magnitude established,
    rate not established" unless the difference test clears zero, in which case the claim becomes
    "rate supported by a post-hoc extension, not by the pre-registered design".

## Design

One new width, F = 2048, for both arms, everything else identical to v2: Q4 and rr4-n16, L = 2560,
S = 4, 32 seed groups, tanh, sigma_b = 0, node-uniform input, graph-active ray, 48-point grid
[0.995, 1 + 4*pred/100] with pred the exact chain's C_q displacement for that class and width, computed
BEFORE this run: bipartite 0.22% (theory_out/reduced_chain_true_bip2048.json), standard 2.60%
(reduced_chain_true_std2048.json). The slope is then fit over F = 256, 512, 1024, 2048.

## Decision rule

Least-squares log-log slope per arm over the four widths, 10,000-resample bootstrap over seed groups
(each width resampled independently, as in v2 and for the same reason), plus the difference of slopes.
  VOID          if either F = 2048 cell resolves fewer than 24 of 32 groups;
  SUPPORTED     if the difference of slopes (bipartite minus non-bipartite) has a 95% CI strictly
                below 0 AND the bipartite CI excludes -1/2;
  REFUTED       if the difference CI contains 0 with the bipartite point estimate above -0.75, i.e.
                the two arms look alike once power is adequate;
  INCONCLUSIVE  otherwise, which includes "difference CI still grazes 0".
