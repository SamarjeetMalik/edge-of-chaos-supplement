# Result: S3 (Jacobian at initialization), exploratory Stage A: **NO-GO, not registered**

Plan (`paper/PLAN_2028_SCORE_v2.md`, S3): "register only if the exploratory curve shows it", meaning a sharp change at x = ½ that sharpens with F.
Runner: `experiments/s3_jacobian.py` (random tanh MLP, σ_b = 0; burn-in 50F; then L = 2F layers). F ∈ {64, 256}, 12 values of x, 16 seeds.
Data: `theory_out/s3_jacobian.json`. Run on 2026-09-25.

**What it shows**
1. **Stable rank** ‖J‖_F²/‖J‖₂² of the depth-ℓ Jacobian falls from about 2.5 (ℓ = F/4) to about 1.1–1.3 (ℓ = 2F) **identically at every x**,
   at both widths. It is set by the linear Lyapunov gaps (O(1/F) per layer) and **does not see x = ½**. This is the rank-collapse
   observable the plan proposed, and it shows nothing.
2. **The top left-singular vector's alignment with the state** follows Theorem 5 above x = ½: 0.25, 0.18 and 0.12 at x = 2, 3 and 4
   (F = 256, ℓ = 2F), against 1/(2x) = 0.25, 0.17 and 0.125. Below x = ½ it plateaus at 0.5–0.65 rather than reaching 1, because 2F layers
   is too short to reach the corner (η grows by about ½ per F layers). This is Theorem 5 re-measured on networks, which E3 and E3b already
   cover; it is not a new property that practitioners use.
3. The single-tangent ρ² was averaged over a window that starts from a fresh random tangent, so it is transient-dominated (0.3–0.5 at
   every x < 1). This is a design flaw of the exploratory script; see 2.

**Verdict: NO-GO.** No sharp change at x = ½ in a Jacobian quantity beyond what Theorem 5 already states. S3 is not registered, and
significance stays at 8. (Operational note: the first launch oversubscribed the shared server with BLAS threads. It was killed and
re-run with one thread per process; the numbers above are from the clean re-run.)
