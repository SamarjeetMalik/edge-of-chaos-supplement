# AMENDMENT 1 to PREREG_identifiability.md — Family II is infeasible, and that is a result

**Written 2026-08-15, after the design stage, BEFORE any `chi*` is measured.**

`experiments/PREREG_identifiability.md` is closed and unedited. Its gates are unchanged.
This amendment records a feasibility fact discovered while constructing the families, and
adjusts what the test can decide accordingly.

Evidence: `experiments/identifiability.py --reach`, `w4_out/identifiability_reach.json`.
**That probe reads no `chi*` whatsoever** — it imports the mean-field solver from
`induced_boundary.py` and evaluates activation statistics only.

---

## 1. What the design stage found

| Family | target | achieved | verdict |
|---|---|---|---|
| **I** — matched `E[phi'^2]` (+-0.5%), spread `CV` | CV spread >= 0.15 | **0.2214** at `E = 0.4416` | **CONSTRUCTED** |
| **II** — matched `CV` (+-2%), spread `E[phi'^2]` | E spread >= 0.05 | **0.0341** (best over all CV bands) | **INFEASIBLE** |

Union decorrelation (PREREG V2): `corr(E, CV) = +0.538` over the 10 constructed
activations, against `+0.983` for the five natural ones. The confound is broken.

## 2. Family II is not a failed search. It is an infeasible target.

Probed over **4562 mixtures**, 2–4 components, scales spanning `0.05 .. 80` — from
activations that saturate almost immediately to ones that are effectively linear across
the entire state range:

```
reachable E[phi'^2]  =  0.4149 .. 0.4688     (total span 0.0539)
best E-spread inside any +-2% CV band  =  0.0341     (required: 0.05)
```

The requirement exceeds two thirds of the *entire reachable range* of `E[phi'^2]` on the
admissible class, at a fixed operating point.

**The mechanism is the self-consistency itself.** At fixed `g`, the induced law solves
`q* = g E[phi(sqrt(q*) xi)^2]`. Make `phi` more saturating and `q*` shrinks, which pushes
the state back toward the origin where `phi' ~ 1`; make it flatter and `q*` grows, which
pushes the state out to where `phi'` is small. The fixed point **absorbs** the change and
pins `E[phi'^2]` into a narrow band. This is a property of the operating point, not of
the parametrization.

Consistent check: the five *natural* activations of Table 5 span only **0.0419** in mean
field and **0.0299** as measured. Both are below the 0.05 the pre-registration demanded.

**The 0.05 threshold was set without a reachability check. That was my error, and it is
recorded here rather than quietly relaxed.** Loosening it now to make Family II pass is
exactly the "rescue rather than test" move that PREREG s.7 forbids, and it is not done.

## 3. What Family I alone can and cannot decide

Family I is a **controlled experiment on `CV` with `E[phi'^2]` held fixed to +-0.5%**
while `CV` spans `0.174 .. 0.395` — a range comparable to the `0.260 .. 0.470` observed
across the five natural activations. It is therefore decisive for the primary question,
in both directions:

| Family I outcome | Conclusion |
|---|---|
| `chi*` **varies** (disjoint CIs between extremes) | `CV[phi']` drives `chi*` **at fixed `E[phi'^2]`**. Report section 7.1's stated preference for `E[phi'^2]` is refuted. |
| `chi*` **flat** (overlapping CIs, with the achieved resolution reported) | `CV[phi']` does **not** drive `chi*` at fixed `E[phi'^2]`. Since `E` is the only other candidate on the table and it is held fixed here, this is positive evidence for `E[phi'^2]` — but see the limitation below. |

**Limitation, stated now rather than discovered by a reviewer.** Without Family II we
cannot run the converse experiment, so a flat Family I supports `E[phi'^2]` only
*relative to the two-candidate hypothesis space that Table 5 sets up*. It does not exclude
a third statistic neither column captures. The paper must say this in those words.

**And the infeasibility is itself reportable**: at a fixed operating point, the induced
state law confines `E[phi'^2]` to a span of ~0.054 across the whole admissible odd
activation class. That is why `E[phi'^2]` looks like such a good predictor in Table 5 —
it barely moves, so small changes in it accompany large changes in `chi*`. Worth a remark
in the paper regardless of how Family I comes out.

## 4. Amended plan

- **Run Family I.** Gates, tolerances and the disjoint-CI criterion are unchanged.
- **Report Family II as infeasible**, with the reachability numbers above, not as void
  and not as a failure to construct.
- **Do not** loosen `MIN_E_SPREAD`, add a third family, or change the operating point to
  widen the reachable range. Changing `g` would break comparability with Table 5, which
  is the entire point of matching that operating point; if it is ever explored, it is
  labelled exploratory and reported separately.
- Verification order is unchanged from PREREG s.3: re-measure `E[phi'^2]` and `CV` at
  `F = 6` from the **measured** state law, re-check V1/V2 there, then measure `chi*` with
  8 seed-groups and bootstrap CIs (E10 on the cluster).

## 5. Outstanding risk

Family I was designed under mean field, which is biased at `F = 6` (`E` low by ~0.045,
`CV` high by ~0.06, though all rank orderings are preserved). **If the `F = 6`
re-measurement shows `E[phi'^2]` is not in fact matched to +-0.5% across Family I, the
family is void under V1** and must be reported as such — the matching is the whole
experiment. That check happens before any `chi*` is read.
