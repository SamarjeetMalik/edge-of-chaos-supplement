#!/usr/bin/env python3
"""
E11 / W7 -- does initializing at the corrected boundary let a deep GNN escape collapse?

Pre-registration: experiments/PREREG_init.md, written first. Read s.0 before touching
this -- it records two defects in the original plan that this runner is built around:

  1. The plan's `C_ind`-init arm is DEGENERATE. C_ind was refuted at sigma_b = 0
     (g_crit = nan, C_ind == C_lin), so that arm is literally the C_lin arm. It is
     replaced by arm 3, the MEASURED-boundary init.
  2. The planned outcome has ZERO VARIANCE across the planned depth grid. At GIN/MUTAG/
     L=8 all 8 seeds return exactly the majority-class rate, sd = 0.0000. So the outcome
     here is ESCAPE FROM THE FLOOR (accuracy minus majority-class rate), not a continuous
     accuracy comparison, and >= 150 epochs is mandatory -- at 40 epochs even L = 2 sits
     at the floor and depth is confounded with optimisation.

THE NULL IS SOMEONE ELSE'S THEOREM. DeZoort & Hanin (arXiv:2306.11668) prove that in
finite-width vanilla GNNs with a FIXED aggregation operator, oversmoothing is unavoidable
at large depth REGARDLESS OF INITIALIZATION. If no arm escapes, we replicated a theorem
rather than found a null, and the paper must say so. That is why arm 6 (residual
aggregation) is mandatory: it is the condition under which their theorem permits escape.

ARM STATUS.
  * DeZoort & Hanin (arm 5) is IMPLEMENTED from their eq. (9), read from the paper:
    weight variance = 2 / (fan-in * lambda_1(P)^2). Their C_W = 2 corresponds to it once
    P is normalized to lambda_1(P) = 1. SCOPE: ReLU-only derivation, so it is applied
    here outside its scope and must be reported that way.
  * Epping et al. (arm 4) is NOW IMPLEMENTED, in theory/epping_gp.py. It was held out
    while the only options were a constant to copy (there is none -- their threshold is
    graph-dependent) or a hand-rolled approximation (a fabricated baseline). Their GP
    recursion is now implemented against their numbered equations and validated: the
    complete-graph reduction and the eq. (20) eigenvalue route agree to 3e-13, and both
    reproduce the coefficients in the authors' released code.
    NOTE FOR ANYONE READING THEIR PAPER ALONGSIDE THIS: the printed complete-graph
    coefficients (35)-(38) are WRONG -- they violate the identity their own eq. (19)
    forces, g_a + g_c = h_a + h_c = sigma_w^2, and give critical values up to 46x off.
    Their released code is correct and is what we follow; the manuscript has typos.
    Two choices are OURS and are reported as such: the smoothing parameter g = 0.3 (they
    sweep it and prescribe none), and the row-stochastic-operator scope mismatch against
    the (A + I) this network trains with -- the same kind of out-of-scope application as
    arm 5, and it must be reported the same way.

Usage:
    python experiments/e11_init.py --selftest
    python experiments/e11_init.py --primary            # the 1 primary cell, ~48 runs
    python experiments/e11_init.py --full --procs 72    # the cluster: 4608 runs
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU", ""))

import numpy as np
import networkx as nx
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "theory"))   # epping_gp, for the Epping arm

import experiments.trained_vignette as tv  # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
EPOCHS_MIN = 150                      # PREREG s.0: 40 under-trains every depth
PRIMARY = dict(dataset="MUTAG", arch="gin", L=8, d=32, epochs=EPOCHS_MIN)
DEPTHS = [8, 16, 32, 64]
ARCHS = ["gin", "gcn", "sage"]
MEASURED_DISPLACEMENT = 1.75          # mean measured crossing / C_lin (report Table 2)


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------
def rho_bar(data, cap=300):
    """Mean spectral radius of (A + I) over the dataset.

    This is the operator GIN applies, and only GIN. GCN applies
    D^-1/2 (A+I) D^-1/2 and SAGE applies I + D^-1 A, so for those two arms the
    scale is Prop. 1's prescription evaluated on a stand-in operator -- the same
    kind of out-of-derivation transfer as the DeZoort-Hanin and Epping arms, and
    reported as such. SAGE is additionally non-symmetric, i.e. outside Prop. 1's
    hypothesis altogether; eigvalsh below is the symmetric solver and is correct
    for A+I regardless, since A+I is what it is handed.

    experiments/analyze_init_by_arch.py splits the pre-registered null along that
    scope boundary: it holds on both sides (symmetric -0.0039 [-0.0099, +0.0025],
    non-symmetric -0.0002 [-0.0062, +0.0065]), so the mismatch does not drive it.
    """
    vals = []
    for G, _ in data[:cap]:
        A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
        vals.append(float(np.max(np.abs(np.linalg.eigvalsh(A + np.eye(A.shape[0]))))))
    return float(np.mean(vals))


EPPING_G = 0.3          # their eq. (6) smoothing parameter; see epping_sw2 below
EPPING_MAX_N = 20       # eq (20) builds an N^2 x N^2 operator: keep it tractable
EPPING_SAMPLE = 8       # graphs averaged per dataset
_EPPING_CACHE = {}


def epping_sw2(data, g=EPPING_G, key=None):
    """Epping et al.'s critical weight variance, averaged over a sample of the dataset.

    Implemented in theory/epping_gp.py against their numbered equations and validated
    there (their complete-graph reduction and the eq. (20) eigenvalue route agree to
    3e-13, and both reproduce the authors' released coefficients). This is their
    criterion, not an approximation of it.

    TWO CHOICES THAT ARE OURS, NOT THEIRS, AND MUST BE REPORTED AS SUCH:

      * g. Their operator (6) A = I - (g/d_max)(D - Adj) carries a free smoothing
        parameter. They sweep it; they do not prescribe one for an arbitrary graph
        (Cora uses 0.9, the CSBM figure 0.3). We fix g = 0.3 and state it. The
        criterion is strongly g-dependent -- on the complete graph at N = 20 it runs
        from 1.99 at g = 0.05 to 636 at g = 0.7 -- so this choice matters.

      * Sample and size cap. Eq (20) diagonalises an N^2 x N^2 operator, so it is
        O(N^6); we average over the first EPPING_SAMPLE graphs with N <= EPPING_MAX_N.
        The paper hits the same wall and falls back to thresholding mu for Cora.

    Returns nan if no graph in the sample is small enough, which the caller must
    treat as "arm not runnable here" rather than silently substituting a number.
    """
    if key is not None and key in _EPPING_CACHE:
        return _EPPING_CACHE[key]
    from epping_gp import sigma_w_sq_crit                       # noqa: E402
    vals = []
    for G, _ in data:
        A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
        if A.shape[0] > EPPING_MAX_N or A.shape[0] < 3:
            continue
        v = sigma_w_sq_crit(A, g)
        if np.isfinite(v):
            vals.append(v)
        if len(vals) >= EPPING_SAMPLE:
            break
    out = float(np.mean(vals)) if vals else float("nan")
    if key is not None:
        _EPPING_CACHE[key] = out
    return out


def arm_scale(arm, rb, d, esw2=None):
    """Weight std for each arm. Returns None for 'use the module default' (Kaiming).

    MODELLING ASSUMPTION, stated because it is not an identity: the boundary is measured
    in the two-weight (sigma_s, sigma_n) parametrisation on the graph-active ray, while
    the trained network here has a single weight scale against the operator (A + I).
    The bridge used -- following experiments/edge_of_chaos_init.py -- is
    sigma_w^2 = regime / rho_bar(A+I)^2. Arm 3 carries the measured displacement through
    as a factor on sigma_w^2. If a reviewer challenges the bridge, that is fair; report
    it as an assumption, not as a derivation.
    """
    if arm == "kaiming":
        return None
    if arm == "c_lin":                       # criticality of the linearised system
        return float(np.sqrt(1.0 / rb ** 2 / d))
    if arm in ("measured", "residual"):      # the boundary we actually measured
        return float(np.sqrt(MEASURED_DISPLACEMENT ** 2 / rb ** 2 / d))
    if arm == "dezoort_hanin":
        # arXiv:2306.11668 eq. (9): weight variance = 2 / (fan-in * lambda_1(P)^2),
        # lambda_1(P) the largest eigenvalue of the aggregation operator. Their C_W = 2
        # corresponds to this once P is normalized so lambda_1(P) = 1; they note that
        # dropping the lambda_1(P)^2 term makes activations and gradients grow or decay
        # like lambda_1(P)^depth. Read from the paper, not guessed.
        #
        # SCOPE CAVEAT, must be reported: their derivation is ReLU-only. For ReLU
        # E[phi'^2] = 1/2 and the factor 2 compensates exactly; for an odd phi with
        # phi'(0) = 1 it does not, so this arm is a ReLU prescription applied outside
        # its derivation, and lands at exactly 2x the C_lin scale here.
        return float(np.sqrt(2.0 / (d * rb ** 2)))
    if arm == "epping":
        # Their eq. (20) threshold, computed per dataset by epping_sw2() from the GP
        # recursion in theory/epping_gp.py. There is no constant to copy -- the value
        # depends on the graph -- so the caller must supply it.
        #
        # SCOPE CAVEAT, must be reported alongside the DeZoort-Hanin one: their
        # derivation assumes a ROW-STOCHASTIC shift operator (their eq. 6), which is
        # what makes the constant-covariance state an exact fixed point and hence
        # what makes eq. (20) well posed. The network trained here applies (A + I),
        # which is not row-stochastic and has spectral radius rb, not 1. We therefore
        # carry their sigma_w^2 across by the same rho_bar bridge every other arm
        # uses -- their operator is normalised to radius 1, ours is not. They
        # explicitly flag that for non-row-stochastic operators "the equilibrium may
        # look different in detail", so this is their prescription applied outside
        # its derivation, exactly as arm 5 is.
        if esw2 is None or not np.isfinite(esw2):
            raise ValueError(
                "epping arm needs its per-dataset sigma_w^2 from epping_sw2(data); "
                "it is graph-dependent, so there is no constant to fall back on.")
        return float(np.sqrt(esw2 / rb ** 2 / d))
    raise ValueError(arm)


ARMS = ["kaiming", "c_lin", "measured", "epping", "dezoort_hanin", "residual"]
ARMS_IMPLEMENTED = ["kaiming", "c_lin", "measured", "dezoort_hanin", "residual",
                    "epping"]


class ResidualMPNN(tv.MPNN):
    """MPNN with DeZoort & Hanin's residual aggregation (1-t)I + tP, eq. (13),
    P = symmetric degree-normalized adjacency WITH self-loops.

    Subclassed rather than patched into trained_vignette.MPNN, which is canonical.

    BUG THIS FIXES: the first version of this runner defined residual_operator() but
    never used it -- `run_cell` built a plain MPNN, so the "residual" arm was the
    "measured" arm under another name and the two produced byte-identical per-seed
    accuracies. That would have been reported as 2/4 arms escaping when only 1 did.
    """
    res_t = 0.5

    def _prop(self, A):
        n = A.shape[0]
        At = A + torch.eye(n, device=A.device)
        dh = At.sum(1).clamp(min=1.0).pow(-0.5)
        P = dh.unsqueeze(1) * At * dh.unsqueeze(0)
        R = (1.0 - self.res_t) * torch.eye(n, device=A.device) + self.res_t * P
        return lambda X: R @ X


def apply_init(model, std):
    if std is None:
        return                                # module default (Kaiming)
    for lin in model.layers:
        nn.init.normal_(lin.weight, 0.0, std)
        nn.init.zeros_(lin.bias)


# ---------------------------------------------------------------------------
# outcome + diagnostics
# ---------------------------------------------------------------------------
def majority_rate(data):
    ys = [y for _, y in data]
    return max(ys.count(c) for c in set(ys)) / len(ys)


def effective_rank(H, eps=1e-12):
    """exp(entropy of the normalized singular-value spectrum). PREREG s.5: this is the
    PRIMARY oversmoothing diagnostic, not Dirichlet energy -- Zhang et al. (ICLR 2026)
    show energy metrics fail to track oversmoothing in realistic settings."""
    H = np.asarray(H, dtype=np.float64)       # float64: PREREG V3
    s = np.linalg.svd(H, compute_uv=False)
    s = s[s > eps]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def dirichlet_energy(H, A):
    """Reported ALONGSIDE effective rank, for comparability with the prior literature
    only. If the two diagnostics disagree, report the disagreement -- do not pick."""
    H = np.asarray(H, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    d = A.sum(1)
    L = np.diag(d) - A
    return float(np.trace(H.T @ L @ H))


def residual_operator(A, t=0.5):
    """(1 - t) I + t P -- DeZoort & Hanin eq. (13), the condition under which their
    theorem PERMITS escape from otherwise-unavoidable oversmoothing.

    P is the SYMMETRIC degree-normalized adjacency WITH SELF-LOOPS, per their Figure 3
    caption: P = D^-1/2 (A + I) D^-1/2 with D = diag(rowsum(A + I)). An earlier version
    of this used the random-walk normalization D^-1 A, which is a different operator.
    """
    n = A.shape[0]
    Ai = A + np.eye(n)
    dg = np.maximum(Ai.sum(1), 1e-12)
    Dm = np.diag(dg ** -0.5)
    P = Dm @ Ai @ Dm
    return (1 - t) * np.eye(n) + t * P


def run_cell(data, arm, arch, L, d, epochs, seed, rb, esw2=None):  # arm selects the class
    torch.manual_seed(seed)
    np.random.seed(seed)
    ncls = len({y for _, y in data})
    cls = ResidualMPNN if arm == "residual" else tv.MPNN
    model = cls(d, L, ncls, arch=arch).to(tv.DEVICE)
    apply_init(model, arm_scale(arm, rb, d, esw2))
    accs = tv.train(model, data, d, epochs=epochs)
    a = accs[-1] if isinstance(accs, (list, tuple, np.ndarray)) else accs
    a = float(a)
    if not np.isfinite(a):
        return dict(acc=float("nan"), infeasible=True)     # PREREG V2
    return dict(acc=a, infeasible=False)


def boot(v, n_boot=10000, seed=0):
    v = np.asarray(v, dtype=np.float64)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))



# ---------------------------------------------------------------------------
# the full grid
# ---------------------------------------------------------------------------
TU = ["MUTAG", "PTC_MR", "ENZYMES", "PROTEINS", "NCI1", "IMDB-BINARY", "IMDB-MULTI", "DD"]


def _job(spec):
    """One (dataset, arch, L, arm, seed) run. Returns a record, or None if the arm
    refuses to run (e.g. the deliberately-unimplemented Epping arm)."""
    ds, arch, L, arm, seed, d, epochs, floor, rb, esw2 = spec
    # ONE THREAD PER WORKER. PyTorch defaults to ~one intra-op thread per core, so N
    # worker processes each spawn ~N_cores threads. Launched with 72 workers on a
    # 223-core shared box this produced a load average of 5939 and completed ZERO cells
    # in seven minutes -- pure thread thrash, and it degraded the machine for 26 other
    # users. Parallelism here belongs to the process pool, not to BLAS.
    torch.set_num_threads(1)
    # Load in the WORKER, memoised per process. Relying on the parent's _CACHE only
    # works under fork; under Windows spawn the workers start empty and every cell
    # failed with "'NoneType' object is not iterable". the cluster is Linux, but a runner that
    # silently depends on the start method is a trap.
    data = _CACHE.get(ds)
    if data is None:
        data = tv.load_tu(os.path.join(_ROOT, "_tudata", ds))
        _CACHE[ds] = data
    # esw2 arrives in the spec, resolved once in the parent (see full()), so the
    # O(N^6) eq. (20) solve is not repeated in every worker.
    try:
        r = run_cell(data, arm, arch, L, d, epochs, seed, rb, esw2)
    except NotImplementedError:
        return None
    # NOTE: no blanket `except Exception`. PREREG V2 reserves "infeasible" for an arm
    # whose initialization produces NaN/Inf activations -- a scientific outcome. An
    # earlier version caught every exception and labelled it infeasible, which turned a
    # plumbing bug into six fake V2 results. Plumbing errors must crash loudly.
    return dict(dataset=ds, arch=arch, L=L, arm=arm, seed=seed,
                acc=r["acc"], infeasible=r["infeasible"], floor=floor)


_CACHE = {}


def full(outdir, arms, epochs, depths, archs, datasets, procs):
    """The pre-registered grid. Checkpoints to JSONL after every cell so a dropped
    remote session costs one cell, not the run -- the cluster bastion drops ~half of
    handshakes, so this is not hypothetical."""
    os.makedirs(outdir, exist_ok=True)
    ckpt = os.path.join(outdir, "e11_grid.jsonl")
    done = set()
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try:
                r = json.loads(line)
                done.add((r["dataset"], r["arch"], r["L"], r["arm"], r["seed"]))
            except Exception:
                pass
        print(f"resuming: {len(done)} cells already done in {ckpt}")

    meta = {}
    for ds in datasets:
        path = os.path.join(_ROOT, "_tudata", ds)
        if not os.path.isdir(path):
            print(f"  ! skipping {ds} -- not staged at {path}")
            continue
        data = tv.load_tu(path)
        _CACHE[ds] = data
        # Epping's threshold is graph-dependent and O(N^6), so it is resolved ONCE
        # here in the parent -- not per worker -- and only when the arm is asked for.
        # Datasets whose graphs are all larger than EPPING_MAX_N yield nan, which
        # means "this arm cannot be computed here", and their epping cells are
        # dropped explicitly below rather than crashing a worker or, worse, being
        # silently replaced by some fallback number.
        esw2 = epping_sw2(data, key=ds) if "epping" in arms else float("nan")
        meta[ds] = dict(floor=majority_rate(data), rho_bar=rho_bar(data), n=len(data),
                        epping_sw2=esw2)
        extra = ""
        if "epping" in arms:
            extra = (f"  epping_sw2={esw2:.4f}" if np.isfinite(esw2)
                     else "  epping_sw2=NOT COMPUTABLE (no graph with "
                          f"N <= {EPPING_MAX_N})")
        print(f"  {ds:<14} {meta[ds]['n']:>5} graphs  floor={meta[ds]['floor']:.4f}  "
              f"rho_bar={meta[ds]['rho_bar']:.3f}{extra}", flush=True)

    dropped = [ds for ds in meta
               if "epping" in arms and not np.isfinite(meta[ds]["epping_sw2"])]
    if dropped:
        print(f"\n  ! epping arm NOT RUNNABLE on {len(dropped)} dataset(s): "
              f"{', '.join(dropped)}", flush=True)
        print(f"    eq. (20) diagonalises an N^2 x N^2 operator; these have no graph "
              f"with N <= {EPPING_MAX_N}. Reported as coverage, not as a result.",
              flush=True)

    specs = [(ds, arch, L, arm, s, PRIMARY["d"], epochs,
              meta[ds]["floor"], meta[ds]["rho_bar"], meta[ds]["epping_sw2"])
             for ds in meta for arch in archs for L in depths
             for arm in arms for s in SEEDS
             if (ds, arch, L, arm, s) not in done
             and not (arm == "epping" and not np.isfinite(meta[ds]["epping_sw2"]))]
    print(f"\n{len(specs)} cells to run ({len(done)} cached), procs={procs}", flush=True)

    t0 = time.time()
    with open(ckpt, "a") as fh, Pool(procs) as pool:
        for i, rec in enumerate(pool.imap_unordered(_job, specs, chunksize=1)):
            if rec is None:
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(specs)}  {el:.0f}s "
                      f"(eta {el/(i+1)*(len(specs)-i-1):.0f}s)", flush=True)
    print(f"\ngrid complete in {time.time()-t0:.0f}s -> {ckpt}")
    summarise(ckpt, meta, arms, outdir)
    return 0


def summarise(ckpt, meta, arms, outdir):
    rows = [json.loads(l) for l in open(ckpt) if l.strip()]
    print(f"\n=== E11 GRID SUMMARY: {len(rows)} runs ===")
    print(f"    an arm ESCAPES a cell iff its 95% CI on (acc - floor) excludes 0\n")
    cells = {}
    for r in rows:
        cells.setdefault((r["dataset"], r["arch"], r["L"], r["arm"]), []).append(r)
    out = []
    for k, v in sorted(cells.items()):
        ds, arch, L, arm = k
        acc = np.array([x["acc"] for x in v], dtype=np.float64)
        if not np.isfinite(acc).all() or len(acc) < 2:
            continue
        esc = acc - meta[ds]["floor"]
        m, lo, hi = boot(esc)
        out.append(dict(dataset=ds, arch=arch, L=L, arm=arm, n=len(acc),
                        escape=m, lo=lo, hi=hi, escapes=bool(lo > 0)))
    print(f"    {'arm':<16}{'cells':>7}{'escape':>9}{'mean escape':>14}")
    for arm in arms:
        sub = [o for o in out if o["arm"] == arm]
        if not sub:
            continue
        print(f"    {arm:<16}{len(sub):>7}{sum(o['escapes'] for o in sub):>9}"
              f"{np.mean([o['escape'] for o in sub]):>14.4f}")
    print(f"\n    by depth (escaping cells / total):")
    for L in sorted({o["L"] for o in out}):
        print(f"      L={L:<4}", end="")
        for arm in arms:
            sub = [o for o in out if o["arm"] == arm and o["L"] == L]
            if sub:
                print(f"  {arm}={sum(o['escapes'] for o in sub)}/{len(sub)}", end="")
        print()
    p = os.path.join(outdir, "e11_grid_summary.json")
    json.dump(dict(n_runs=len(rows), meta=meta, cells=out), open(p, "w"), indent=1)
    print(f"\n  wrote {p}")


# ---------------------------------------------------------------------------
def primary(outdir, arms, epochs):
    ds = PRIMARY["dataset"]
    data = tv.load_tu(os.path.join(_ROOT, "_tudata", ds))
    floor = majority_rate(data)
    rb = rho_bar(data)
    print(f"=== E11 PRIMARY CELL: {ds}/{PRIMARY['arch']}/L={PRIMARY['L']}, "
          f"{epochs} epochs, {len(SEEDS)} seeds ===")
    print(f"    majority-class floor = {floor:.4f}   rho_bar(A+I) = {rb:.3f}")
    print(f"    outcome = accuracy - floor;  an arm PASSES iff its 95% CI excludes 0")

    rows = []
    for arm in arms:
        esw2 = epping_sw2(data, key=ds) if arm == "epping" else None
        try:
            std = arm_scale(arm, rb, PRIMARY["d"], esw2)
        except (NotImplementedError, ValueError) as e:
            print(f"\n  {arm:<16} NOT RUNNABLE -- {str(e).splitlines()[0]}")
            rows.append(dict(arm=arm, implemented=False))
            continue
        accs = []
        for s in SEEDS:
            r = run_cell(data, arm, PRIMARY["arch"], PRIMARY["L"], PRIMARY["d"],
                         epochs, s, rb, esw2)
            accs.append(r["acc"])
        esc = np.array(accs, dtype=np.float64) - floor
        m, lo, hi = boot(esc)
        passes = lo > 0.0
        rows.append(dict(arm=arm, implemented=True, std=std, accs=accs,
                         escape=m, lo=lo, hi=hi, passes=bool(passes)))
        print(f"\n  {arm:<16} std={('default' if std is None else f'{std:.5f}'):>9}"
              f"  escape = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"-> {'ESCAPES' if passes else 'at floor'}")
        print(f"                   per-seed acc {[round(a, 4) for a in accs]}")

    done = [r for r in rows if r.get("implemented")]
    esc = [r for r in done if r["passes"]]
    print(f"\n  == E11 PRIMARY VERDICT ==")
    print(f"     {len(esc)}/{len(done)} implemented arms escape the floor")
    if not esc:
        print("     NULL -- and it is the outcome DeZoort & Hanin's theorem predicts for")
        print("     fixed aggregation. Report as a replication, not as a discovery.")
        print("     Check arm 'residual': their theorem permits escape only there.")
    if any(not r.get("implemented") for r in rows):
        print("     INCOMPLETE: the Epping and DeZoort-Hanin baselines are not filled in.")
        print("     No comparison against prior prescriptions may be reported yet.")

    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, "e11_primary.json")
    json.dump(dict(prereg="experiments/PREREG_init.md", cell=PRIMARY, epochs=epochs,
                   floor=floor, rho_bar=rb, seeds=SEEDS, rows=rows), open(p, "w"), indent=1)
    print(f"\n  wrote {p}")
    return 0


def selftest():
    print("=== e11_init selftest ===")
    fails = []
    data = tv.load_tu(os.path.join(_ROOT, "_tudata", "MUTAG"))

    floor = majority_rate(data)
    ok = 0.5 < floor < 0.9
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] MUTAG majority-class floor = {floor:.4f}")

    rb = rho_bar(data)
    scales = {a: arm_scale(a, rb, 32) for a in ("kaiming", "c_lin", "measured")}
    ok = scales["measured"] > scales["c_lin"] > 0
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] measured-boundary scale exceeds C_lin scale "
          f"({scales['measured']:.5f} > {scales['c_lin']:.5f}), ratio "
          f"{scales['measured']/scales['c_lin']:.3f} (expect {MEASURED_DISPLACEMENT})")

    # Epping arm: it must refuse WITHOUT its per-dataset threshold (there is no
    # constant to fall back on), and produce a positive scale WITH one.
    try:
        arm_scale("epping", rb, 32, None)
        ok = False
    except ValueError:
        ok = True
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Epping arm refuses without its per-dataset "
          f"sigma_w^2 (graph-dependent, no constant to copy)")

    esw2 = epping_sw2(data, key="selftest")
    ok = np.isfinite(esw2) and esw2 > 1.0
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Epping sigma_w^2 for MUTAG = {esw2:.4f} "
          f"(> 1 always, their Appendix D)")
    if np.isfinite(esw2):
        es = arm_scale("epping", rb, 32, esw2)
        ok = es > 0 and np.isfinite(es)
        fails.append(not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] Epping scale = {es:.5f} "
              f"(vs C_lin {scales['c_lin']:.5f}, ratio {es/scales['c_lin']:.3f})")

    # effective rank: full-rank random vs a collapsed (rank-1) matrix
    rng = np.random.default_rng(0)
    er_full = effective_rank(rng.standard_normal((32, 16)))
    er_one = effective_rank(np.ones((32, 16)))
    ok = er_full > 8 and er_one < 1.01
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] effective rank: random {er_full:.2f}, "
          f"collapsed {er_one:.4f} (oversmoothing => 1)")

    A = nx.to_numpy_array(nx.cycle_graph(8))
    ok = abs(dirichlet_energy(np.ones((8, 4)), A)) < 1e-9
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] Dirichlet energy of a constant signal is 0")

    R = residual_operator(A, 0.5)
    ok = float(np.abs(R - R.T).max()) < 1e-12 and abs(float(np.linalg.eigvalsh(R).max()) - 1.0) < 1e-9
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] residual operator is symmetric with "
          f"lambda_1 = {float(np.linalg.eigvalsh(R).max()):.6f} (eq. 13)")

    # DeZoort-Hanin eq. (9): 2 / (fan-in * lambda_1(P)^2) -- exactly 2x the C_lin scale.
    ratio = (arm_scale("dezoort_hanin", rb, 32) / arm_scale("c_lin", rb, 32)) ** 2
    ok = abs(ratio - 2.0) < 1e-9
    fails.append(not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] DeZoort-Hanin variance is {ratio:.4f}x C_lin "
          f"(their He factor 2; exact for ReLU, NOT for odd phi -- report the scope)")

    print("\nSELFTEST: " + ("FAIL" if any(fails) else "PASS"))
    return 1 if any(fails) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--primary", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS_MIN)
    ap.add_argument("--arms", default=",".join(ARMS_IMPLEMENTED))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--depths", default=",".join(str(x) for x in DEPTHS))
    ap.add_argument("--archs", default=",".join(ARCHS))
    ap.add_argument("--datasets", default=None,
                    help="comma-separated subset; omit for all staged TU sets. "
                         "Use this to SHARD the grid across the cluster sessions.")
    ap.add_argument("--seeds", default=None, help="comma-separated; default is the "
                                                  "house 8-seed protocol")
    ap.add_argument("--out", default=os.path.join(_ROOT, "e11_out"))
    a = ap.parse_args()
    assert a.epochs >= EPOCHS_MIN, \
        f"PREREG s.0: >= {EPOCHS_MIN} epochs; below that even L=2 sits at the floor"
    if a.selftest:
        return selftest()
    if a.primary:
        return primary(a.out, a.arms.split(","), a.epochs)
    if a.full:
        global SEEDS
        if a.seeds:
            SEEDS = [int(x) for x in a.seeds.split(",")]
        return full(a.out, a.arms.split(","), a.epochs,
                    [int(x) for x in a.depths.split(",")],
                    a.archs.split(","),
                    a.datasets.split(",") if a.datasets else TU, a.procs)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
