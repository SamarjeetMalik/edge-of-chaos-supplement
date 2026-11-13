#!/usr/bin/env python3
"""
sde_euler_maruyama.py -- validation harness for the infinite-depth SDE (C7).

The proposal's differentiator (C7) is a graph-diffusion SDE limit of the residual
MPNN recursion. This script is the SIMULATION half: it Euler-Maruyama-integrates
the DIFFERENCE dynamics of two nearby signals and measures the top-Lyapunov
exponent lambda(sigma_self^2, sigma_neighbor^2). The order/chaos boundary is the
lambda = 0 locus, and the SDE limit must reproduce the analytically-derived
linear/zero-bias boundary (see linear_boundary.py):

        sigma_self^2 + mu_max(A)^2 * sigma_neighbor^2 = 1        (sigma'(0)=1)

where mu_max(A) is the top adjacency eigenvalue. Recovering this ellipse from the
continuous-depth simulation -- and its L-independence as the step dt=T/L shrinks
-- is the empirical check that the discrete recursion converges to the SDE.

Model (difference dynamics at the origin fixed point, no bias, sigma'(0)=1),
matching linear_boundary.py's NON-residual map:
    DeltaH^{l+1} = sigma_self * DeltaH W_self + sigma_neighbor * A DeltaH W_neigh
with W ~ N(0, 1/d). This is the Euler step (dt=1) of the difference SDE; the
per-step Lyapunov exponent is mean_l log(||DeltaH^{l+1}|| / ||DeltaH^l||) over
weight realisations. lambda>0 chaotic, lambda<0 ordered, and lambda=0 sits on
the analytic ellipse above. (The shrinking-dt continuous-limit refinement --
weights ~ N(0,.*dt), dt=T/L -> 0 -- is the cluster-side experiment that tests
L-independence of the renormalised boundary; not needed for this boundary check.)

Repo idiom:
    python sde_euler_maruyama.py --selftest        # boundary sign matches analytic
    python sde_euler_maruyama.py --smoke           # small L-sweep on C8
    python sde_euler_maruyama.py --full --gpu 0    # fine boundary on several graphs

Self-contained (small named graphs built with networkx; numpy/torch only).
"""
import argparse
import json
import os
import sys

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--gpu", type=int, default=None)
_pre.add_argument("--smoke", action="store_true")
_pre.add_argument("--selftest", action="store_true")
_known, _ = _pre.parse_known_args()
if _known.smoke or _known.selftest:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
elif _known.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_known.gpu)

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS_FULL = (42, 7, 13, 21, 37, 55, 71, 89)
T = 1.0                    # total continuous depth


def named_graph(name):
    G = {"P8": nx.path_graph(8), "C8": nx.cycle_graph(8),
         "K1,7": nx.star_graph(7), "K8": nx.complete_graph(8)}[name]
    A = torch.tensor(nx.to_numpy_array(G), dtype=torch.float32, device=DEVICE)
    mu_max = float(np.max(np.abs(np.linalg.eigvalsh(nx.to_numpy_array(G)))))
    return A, mu_max


def lyapunov(A, sigma_self2, sigma_neigh2, L, d, S, seed):
    """Per-step top-Lyapunov exponent of the (non-residual) difference dynamics,
    averaged over S weight realisations. DeltaH is renormalised each step (the
    standard Lyapunov estimator). lambda = mean_l log(||DeltaH^{l+1}||/||DeltaH^l||)."""
    n = A.shape[0]
    gen = torch.Generator(device=DEVICE); gen.manual_seed(seed)
    dH = torch.randn(S, n, d, generator=gen, device=DEVICE)
    dH = dH / dH.flatten(1).norm(dim=1).view(S, 1, 1)
    log_growth = torch.zeros(S, device=DEVICE)
    ss, sn = float(np.sqrt(sigma_self2)), float(np.sqrt(sigma_neigh2))
    for _ in range(L):
        w_self = torch.randn(S, d, d, generator=gen, device=DEVICE) * (ss / np.sqrt(d))
        w_neigh = torch.randn(S, d, d, generator=gen, device=DEVICE) * (sn / np.sqrt(d))
        dH = dH @ w_self + (A @ dH) @ w_neigh            # non-residual, sigma'(0)=1
        norm = dH.flatten(1).norm(dim=1).clamp(min=1e-30)
        log_growth = log_growth + torch.log(norm)
        dH = dH / norm.view(S, 1, 1)                      # renormalise
    return float((log_growth / L).mean().item())


def analytic_boundary_sn2(mu_max, sigma_self2):
    """sigma_neighbor^2 on the boundary for a given sigma_self^2:
    sigma_self^2 + mu_max^2 sigma_neighbor^2 = 1  ->  (1-sigma_self^2)/mu_max^2."""
    return max((1.0 - sigma_self2) / (mu_max ** 2), 0.0)


def run(graphs, L_list, d, S, seeds, outdir):
    os.makedirs(outdir, exist_ok=True)
    results = {}
    for name in graphs:
        A, mu_max = named_graph(name)
        sigma_self2 = 0.5
        sn2_star = analytic_boundary_sn2(mu_max, sigma_self2)
        print(f"\n[{name}] mu_max={mu_max:.3f}  analytic boundary sigma_n^2*"
              f"={sn2_star:.4f} at sigma_self^2={sigma_self2}")
        per_L = {}
        for L in L_list:
            # measure lambda just inside / just outside the analytic boundary
            lam_in = np.mean([lyapunov(A, sigma_self2, 0.5 * sn2_star, L, d, S, s) for s in seeds])
            lam_out = np.mean([lyapunov(A, sigma_self2, 1.5 * sn2_star, L, d, S, s) for s in seeds])
            per_L[L] = {"lambda_inside": lam_in, "lambda_outside": lam_out}
            print(f"  L={L:3d}: lambda(inside)={lam_in:+.4f} (want<0)  "
                  f"lambda(outside)={lam_out:+.4f} (want>0)")
        results[name] = {"mu_max": mu_max, "sigma_self2": sigma_self2,
                         "sn2_boundary": sn2_star, "by_L": per_L}
    path = os.path.join(outdir, "summary.json")
    with open(path, "w") as fh:
        json.dump({"experiment": "sde_euler_maruyama", "T": T, "d": d,
                   "n_realisations": S, "seeds": list(seeds),
                   "boundary_law": "sigma_self^2 + mu_max^2 sigma_neighbor^2 = 1",
                   "results": results}, fh, indent=2)
    print(f"\nwrote {path}")
    return results


def selftest():
    """The measured Lyapunov exponent must be NEGATIVE just inside the analytic
    ordered region and POSITIVE just outside it, on the cycle C8 (mu_max=2)."""
    A, mu_max = named_graph("C8")
    assert abs(mu_max - 2.0) < 1e-6, f"C8 mu_max should be 2, got {mu_max}"
    ss2 = 0.5
    sn2 = analytic_boundary_sn2(mu_max, ss2)          # = (1-0.5)/4 = 0.125
    lam_in = np.mean([lyapunov(A, ss2, 0.5 * sn2, 64, 16, 256, s) for s in (42, 7, 13)])
    lam_out = np.mean([lyapunov(A, ss2, 1.6 * sn2, 64, 16, 256, s) for s in (42, 7, 13)])
    assert lam_in < 0 < lam_out, (
        f"boundary sign wrong: lambda_in={lam_in:+.4f} (want<0), "
        f"lambda_out={lam_out:+.4f} (want>0)")
    print(f"SELFTEST PASS: C8 mu_max=2; Euler-Maruyama Lyapunov brackets the "
          f"analytic boundary sigma_n^2*={sn2:.3f}: "
          f"lambda(inside)={lam_in:+.4f} < 0 < lambda(outside)={lam_out:+.4f}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--outdir", type=str, default="sde_out")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    print(f"[device] {DEVICE}")
    if a.smoke:
        run(["C8"], L_list=[32, 64], d=16, S=128, seeds=(42, 7), outdir=a.outdir)
    else:
        seeds = tuple(int(s) for s in a.seeds.split(",")) if a.seeds else SEEDS_FULL
        run(["P8", "C8", "K1,7", "K8"], L_list=[64, 128, 256], d=32, S=512,
            seeds=seeds, outdir=a.outdir)


if __name__ == "__main__":
    main()
