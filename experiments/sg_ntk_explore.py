#!/usr/bin/env python3
"""S-g Stage 2 (EXPLORATORY; design in experiments/PREREG_sg_merge.md): does merging make lazy-regime training ill-conditioned?

Pairs: natural cross-class nearest neighbours (by cosine) in the MNIST PCA-64 test set; the 64 closest pairs, both members in
one batch of 128 inputs. Network: the S-g tanh MLP (sigma_b = 0, g = sigma_s^2 + 1/4) at F = 32, L = 512, scalar linear readout,
float64. For each g on the S-g grid and each of 4 draws, the empirical NTK Gram K (128 x 128) of the scalar output is formed
from per-input parameter gradients.
  (1) Conditioning of each pair: r_ij = (K_ii + K_jj - 2 K_ij) / (2 lambda_max(K)), the Rayleigh quotient of K along the
      direction that separates the pair, relative to the top eigenvalue.
  (2) Linearized training at step size 1/lambda_max (tuned per g) on labels +1/-1 within each pair: the fraction of the
      squared residual left after T = 1000 steps, ||(I - K/lambda_max)^T y||^2 / ||y||^2, computed exactly from the eigenbasis.
Linear control (phi = id) alongside. Go/no-go (registered): both (1) and (2) must show a feature within 0.5 s_q of C_q that is
absent in the linear control. The report gives the curves and the location of the steepest change of each.
Usage: python experiments/sg_ntk_explore.py --device cuda:0 [--linear]   -> theory_out/sg_ntk_explore[_linear].npz"""
import argparse, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from sg_merge import grid, OUT  # noqa: E402

F, L, NPAIR, DRAWS, T = 32, 512, 64, 4, 1000


def natural_pairs():
    z = np.load(os.path.join(ROOT, "iclr_out", "e1_mnist_pca64.npz")); X, y = z["Xte"].astype(np.float64), z["yte"]
    rng = np.random.default_rng(0); idx = rng.choice(len(X), 4000, replace=False); X, y = X[idx], y[idx]
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True); C = Xn @ Xn.T
    C[y[:, None] == y[None, :]] = -2                                            # only cross-class neighbours
    j = C.argmax(1); best = C[np.arange(len(X)), j]
    order = np.argsort(-best); used, P = set(), []
    for i in order:
        if i in used or j[i] in used:
            continue
        P.append((i, j[i], best[i])); used |= {i, j[i]}
        if len(P) == NPAIR:
            break
    A = np.array([X[i] for i, _, _ in P] + [X[k] for _, k, _ in P])
    A *= math.sqrt(A.shape[1]) / np.linalg.norm(A, axis=1, keepdims=True)
    return A, np.array([1 - c for _, _, c in P])


def gram(Xb, s_sigma, draw, device, linear):
    import torch
    dev = torch.device(device); dt = torch.float64
    gen = torch.Generator(device=dev); gen.manual_seed(500 + draw)
    Win = torch.randn((Xb.shape[1], F), dtype=dt, device=dev, generator=gen) / math.sqrt(Xb.shape[1])
    Ws = [torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F) for _ in range(L)]
    Wn = [torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F) for _ in range(L)]
    wout = torch.randn(F, dtype=dt, device=dev, generator=gen) / math.sqrt(F)
    params = [w.requires_grad_() for w in Ws + Wn]
    h = torch.as_tensor(Xb, dtype=dt, device=dev) @ Win
    for l in range(L):
        z = s_sigma * (h @ Ws[l]) + 0.5 * (h @ Wn[l]); h = z if linear else torch.tanh(z)   # no rescaling: it would change the network
    out = h @ wout
    J = torch.stack([torch.cat([g.flatten() for g in torch.autograd.grad(out[i], params, retain_graph=True)]) for i in range(len(out))])
    return (J @ J.T).detach().cpu().numpy()


def main(device, linear):
    Xb, gap = natural_pairs(); s, gs = grid(F); P = NPAIR
    y = np.concatenate([np.ones(P), -np.ones(P)])
    R = np.zeros((DRAWS, len(gs), P)); RES = np.zeros((DRAWS, len(gs)))
    for d in range(DRAWS):
        for k, g in enumerate(gs):
            K = gram(Xb, math.sqrt(g - 0.25), d, device, linear); lam, V = np.linalg.eigh(K); lmax = lam[-1]
            i = np.arange(P); R[d, k] = (K[i, i] + K[i + P, i + P] - 2 * K[i, i + P]) / (2 * lmax)
            c = V.T @ y; RES[d, k] = float(((1 - np.clip(lam, 0, None) / lmax) ** (2 * T) * c * c).sum() / (y @ y))
    tag = "sg_ntk_explore" + ("_linear" if linear else "")
    np.savez(os.path.join(OUT, tag + ".npz"), R=R, RES=RES, s=s, g=gs, pair_gap=gap)
    print(f"{tag}: pair 1 - c_0 median {np.median(gap):.3g}; stored R {R.shape}, RES {RES.shape}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--linear", action="store_true")
    a = ap.parse_args(); main(a.device, a.linear)
