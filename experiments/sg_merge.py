#!/usr/bin/env python3
"""S-g Stage 1: do nearby inputs merge or separate at depth L = 16F? (pre-registration: experiments/PREREG_sg_merge*.md)

Network: tanh MLP at sigma_b = 0 in the paper's parametrization (A = [[2]], sigma_n = 1/4, so g = sigma_s^2 + 1/4), float64 on CUDA.
Inputs: MNIST PCA-64 (iclr_out/e1_mnist_pca64.npz, from experiments/e1_depth.py), each paired with x' = x + eps d, d a random
unit vector orthogonal to x, eps set so that 1 - cos(x, x') = 1e-4 exactly. Both inputs pass through the SAME weights.

Precision. Inside the band the pairs merge by factors like e^-16, below float64's resolution of h' - h. So the difference
v = h' - h is carried directly: z-differences are linear, and tanh(z + d) - tanh(z) = tanh(d) (1 - tanh(z) tanh(z + d)) is exact
without cancellation. 1 - c is formed from h and v by Lagrange's identity:
    1 - c = (|h|^2 |v|^2 - (h.v)^2) / (|h| |h'| (|h| |h'| + h.h')),   h' = h + v.
Statistic: M(g) = median over pairs and draws of log(1 - c_L) - log(1 - c_0).

Usage: python experiments/sg_merge.py selftest            (exact chain: the chain's own M switches at its C_q)
       python experiments/sg_merge.py smoke --device cuda:0 (F = 8, L = 64: pipeline check, not a registered cell)
       python experiments/sg_merge.py run --F 32 --device cuda:0
       python experiments/sg_merge.py analyze
"""
import argparse, json, math, os, sys
import numpy as np
from scipy.special import digamma

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "theory")); sys.path.insert(0, ROOT)
NPAIRS, NDRAWS, DRAW0, GAP = 256, 16, 300, 1e-4
glin = lambda F: math.exp(-(digamma(F / 2) - math.log(F / 2)))
OUT = os.path.join(ROOT, "theory_out")


def grid(F, n=32):
    s = np.linspace(-0.5, 2.5, n)                                    # nu sqrt(F/3)
    return s, glin(F) * np.exp(s * math.sqrt(3 / F))                 # g values


def pairs(n, seed=0):
    Z = np.load(os.path.join(ROOT, "iclr_out", "e1_mnist_pca64.npz"))["Xte"]
    rng = np.random.default_rng(seed); X = Z[rng.choice(len(Z), n, replace=False)].astype(np.float64)
    X *= math.sqrt(X.shape[1]) / np.linalg.norm(X, axis=1, keepdims=True)           # |x|^2 = NPCA
    D = rng.standard_normal(X.shape); D -= (D * X).sum(1, keepdims=True) * X / (X * X).sum(1, keepdims=True)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    c0 = 1 - GAP; eps = np.linalg.norm(X, axis=1, keepdims=True) * math.sqrt(1 / c0 ** 2 - 1)
    return X, eps * D                                                 # x and v0 = x' - x (orthogonal to x)


def one_minus_c(h, v):
    import torch
    hh = (h * h).sum(-1); vv = (v * v).sum(-1); hv = (h * v).sum(-1); hp = h + v
    nh, nhp = hh.sqrt(), (hp * hp).sum(-1).sqrt()
    return (hh * vv - hv * hv).clamp_min(0) / (nh * nhp * (nh * nhp + (h * hp).sum(-1)))


def field(F, L, gs, draw, device, linear=False):
    """Returns log(1 - c_L) - log(1 - c_0) for every (g, pair): array (len(gs), NPAIRS)."""
    import torch
    dev = torch.device(device); dt = torch.float64
    X, V0 = pairs(NPAIRS)
    gen = torch.Generator(device=dev); gen.manual_seed(DRAW0 + draw)
    Win = torch.randn((X.shape[1], F), dtype=dt, device=dev, generator=gen) / math.sqrt(X.shape[1])
    ss = torch.as_tensor(np.sqrt(gs - 0.25), dtype=dt, device=dev).view(-1, 1, 1)   # sigma_s per grid point
    h = (torch.as_tensor(X, dtype=dt, device=dev) @ Win).expand(len(gs), -1, -1).clone()
    v = (torch.as_tensor(V0, dtype=dt, device=dev) @ Win).expand(len(gs), -1, -1).clone()
    lc0 = torch.log(one_minus_c(h, v))
    for _ in range(L):
        Ws = torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F)
        Wn = torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F)
        z = ss * (h @ Ws) + 0.5 * (h @ Wn); d = ss * (v @ Ws) + 0.5 * (v @ Wn)       # sigma_n A = 1/4 * 2
        if linear:                                                                  # homogeneous: a common rescale is exact
            s = z.flatten(1).norm(dim=1).view(-1, 1, 1); h, v = z / s, d / s
        else:                                                                       # tanh is NOT homogeneous: never rescale
            tz = torch.tanh(z); h, v = tz, torch.tanh(d) * (1 - tz * torch.tanh(z + d))
    return (torch.log(one_minus_c(h, v)) - lc0).cpu().numpy()


def run(F, device, linear=False):
    s, gs = grid(F); L = 16 * F
    M = np.array([field(F, L, gs, k, device, linear) for k in range(NDRAWS)])       # (draws, g, pairs)
    tag = f"sg_merge_F{F}{'_linear' if linear else ''}"
    np.savez(os.path.join(OUT, tag + ".npz"), M=M, s=s, g=gs, F=F, L=L)
    print(f"{tag}: stored {M.shape}", flush=True)                                   # no outcome printed while running


def switch(s, m):
    i = np.where(np.diff(np.sign(m)) != 0)[0]
    return float(s[i[0]] - m[i[0]] * (s[i[0] + 1] - s[i[0]]) / (m[i[0] + 1] - m[i[0]])) if i.size else float("nan")


SQ = {32: 1.264, 128: 1.087}      # exact-chain C_q in nu sqrt(F/3) units (reduced_chain_true_sg32.json, _table.json)


def switch_ci(s, M, rng, nboot=4000):
    """M: (draws, g, pairs). Point: first sign change of the median over draws and pairs; CI: bootstrap over draws."""
    med = lambda X: np.median(X.transpose(1, 0, 2).reshape(X.shape[1], -1), axis=1)
    pt = switch(s, med(M)); bs = [switch(s, med(M[rng.integers(0, M.shape[0], M.shape[0])])) for _ in range(nboot)]
    bs = np.array([b for b in bs if np.isfinite(b)])
    return pt, (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs.size else (float("nan"),) * 2, med(M)


def analyze():
    rng = np.random.default_rng(0); out = {}; verdicts = []
    for F in (32, 128):
        d = np.load(os.path.join(OUT, f"sg_merge_F{F}.npz")); dl = np.load(os.path.join(OUT, f"sg_merge_F{F}_linear.npz"))
        s, M, Ml = d["s"], d["M"], dl["M"]
        finite = int(np.isfinite(M).all(axis=(1, 2)).sum())
        pt, ci, med = switch_ci(s, M, rng); medl = np.median(Ml.transpose(1, 0, 2).reshape(len(s), -1), axis=1)
        lin_ok = bool((medl < 0).all())
        if not lin_ok or finite < 12:
            v = "VOID"
        elif not np.isfinite(pt) or ci[0] <= 0 <= ci[1]:
            v = "FALSIFIED"
        elif pt >= 0.7 * SQ[F]:
            v = "SUPPORTED"
        else:
            v = "INCONCLUSIVE"
        verdicts.append(v)
        out[F] = dict(switch=pt, ci=ci, s_q=SQ[F], linear_all_negative=lin_ok, finite_draws=finite, verdict=v,
                      median_curve=med.tolist(), linear_median_curve=medl.tolist(), s=s.tolist())
        print(f"F={F}: switch at {pt:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (nu sqrt(F/3)); exact C_q {SQ[F]:.3f}; "
              f"linear control all negative: {lin_ok}; finite draws {finite}/16 -> {v}")
    V = ("VOID" if "VOID" in verdicts else "FALSIFIED" if "FALSIFIED" in verdicts else
         "SUPPORTED" if all(x == "SUPPORTED" for x in verdicts) else "INCONCLUSIVE")
    print("VERDICT:", V); out["verdict"] = V
    json.dump(out, open(os.path.join(OUT, "sg_merge_analysis.json"), "w"), indent=1)


def selftest():
    """Exact chain at F = 32, L = 512: the median of sum log(gB/F) + log((1-rho_L^2)/(1-rho_0^2)) - log(|y_L|^2/|y_0|^2) must
    change sign within 0.35 of the chain's own crossing in nu sqrt(F/3) units (the chain's C_q at F = 32 is computed separately)."""
    import reduced_chain as RC
    F, L, S = 32, 512, 64; s, gs = grid(F, 24); phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(1)
    med, mean2chi = [], []
    for g in gs:
        q = np.full(S, g * 1.0); rho = np.full(S, 0.3); tot = np.zeros(S); lu0 = np.log(1 - rho ** 2); ly0 = np.log(q / g)
        for _ in range(L):
            r = RC.step(q, rho, np.full(S, g), F, 0.0, rng, phi, dphi); tot += np.log(g * r["B"] / F); q, rho = r["q"], r["rho"]
        stat = tot + np.log(np.clip(1 - rho ** 2, 1e-300, None)) - lu0 - (np.log(q / g) - ly0)
        med.append(np.median(stat)); mean2chi.append(tot.mean() / L)
    sw, sx = switch(s, np.array(med)), switch(s, np.array(mean2chi))
    ok = np.isfinite(sw) and np.isfinite(sx) and abs(sw - sx) < 0.35
    print(f"selftest: median-merge switch at {sw:.3f}, chain exponent crossing at {sx:.3f} (nu sqrt(F/3)) -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "smoke", "run", "analyze"]); ap.add_argument("--F", type=int, default=32)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--linear", action="store_true")
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    elif a.mode == "analyze":
        analyze()
    elif a.mode == "smoke":
        s, gs = grid(8, 4); r = field(8, 64, gs, 0, a.device); rl = field(8, 64, gs, 0, a.device, linear=True)
        print("smoke shapes", r.shape, rl.shape, "finite:", np.isfinite(r).all(), np.isfinite(rl).all())
    else:
        run(a.F, a.device, a.linear)
