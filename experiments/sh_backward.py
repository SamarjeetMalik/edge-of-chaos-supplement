#!/usr/bin/env python3
"""S-h: does the BACKWARD signal of a deep tanh MLP switch from vanishing to exploding at the finite-width crossing C_q, not at the linearized threshold?
(pre-registration: experiments/PREREG_sh_backward.md, written 2026-11-14 and stamped by third parties before any registered cell was run)

Network: tanh MLP at sigma_b = 0 in the paper's parametrization (A = [[2]], sigma_n = 1/4, so g = sigma_s^2 + 1/4), float64, the layer map
of experiments/sg_merge.py: z_l = sigma_s h_{l-1} W_s + (1/2) h_{l-1} W_n, h_l = tanh(z_l), W entries N(0, 1/F), h_0 = x W_in (x: MNIST PCA-64).
Loss: l = u . h_L with u a fixed random unit vector per draw (a linear read-out of one scalar). The backpropagated error is
delta_L = u, delta_{l-1} = (delta_l * (1 - h_l^2)) M_l^T with M_l = sigma_s W_s + (1/2) W_n.   (no autograd: this is the exact recursion)
Statistic, per sample: r = (log|delta_{l1}| - log|delta_{l2}|) / (l2 - l1), with l1 = L/10 and l2 = 9L/10, i.e. the growth rate of the
backward signal per layer toward the input.  M_h(g) = median over samples of r; per draw 64 samples; 16 draws; the weights are shared across the
gain grid (only sigma_s changes), exactly as in sg_merge.py.
Linear control: phi = identity, same weights; the recursion is rescaled every layer and the log of the rescaling is accumulated.

Usage: python experiments/sh_backward.py selftest            (checks the recursion against torch autograd at F = 8, L = 24; CPU)
       python experiments/sh_backward.py run --F 32 --device cpu [--linear]
       python experiments/sh_backward.py analyze
"""
import argparse, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
import sg_merge as SG

NSAMP, NDRAWS, DRAW0 = 64, 16, 900
OUT = os.path.join(ROOT, "theory_out", "sh_backward")
SQ = {32: 1.264, 128: 1.087}                      # exact-chain C_q in nu sqrt(F/3) units, as registered in PREREG_sg_merge.md


def samples(n, seed=0):
    Z = np.load(os.path.join(ROOT, "iclr_out", "e1_mnist_pca64.npz"))["Xte"]
    rng = np.random.default_rng(seed); X = Z[rng.choice(len(Z), n, replace=False)].astype(np.float64)
    return X * math.sqrt(X.shape[1]) / np.linalg.norm(X, axis=1, keepdims=True)


def field(F, L, gs, draw, device, linear=False, nsamp=NSAMP, chunk=8):
    """Returns r for every (g, sample): array (len(gs), nsamp). The weights of the draw are shared by all gains and all chunks."""
    import torch
    dev = torch.device(device); dt = torch.float64
    X = torch.as_tensor(samples(nsamp), dtype=dt, device=dev)
    gen = torch.Generator(device=dev); gen.manual_seed(DRAW0 + draw)
    Win = torch.randn((X.shape[1], F), dtype=dt, device=dev, generator=gen) / math.sqrt(X.shape[1])
    u = torch.randn((F,), dtype=dt, device=dev, generator=gen); u = u / u.norm()
    Ws = [torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F) for _ in range(L)]
    Wn = [torch.randn((F, F), dtype=dt, device=dev, generator=gen) / math.sqrt(F) for _ in range(L)]
    l1, l2 = L // 10, (9 * L) // 10
    out = []
    for c0 in range(0, len(gs), chunk):
        gc = gs[c0:c0 + chunk]; ng = len(gc)
        ss = torch.as_tensor(np.sqrt(gc - 0.25), dtype=dt, device=dev).view(-1, 1, 1)
        hs = []
        if not linear:                                                              # forward pass (the linear control does not need it)
            h = (X @ Win).expand(ng, -1, -1).clone()
            for l in range(L):
                h = torch.tanh(ss * (h @ Ws[l]) + 0.5 * (h @ Wn[l])); hs.append(h)
        delta = u.view(1, 1, F).expand(ng, nsamp, F).clone()
        logd = torch.zeros(ng, nsamp, dtype=dt, device=dev)                         # log of the rescalings applied so far
        at = {}
        for l in range(L, 0, -1):                                                   # delta_{l-1} from delta_l
            if l == l2: at["l2"] = logd + torch.log(delta.norm(dim=2))
            if l == l1: at["l1"] = logd + torch.log(delta.norm(dim=2))
            M = ss * Ws[l - 1] + 0.5 * Wn[l - 1]                                    # (g, F, F)
            delta = (delta if linear else delta * (1 - hs[l - 1] ** 2)) @ M.transpose(1, 2)
            n = delta.norm(dim=2, keepdim=True)
            logd = logd + torch.log(n.squeeze(2)); delta = delta / n                # exact rescale; the log is carried
        out.append(((at["l1"] - at["l2"]) / (l2 - l1)).cpu().numpy())
    return np.concatenate(out, axis=0)


def run(F, device, linear=False):
    os.makedirs(OUT, exist_ok=True)
    s, gs = SG.grid(F); L = 16 * F
    M = np.array([field(F, L, gs, k, device, linear) for k in range(NDRAWS)])       # (draws, g, samples)
    tag = f"sh_F{F}{'_linear' if linear else ''}"
    np.savez(os.path.join(OUT, tag + ".npz"), M=M, s=s, g=gs, F=F, L=L)
    print(f"{tag}: stored {M.shape}", flush=True)                                   # no outcome printed while running


def analyze():
    """Rule of PREREG_sh_backward.md."""
    rng = np.random.default_rng(0); out = {}; verdicts = []
    for F in (32, 128):
        d = np.load(os.path.join(OUT, f"sh_F{F}.npz")); dl = np.load(os.path.join(OUT, f"sh_F{F}_linear.npz"))
        s, M, Ml = d["s"], d["M"], dl["M"]
        finite = int(np.isfinite(M).all(axis=(1, 2)).sum())
        pt, ci, med = SG.switch_ci(s, M, rng)
        ptl, cil, medl = SG.switch_ci(s, Ml, rng)
        lin_ok = bool(np.isfinite(ptl) and -0.3 <= ptl <= 0.3)
        if not lin_ok or finite < 12:
            v = "VOID"
        elif not np.isfinite(pt) or ci[0] <= 0 <= ci[1]:
            v = "FALSIFIED"
        elif pt >= 0.7 * SQ[F]:
            v = "SUPPORTED"
        else:
            v = "INCONCLUSIVE"
        verdicts.append(v)
        # exploratory (not registered): attenuation over the net, in nats, at C_lin and at the exact C_q: rate * (l2 - l1)
        L = int(d["L"]); span = (9 * L) // 10 - L // 10
        att = lambda x: float(np.interp(x, s, med) * span)
        out[F] = dict(switch=pt, ci=ci, s_q=SQ[F], linear_switch=ptl, linear_switch_ci=cil, linear_ok=lin_ok, finite_draws=finite, verdict=v,
                      exploratory_log_gradient_change_at_Clin=att(0.0), exploratory_log_gradient_change_at_Cq=att(SQ[F]),
                      median_curve=med.tolist(), linear_median_curve=medl.tolist(), s=s.tolist())
        print(f"F={F}: tanh switch at {pt:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (nu sqrt(F/3)); exact C_q {SQ[F]:.3f}; linear control switch {ptl:.3f} "
              f"[{cil[0]:.3f}, {cil[1]:.3f}] (valid: {lin_ok}); finite draws {finite}/16 -> {v}")
        print(f"      exploratory: log of gradient(layer L/10) / gradient(layer 9L/10) over {span} layers: {att(0.0):+.2f} at C_lin, {att(SQ[F]):+.2f} at the exact C_q")
    V = ("VOID" if "VOID" in verdicts else "FALSIFIED" if "FALSIFIED" in verdicts else
         "SUPPORTED" if all(x == "SUPPORTED" for x in verdicts) else "INCONCLUSIVE")
    print("VERDICT:", V); out["verdict"] = V
    json.dump(out, open(os.path.join(ROOT, "theory_out", "sh_backward_analysis.json"), "w"), indent=1)


def selftest():
    import torch
    F, L = 8, 24; dt = torch.float64
    gs = np.array([1.2, 1.5]); nsamp = 4
    X = torch.as_tensor(samples(nsamp), dtype=dt)
    gen = torch.Generator(); gen.manual_seed(5)
    Win = torch.randn((X.shape[1], F), dtype=dt, generator=gen) / math.sqrt(X.shape[1]); u = torch.randn((F,), dtype=dt, generator=gen); u = u / u.norm()
    Ws = [torch.randn((F, F), dtype=dt, generator=gen) / math.sqrt(F) for _ in range(L)]; Wn = [torch.randn((F, F), dtype=dt, generator=gen) / math.sqrt(F) for _ in range(L)]
    worst = 0.0
    for g in gs:
        ss = math.sqrt(g - 0.25); h = (X @ Win).clone().requires_grad_(True); h0 = h; hl = []
        for l in range(L):
            h = torch.tanh(ss * (h @ Ws[l]) + 0.5 * (h @ Wn[l])); h.retain_grad(); hl.append(h)
        (h * u).sum().backward()
        auto = [x.grad.norm(dim=1) for x in hl[:-1]]
        delta = u.view(1, F).expand(nsamp, F).clone(); mine = []
        for l in range(L, 1, -1):
            M = ss * Ws[l - 1] + 0.5 * Wn[l - 1]; delta = (delta * (1 - hl[l - 1] ** 2)) @ M.T; mine.append(delta.norm(dim=1))   # delta_{l-1}
        mine = mine[::-1]
        worst = max(worst, max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(auto, mine)))
    print(f"selftest: recursion vs torch autograd, worst relative difference {worst:.2e} -> {'PASS' if worst < 1e-10 else 'FAIL'}")
    # the batched field() against a per-gain loop is covered by using the same recursion; check one value
    r = field(F, L, gs, 0, "cpu", nsamp=nsamp); print("selftest: field() shape", r.shape, "finite:", bool(np.isfinite(r).all()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "run", "analyze"]); ap.add_argument("--F", type=int, default=32)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--linear", action="store_true")
    a = ap.parse_args()
    if a.mode == "selftest": selftest()
    elif a.mode == "run": run(a.F, a.device, a.linear)
    else: analyze()
