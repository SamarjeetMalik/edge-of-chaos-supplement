#!/usr/bin/env python3
"""E1b, step 1 (EXPLORATORY, 2026-09-19): which factor carries the tanh C_q gradient spread?
Per layer l, the weight gradient is G_l = sum_b a_b delta_b^T over the batch, with a_b the activation into
the layer and delta_b = dLoss/dz_l for example b. So log||G_l|| decomposes into:
  forward   mean_b log||a_b||
  backward  mean_b log||delta_b||
  coherence log||G_l|| - log sqrt(sum_b ||a_b||^2 ||delta_b||^2)   (0 = incoherent, up to 0.5 log B = coherent)
plus the mean pairwise cosine of activations across examples, the quantity that sets coherence.

READ THIS BEFORE USING THE OUTPUT. forward/backward are MEAN-LOG (typical) quantities, and "total" is NOT
log||G_l||. At C_q the typical profile is flat, as chi* = 0 predicts. The batch gradient ||G_l|| is not flat,
because per-example backward norms are log-normally dispersed across inputs (std ~3 nats at layer 1) and the
sum is dominated by the extreme examples. That tail grows at a rate between the quenched rate (0) and the
annealed mean-field rate 1/2 log G_mf(g_x): measured 0.031 / 0.005 / 0.0015 against 0.056 / 0.021 / 0.009 at
F = 16 / 32 / 64. On 2026-09-19 this output was first misread as contradicting e1_gradient_profile.py."""
import sys, os, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_depth as E

def decompose(arm, F, L, seed, X, y):
    Win, Ws, Wout = E.build(F, L, seed, E.gain(arm, F), "cpu")
    phi = torch.tanh if E.ARMS[arm][0] == "tanh" else (lambda t: t)
    zs = []; z = X @ Win
    for l in range(L):
        a = phi(z); zs_l = a @ Ws[l]; zs_l.retain_grad(); zs.append((a.detach(), zs_l)); z = zs_l
    loss = torch.nn.functional.cross_entropy(phi(z) @ Wout, y); loss.backward()
    out = []
    for a, zl in zs:
        d = zl.grad
        an, dn = a.norm(dim=1), d.norm(dim=1)
        G = a.T @ d
        inc = torch.sqrt(((an * dn) ** 2).sum())
        an_ = a / an[:, None]; cos = (an_ @ an_.T); B = cos.shape[0]
        out.append((float(torch.log(an).mean()), float(torch.log(dn).mean()),
                    float(torch.log(G.norm()) - torch.log(inc)), float((cos.sum() - B) / (B * (B - 1)))))
    return np.array(out)

torch.manual_seed(0)
X = torch.randn(128, E.NPCA, dtype=torch.float64); y = torch.randint(0, 10, (128,))
for F, L in ((16, 256), (64, 1024)):
    idx = [0, L // 8, L // 4, L // 2, 3 * L // 4, L - 1]
    print(f"\nF={F} L={L}   columns: layers {[i + 1 for i in idx]}")
    for arm in ("A0", "A1"):
        R = np.mean([decompose(arm, F, L, s, X, y) for s in range(4)], 0)
        tot = R[:, 0] + R[:, 1] + R[:, 2]
        print(f"  {arm}  forward   {np.round(R[idx, 0], 2).tolist()}")
        print(f"      backward  {np.round(R[idx, 1], 2).tolist()}")
        print(f"      coherence {np.round(R[idx, 2], 2).tolist()}   (max possible 0.5*log128 = {0.5 * math.log(128):.2f})")
        print(f"      act. cos  {np.round(R[idx, 3], 3).tolist()}")
        print(f"      total     {np.round(tot[idx], 2).tolist()}   spread {tot.max() - tot.min():.2f}")
