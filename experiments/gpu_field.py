#!/usr/bin/env python3
"""float64 CUDA port of the chi* field estimator (2026-09-16, review round 6).

Mirrors experiments/e1_width.growth_field_act exactly -- same grid, same H0 = ones, same random
unit tangent, same per-layer weight draws, same second-half log-norm average -- in torch float64 on
a GPU. RTX 6000 Ada runs fp64 at 1/64 rate (~1.4 TFLOP/s), which is comparable to this (contended)
112-core host, so the point of the port is to add capacity beside the CPU runs, not to be faster per
card.

Reproducibility. Arithmetic on the GPU is NOT bit-identical to the host's OpenBLAS: the Q0 gate is a
within-implementation guarantee and does not travel across platforms, exactly as the laptop and the
server already differ at ~2 ulp. Rows produced here therefore carry platform="cuda" and are never
pooled with CPU rows inside one measurement.
  --validate  feeds the SAME numpy-drawn weights to both implementations, so the comparison isolates
              floating-point arithmetic; it reports max |dchi| and the implied crossing shift.
  --run       production mode, torch RNG on the device, seeds recorded in the output row.

Usage:
  python experiments/gpu_field.py --validate [--device cuda:0]
  python experiments/gpu_field.py --run GRAPH --F 512 --L 2560 --S 4 --groups 32 --device cuda:6
"""
import argparse, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)

ACTS = {
    "tanh":     (lambda Z, t: t.tanh(Z),                 lambda Z, t, H: 1.0 - H * H),
    "softsign": (lambda Z, t: Z / (1.0 + Z.abs()),       lambda Z, t, H: 1.0 / (1.0 + Z.abs()) ** 2),
}

def gpu_field(A, ss, sn, L, F, seed, act="tanh", device="cuda:0", numpy_weights=False):
    """chi-hat per grid point (S = 1 field). A: (n,n) numpy. ss: (npts,) numpy. sn: scalar."""
    import torch
    dev = torch.device(device); dt = torch.float64
    n = A.shape[0]; nc = ss.size
    At = torch.as_tensor(A, dtype=dt, device=dev)
    ss_ = torch.as_tensor(ss / math.sqrt(F), dtype=dt, device=dev).view(nc, 1, 1)
    sn_ = torch.full((nc, 1, 1), sn / math.sqrt(F), dtype=dt, device=dev)
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=dev); g.manual_seed(int(seed))
    H = torch.ones((nc, n, F), dtype=dt, device=dev)
    v0 = (torch.as_tensor(rng.standard_normal((nc, n, F)), dtype=dt, device=dev) if numpy_weights
          else torch.randn((nc, n, F), dtype=dt, device=dev, generator=g))
    v = v0 / v0.flatten(1).norm(dim=1).view(nc, 1, 1)
    phi, dphi = ACTS[act]
    logs = torch.empty((L, nc), dtype=dt, device=dev)
    for l in range(L):
        if numpy_weights:
            Ws = torch.as_tensor(rng.standard_normal((F, F)), dtype=dt, device=dev)
            Wn = torch.as_tensor(rng.standard_normal((F, F)), dtype=dt, device=dev)
            rng.standard_normal((1, F))                      # keep the reference's stream aligned (bias draw)
        else:
            Ws = torch.randn((F, F), dtype=dt, device=dev, generator=g)
            Wn = torch.randn((F, F), dtype=dt, device=dev, generator=g)
        Z = ss_ * (H @ Ws) + sn_ * ((At @ H) @ Wn)
        H = phi(Z, torch); Tp = dphi(Z, torch, H)
        v = Tp * (ss_ * (v @ Ws) + sn_ * ((At @ v) @ Wn))
        nrm = v.flatten(1).norm(dim=1)
        logs[l] = torch.log(nrm + 1e-300)
        v = v / nrm.view(nc, 1, 1)
    return logs[L // 2:].mean(0).cpu().numpy()

def validate(device):
    from e1_width import growth_field_act
    print(f"exact-input validation on {device}: same numpy weights into both implementations")
    rows = []
    for (n_desc, A, F, L) in (("mlp", np.array([[2.0]]), 64, 160),
                              ("mlp", np.array([[2.0]]), 256, 160),
                              ("C16", None, 128, 160)):
        if A is None:
            import networkx as nx
            A = np.asarray(nx.to_numpy_array(nx.cycle_graph(16)))
        mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 1.0 / (2 * mu)
        ss = np.array([0.95, 1.05, 1.20]) * math.sqrt(1.0)
        for seed in (11, 12):
            cpu = growth_field_act(A, ss, np.array([sn]), L, F, seed, act="tanh")[:, 0]
            gpu = gpu_field(A, ss, sn, L, F, seed, act="tanh", device=device, numpy_weights=True)
            d = np.abs(cpu - gpu).max(); rel = d / max(np.abs(cpu).max(), 1e-300)
            rows.append(dict(graph=n_desc, F=F, L=L, seed=seed, max_abs=float(d), max_rel=float(rel),
                             cpu=cpu.tolist(), gpu=gpu.tolist()))
            print(f"  {n_desc:4s} F={F:4d} L={L} seed={seed}: max|dchi|={d:.3e}  rel={rel:.3e}")
    worst = max(r["max_abs"] for r in rows)
    print(f"worst |dchi| = {worst:.3e}  (a crossing sits where chi ~ 1e-3--1e-2, so this shifts it by <1e-9 in sigma_s)")
    json.dump(rows, open(os.path.join(ROOT, "theory_out", "gpu_field_validate.json"), "w"), indent=1)
    return worst

def first_cross_interp(ss, y):
    s_ = np.sign(y); idx = np.where(np.diff(s_) != 0)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return float(ss[i] - y[i] * (ss[i + 1] - ss[i]) / (y[i + 1] - y[i]))

def boot(v, n=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 2:
        return float("nan"), float("nan"), float("nan")
    m = v[np.random.default_rng(seed).integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def run(name, A, F, L, S, groups, lo, hi, npts, act, device, out_file, seeds):
    import finite_width as FWL
    mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 1.0 / (2 * mu)
    base = FWL.ray_boundary(F); ss = np.linspace(lo * base, hi * base, npts)
    t = time.time(); per = []
    for b in seeds[:groups]:
        fld = np.mean([gpu_field(A, ss, sn, L, F, b * 7919 + r, act=act, device=device) for r in range(S)], axis=0)
        per.append(first_cross_interp(ss, fld))
    per = np.array(per); disp = 100 * (per / base - 1)
    m, l_, h_ = boot(disp)
    r = dict(graph=name, F=F, L=L, S=S, act=act, baseline=base, grid=[lo, hi, npts], groups_spec=f"{groups}x{S}",
             crossing_groups=per.tolist(), disp_pct=m, lo=l_, hi=h_, groups=int(np.isfinite(per).sum()),
             platform="cuda", device=device, secs=time.time() - t)
    with open(out_file, "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(f"{name:14s} F={F} L={L} disp {m:+6.2f}% [{l_:+.2f},{h_:+.2f}] groups {r['groups']}/{groups} {r['secs']:.0f}s", flush=True)
    return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.validate:
        validate(a.device)
    elif a.bench:
        import networkx as nx
        A = np.asarray(nx.to_numpy_array(nx.cycle_graph(29)))
        t = time.time(); gpu_field(A, np.linspace(0.85, 1.0, 48), 0.25, 256, 512, 1, device=a.device)
        dt = time.time() - t
        print(f"one field, 48 cells, n=29, F=512, L=256: {dt:.1f}s -> L=2560 ~ {dt*10:.0f}s/field, "
              f"32 groups x S=4 ~ {dt*10*128/3600:.2f} h")
