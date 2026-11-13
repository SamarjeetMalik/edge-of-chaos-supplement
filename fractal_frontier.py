#!/usr/bin/env python3
"""
P1-b (headline / open problem O1): does D'Inverno's finite-width FRACTAL FRONTIER
survive on graphs, and how does the distance class reshape it?

The ordered/chaotic boundary of a random MPNN is the chi*=0 locus where the
layer-wise output divergence switches from contracting (ordered, chi*<1) to
expanding (chaotic, chi*>1). This boundary is distance-INDEPENDENT (a property of
the raw dynamics). We:
  1. estimate its box-counting (Minkowski) dimension at increasing resolution /
     zoom levels -- a stable D>1 across >=5 levels = the fractal frontier survives;
  2. overlay the distance-dependent alpha=1 amplification contours for a MATCHED
     (1-WL) vs an OVER-DISCRIMINATIVE (effective-resistance) distance, showing the
     distance re-labels which side of the same fractal a point sits on.

Correctness first: `--selftest` validates the box-counter on known curves
(circle D=1, Koch D=log4/log3~=1.262, filled noise D~=2) BEFORE any network run.

Modes:
  python fractal_frontier.py --selftest            # validate the estimator
  python fractal_frontier.py --smoke               # tiny MPNN boundary + D
  python fractal_frontier.py --full --gpu 0        # the cluster: high-res zoom protocol
Reuses ip_final_complete.py for graph pool, forwards, seeding, distances.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import networkx as nx
try:                                  # figures are optional: on a headless/mpl-free
    import matplotlib                 # env (the cluster venv) we still compute + print the
    matplotlib.use("Agg")             # box-counting dimension D (the scientific result)
    import matplotlib.pyplot as plt   # and save raw arrays to .npz; only the PNGs are skipped.
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
except ImportError:
    plt = None
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


# =============================================================================
# Box-counting dimension (validated in --selftest before any network use)
# =============================================================================
def _count_boxes(boundary, e):
    H, W = boundary.shape
    n = 0
    for bi in range(int(np.ceil(H / e))):
        for bj in range(int(np.ceil(W / e))):
            if boundary[bi * e:(bi + 1) * e, bj * e:(bj + 1) * e].any():
                n += 1
    return max(n, 1)


def box_count_dimension(boundary, return_curve=False):
    """boundary: 2D bool array (True = boundary pixel). Box-counting (Minkowski)
    dimension = slope of log N(eps) vs log(1/eps), fit over the RESOLVED LINEAR
    REGIME. N(eps) = # of eps x eps boxes hit. Returns (D, R2) or, if
    return_curve, (D, R2, eps, N, fit_mask).

    Robustness: dense geometric eps from 2 px to size/8; the fit drops (a) the
    coarsest scales with <8 boxes total and (b) the finest scales that have
    saturated (N within 2% of the boundary pixel count), then least-squares over
    what remains -- the standard way to avoid end-effect bias."""
    H, W = boundary.shape
    size = min(H, W)
    npix = int(boundary.sum())
    eps_list = sorted(set(int(round(e)) for e in
                          np.unique(np.geomspace(2, max(size // 8, 3), 16))
                          if e >= 2))
    eps = np.array(eps_list, float)
    N = np.array([_count_boxes(boundary, int(e)) for e in eps_list], float)
    # resolved linear regime: enough boxes to be meaningful, not yet saturated
    total_boxes = (np.ceil(size / eps) ** 2)
    mask = (N >= 8) & (N <= 0.98 * npix) & (N < 0.9 * total_boxes)
    if mask.sum() < 3:
        mask = np.ones_like(N, bool)
    x = np.log(1.0 / eps[mask]); y = np.log(N[mask])
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    yhat = A @ np.array([slope, intercept])
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) or 1.0
    r2 = 1.0 - ss_res / ss_tot
    if return_curve:
        return float(slope), r2, eps, N, mask
    return float(slope), r2


def _rasterize_curve(points, res):
    """points: (M,2) in [0,1]^2 -> res x res bool boundary raster."""
    img = np.zeros((res, res), bool)
    idx = np.clip((points * (res - 1)).round().astype(int), 0, res - 1)
    img[idx[:, 1], idx[:, 0]] = True
    return img


def _koch(order):
    """Koch curve points (dimension log4/log3 ~= 1.2619)."""
    p = np.array([[0.05, 0.5], [0.95, 0.5]])
    for _ in range(order):
        new = []
        for a, b in zip(p[:-1], p[1:]):
            a, b = np.array(a), np.array(b)
            d = (b - a) / 3.0
            p1 = a + d; p2 = a + 2 * d
            ang = np.deg2rad(-60)
            rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            peak = p1 + rot @ (d)
            new += [a, p1, peak, p2]
        new.append(p[-1])
        p = np.array(new)
    # densify segments so rasterization is gap-free
    dense = []
    for a, b in zip(p[:-1], p[1:]):
        t = np.linspace(0, 1, 40)[:, None]
        dense.append(a * (1 - t) + b * t)
    return np.vstack(dense)


def selftest():
    print("=== box-counter validation (D should match known values) ===")
    res = 1024
    # circle: smooth 1D curve -> D ~ 1
    th = np.linspace(0, 2 * np.pi, 40000)
    circ = np.c_[0.5 + 0.4 * np.cos(th), 0.5 + 0.4 * np.sin(th)]
    Dc, r2c = box_count_dimension(_rasterize_curve(circ, res))
    # Koch: true D = log4/log3 ~= 1.2619. Box-counting at finite raster
    # resolution reads it LOW (~1.15-1.20) -- this is the calibration anchor.
    Dk, r2k = box_count_dimension(_rasterize_curve(_koch(5), res))
    # filled random region: space-filling -> D ~ 2
    rng = np.random.default_rng(0)
    noise = rng.random((res, res)) < 0.5
    Dn, r2n = box_count_dimension(noise)
    print(f"  circle       D = {Dc:.3f}  (true 1.0;   smooth curve)   R2={r2c:.3f}")
    print(f"  Koch curve   D = {Dk:.3f}  (true 1.262; box-count reads low)  R2={r2k:.3f}")
    print(f"  filled noise D = {Dn:.3f}  (true 2.0;   space-filling)  R2={r2n:.3f}")
    # calibration: smooth->~1, genuine fractal->clearly >1 (Koch's 1.262 reads
    # ~1.15-1.20 here), noise->~2. Estimator must separate these three regimes.
    ok = (abs(Dc - 1.0) < 0.08 and 1.10 < Dk < 1.30 and Dn > 1.9 and
          min(r2c, r2k, r2n) > 0.99)
    print(f"  CALIBRATION: smooth={Dc:.2f} | fractal(Koch)={Dk:.2f} | noise={Dn:.2f}")
    print("  VALIDATION:", "PASS" if ok else "FAIL")
    return ok


# =============================================================================
# Boundary extraction from a scalar field
# =============================================================================
def sign_boundary(field):
    """Boundary = cells where `field` changes sign vs a 4-neighbour (the zero
    level set). field>0 chaotic, field<0 ordered."""
    s = np.sign(field)
    b = np.zeros(field.shape, bool)
    b[:-1, :] |= s[:-1, :] != s[1:, :]
    b[1:, :] |= s[:-1, :] != s[1:, :]
    b[:, :-1] |= s[:, :-1] != s[:, 1:]
    b[:, 1:] |= s[:, :-1] != s[:, 1:]
    return b


# =============================================================================
# MPNN ordered/chaotic (chi*=0) boundary + distance-dependent alpha=1 contours
# =============================================================================
def effres_distance(G1, G2):
    """Graph-level effective-resistance distance, permutation-invariant via the
    sorted spectrum of the resistance matrix R = d1^T + 1d^T - 2 L^+ (d=diag L^+).
    Over-discriminative: >0 on the 1-WL-equivalent witness (K3,3 vs prism)."""
    def r_eig(G):
        L = nx.laplacian_matrix(G).toarray().astype(float)
        Lp = np.linalg.pinv(L)
        dg = np.diag(Lp)
        R = dg[:, None] + dg[None, :] - 2 * Lp
        return np.sort(np.linalg.eigvalsh(R))
    e1, e2 = r_eig(G1), r_eig(G2)
    m = max(len(e1), len(e2))
    a, b = np.zeros(m), np.zeros(m)
    a[:len(e1)] = e1; b[:len(e2)] = e2
    return float(np.linalg.norm(a - b))


def compute_fields(pairs, sw_vals, sb_vals, L, d, S, gen, chunk=128,
                   independent=False):
    """chi* growth field g[i,j] and per-pair readout divergence raw[i,j,k].

    CRITICAL for the fractal measurement: by default the SAME standard-normal
    weights (one set per realization s=0..S-1) are RESCALED per cell by
    (sigma_w, sigma_b), so g is a continuous deterministic function of the plane
    and its zero-boundary is a genuine finite-WIDTH curve. Averaging S such
    realizations reduces realization variance without destroying that boundary.
    `independent=True` draws fresh weights per cell (the NOISE NULL: adjacent
    cells uncorrelated -> boundary is sampling noise -> box-dim ~ 2)."""
    import torch
    from ip_final_complete import init_features, graph_to_torch, _sample_W, _sample_b
    dev = ipc_DEVICE()
    ni, nj = len(sw_vals), len(sb_vals)
    ncell = ni * nj
    SW, SB = np.meshgrid(sw_vals, sb_vals, indexing="ij")
    sig_w = torch.tensor(np.sqrt(SW.ravel() / d), dtype=torch.float32, device=dev)
    sig_b = torch.tensor(np.sqrt(SB.ravel()), dtype=torch.float32, device=dev)

    # shared standard-normal weights per realization (reused across all cells)
    Wstd = [torch.randn(S, d, d, generator=gen, device=dev) for _ in range(L)]
    bstd = [torch.randn(S, 1, d, generator=gen, device=dev) for _ in range(L)]
    graphs = [G for pair in pairs for G in pair]
    vstd = {id(G): torch.randn(S, graph_to_torch(G)[1], d, generator=gen, device=dev)
            for G in graphs}

    g_field = np.zeros(ncell)
    raw = np.zeros((ncell, len(pairs)))
    half = L // 2

    with torch.no_grad():
        for c0 in range(0, ncell, chunk):
            c1 = min(c0 + chunk, ncell)
            nc = c1 - c0
            B = nc * S
            sw_b = sig_w[c0:c1].repeat_interleave(S).view(B, 1, 1)
            sb_b = sig_b[c0:c1].repeat_interleave(S).view(B, 1, 1)
            if independent:
                W = [_sample_W(B, d, sw_b, gen) for _ in range(L)]
                bb = [_sample_b(B, d, sb_b, gen).view(B, 1, d) for _ in range(L)]
            else:  # SHARED weights, rescaled per cell (the fractal-faithful path)
                W = [Wstd[l].repeat(nc, 1, 1) * sw_b for l in range(L)]
                bb = [bstd[l].repeat(nc, 1, 1) * sb_b for l in range(L)]
            Wt = [w.transpose(1, 2) for w in W]

            gacc = np.zeros(nc)
            for G in graphs:
                A, n = graph_to_torch(G)
                H = init_features(B, n, d, 0)
                v = vstd[id(G)].repeat(nc, 1, 1)
                v = v / v.flatten(1).norm(dim=1).clamp(min=1e-12).view(B, 1, 1)
                lognorm = []
                for ell in range(L):
                    Z = (H + A @ H) @ Wt[ell] + bb[ell]
                    H = torch.tanh(Z)
                    v = (1 - H ** 2) * ((v + A @ v) @ Wt[ell])
                    lognorm.append(torch.log(v.flatten(1).norm(dim=1).clamp(min=1e-30)))
                LN = torch.stack(lognorm, 0)
                slope = (LN[-1] - LN[half]) / max(L - half, 1)
                gacc += slope.view(nc, S).mean(1).cpu().numpy()
            g_field[c0:c1] = gacc / len(graphs)

            for k, (g1, g2) in enumerate(pairs):
                A1, n1 = graph_to_torch(g1)
                A2, n2 = graph_to_torch(g2)
                H1 = init_features(B, n1, d, 0)
                H2 = init_features(B, n2, d, 1)
                for ell in range(L):
                    H1 = torch.tanh((H1 + A1 @ H1) @ Wt[ell] + bb[ell])
                    H2 = torch.tanh((H2 + A2 @ H2) @ Wt[ell] + bb[ell])
                dz = torch.norm(H1.sum(1) - H2.sum(1), dim=1)
                raw[c0:c1, k] = dz.view(nc, S).mean(1).cpu().numpy()

    return g_field.reshape(ni, nj), raw.reshape(ni, nj, len(pairs))


def ipc_DEVICE():
    from ip_final_complete import DEVICE
    return DEVICE


def alpha_boundary(raw, dvals):
    """alpha=1 boundary for a distance: sign of log median_k(raw/d_k)."""
    finite = dvals > 1e-10
    alpha = np.median(raw[:, :, finite] / dvals[finite], axis=2)
    return sign_boundary(np.log(alpha + 1e-12)), alpha


def run_window(pairs, dists, sw_vals, sb_vals, L, d, S, gen, res_note="",
               independent=False):
    g_field, raw = compute_fields(pairs, sw_vals, sb_vals, L, d, S, gen,
                                  independent=independent)
    chi_bnd = sign_boundary(g_field)
    Dchi, r2chi = box_count_dimension(chi_bnd)
    out = dict(sw=sw_vals, sb=sb_vals, g=g_field, raw=raw,
               chi_boundary=chi_bnd, D_chi=Dchi, r2_chi=r2chi, alpha={})
    for name, dvals in dists.items():
        b, a = alpha_boundary(raw, dvals)
        Da, r2a = box_count_dimension(b)
        out["alpha"][name] = dict(boundary=b, field=a, D=Da, r2=r2a)
    print(f"  [{res_note}] chi*=0 boundary: D={Dchi:.3f} (R2={r2chi:.3f}) | " +
          " ".join(f"{n}:D={out['alpha'][n]['D']:.2f}" for n in dists))
    return out


def make_figure(res_out, outdir, tag):
    o = res_out
    if plt is None:                    # headless/mpl-free (the cluster): save raw arrays so the
        np.savez_compressed(           # figure can be regenerated locally; skip the PNG.
            os.path.join(outdir, f"fractal_frontier_{tag}.npz"),
            g=o["g"], sw=o["sw"], sb=o["sb"], chi_boundary=o["chi_boundary"])
        print(f"  [no matplotlib] saved arrays fractal_frontier_{tag}.npz (D in stdout)")
        return
    ext = [o["sb"][0], o["sb"][-1], o["sw"][0], o["sw"][-1]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    im = ax.imshow(np.sign(o["g"]), origin="lower", aspect="auto", cmap="RdBu_r",
                   extent=ext, vmin=-1, vmax=1)
    ax.set_title(f"(a) ordered(blue)/chaotic(red)  chi*=0 boundary\nbox-dim D="
                 f"{o['D_chi']:.3f} (R2={o['r2_chi']:.2f})")
    ax.set_xlabel(r"$\sigma_b^2$"); ax.set_ylabel(r"$\sigma_w^2$")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[1]
    ax.imshow(o["chi_boundary"], origin="lower", aspect="auto", cmap="Greys",
              extent=ext)
    ax.set_title("(b) extracted chi*=0 frontier (box-counted)")
    ax.set_xlabel(r"$\sigma_b^2$"); ax.set_ylabel(r"$\sigma_w^2$")
    ax = axes[2]
    ax.imshow(np.sign(o["g"]), origin="lower", aspect="auto", cmap="RdBu_r",
              extent=ext, vmin=-1, vmax=1, alpha=0.35)
    colors = {"WL": "#0b7285", "effres": "#e8590c"}
    for name in o["alpha"]:
        b = o["alpha"][name]["boundary"]
        ys, xs = np.where(b)
        ax.scatter(o["sb"][xs], o["sw"][ys], s=3,
                   color=colors.get(name, "k"),
                   label=f"{name} alpha=1 (D={o['alpha'][name]['D']:.2f})")
    ax.set_title("(c) distance-dependent alpha=1 contours\n(same fractal, re-labelled)")
    ax.set_xlabel(r"$\sigma_b^2$"); ax.set_ylabel(r"$\sigma_w^2$")
    ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Fractal frontier on graphs (GIN) — {tag}", y=1.02)
    plt.tight_layout()
    p = os.path.join(outdir, f"fractal_frontier_{tag}.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print("  wrote", p)


def run_mpnn(smoke, seed, outdir):
    from ip_final_complete import seed_everything, generate_graph_pool, \
        wl_distance
    import torch
    os.makedirs(outdir, exist_ok=True)
    print(f"=== fractal frontier seed={seed} outdir={outdir} ===")
    if smoke:
        res, npairs, S, L, d, zooms = 40, 8, 4, 24, 32, 1
    else:  # the cluster high-res: deep net (clean chi* Lyapunov estimate) + scale range
        res, npairs, S, L, d, zooms = 260, 16, 24, 64, 48, 5
    rng = seed_everything(seed)
    gen = torch.Generator(device=ipc_DEVICE()); gen.manual_seed(seed)
    pairs = generate_graph_pool(rng, npairs)
    dwl = np.array([wl_distance(a, b, L) for a, b in pairs])
    deff = np.array([effres_distance(a, b) for a, b in pairs])
    # sanity: the witness pair (index 0) is 1-WL-equivalent but effres-distinct
    print(f"witness pair 0: d_WL={dwl[0]:.3f} (expect 0), "
          f"d_eff={deff[0]:.3f} (expect >0) -> over-discriminative singularity present")
    dists = {"WL": dwl, "effres": deff}

    print(f"=== fractal frontier ({'SMOKE' if smoke else 'FULL'}): "
          f"res={res} pairs={npairs} S={S} L={L} zooms={zooms} ===")

    # NOISE NULL: independent per-cell draws -> boundary is sampling noise.
    gen_null = torch.Generator(device=ipc_DEVICE()); gen_null.manual_seed(seed + 1)
    on = run_window(pairs, dists, np.linspace(0.05, 3.0, res),
                    np.linspace(0.05, 3.0, res), L, d, S, gen_null,
                    res_note="NOISE-NULL (independent per-cell draws)",
                    independent=True)
    print(f"  --> noise-null chi* boundary D={on['D_chi']:.3f} "
          f"(shared-weight D should be clearly BELOW this)")

    # zoom protocol: recenter each finer window on the current boundary's mass
    win = (0.05, 3.0, 0.05, 3.0)   # (sw_lo, sw_hi, sb_lo, sb_hi)
    Ds = []
    for z in range(zooms):
        sw_vals = np.linspace(win[0], win[1], res)
        sb_vals = np.linspace(win[2], win[3], res)
        o = run_window(pairs, dists, sw_vals, sb_vals, L, d, S, gen,
                       res_note=f"zoom{z} sw[{win[0]:.2f},{win[1]:.2f}]")
        make_figure(o, outdir, f"{'smoke' if smoke else 'full'}_zoom{z}")
        Ds.append(o["D_chi"])
        # recenter on chi* boundary bounding box, shrink by ~2x
        ys, xs = np.where(o["chi_boundary"])
        if len(ys) < 5:
            print("  boundary too sparse to zoom further"); break
        cw = sw_vals[ys]; cb = sb_vals[xs]
        rw = (cw.max() - cw.min()) or 0.5; rb = (cb.max() - cb.min()) or 0.5
        cwm, cbm = cw.mean(), cb.mean()
        win = (max(0.02, cwm - rw / 2), cwm + rw / 2,
               max(0.02, cbm - rb / 2), cbm + rb / 2)
    print(f"\nbox-counting dimension across zoom levels: {['%.3f' % x for x in Ds]}")
    print(f"mean D_chi = {np.mean(Ds):.3f} +/- {np.std(Ds):.3f}  | "
          f"noise-null D = {on['D_chi']:.3f}")
    if smoke:
        print("NOTE: at smoke resolution (res=40) the box-counting scale range is "
              "tiny and D is UNRELIABLE (low R2, marginal vs null). This run only "
              "validates the pipeline. The scientific measurement is the high-res "
              "the cluster run (--full: res=260, L=64, S=24, 5 zooms).")
    else:
        verdict = ("FRACTAL (stable, clearly below noise null)"
                   if (np.std(Ds) < 0.06 and np.mean(Ds) < on["D_chi"] - 0.15
                       and np.mean(Ds) > 1.05)
                   else "INCONCLUSIVE / near-smooth or noise-like")
        print(f"VERDICT: {verdict}. A genuine fractal frontier requires D stable "
              f"across the {zooms} zooms, clearly below the noise null, and >1.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20260713)  # ip_final_complete.SEED
    ap.add_argument("--outdir", default="fractal_out")
    args = ap.parse_args()
    if args.smoke or args.full:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        run_mpnn(smoke=args.smoke, seed=args.seed, outdir=args.outdir)
    else:
        ok = selftest()
        sys.exit(0 if ok else 1)
