#!/usr/bin/env python3
"""S2': reservoir accuracy is governed by the total log-gain (pre-registration: experiments/PREREG_s2p_loggain.md).

Same reservoir as the Stage A pilot (s2_reservoir.py): H^{l+1} = phi(sigma_s H^l W_s^l + (1/2)(A/mu_max) H^l W_n^l), sigma_s^2 = g - 1/4,
sigma_b = 0, H^0 = 1, fresh weights per layer shared by all graphs and gains within a seed. One pass to depth 8F records, at
L in {F, 2F, 4F, 8F}:
  * mean-pooled features (ridge readout, 10-fold stratified CV, inner 5-fold lambda), and
  * Gamma_L(s): the dataset mean over graphs of log(|V^L| / |V^0|), the realized tangent log-gain (one random unit tangent per graph).
chi_hat(s) = (Gamma_8F - Gamma_4F) / (4F) is the reservoir's exponent. Its first sign change s_x defines the measured band [0, s_x].
Arms: tanh; linear (control; the exponent is then the linear one).
Usage: python experiments/s2p_reservoir.py time | run [--procs 180] | analyze
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import s2_reservoir as S2

OUT = os.path.join(ROOT, "theory_out", "s2p_reservoir")
DATASETS = ("MUTAG", "PTC_MR", "PROTEINS", "NCI1", "IMDB-BINARY", "IMDB-MULTI")
WIDTHS = (16, 32, 64)
LMULT = (1, 2, 4, 8)
S_GRID = np.round(np.arange(-1.5, 4.01, 0.25), 2)
ARMS = ("tanh", "linear")
SEEDS = 8


def run_reservoir(As, F, arm, seed):
    rng = np.random.default_rng(60000 + seed); Lmax = 8 * F
    Ws = [rng.standard_normal((F, F)) / math.sqrt(F) for _ in range(Lmax)]
    Wn = [rng.standard_normal((F, F)) / math.sqrt(F) for _ in range(Lmax)]
    gs = S2.glin(F) * np.exp(S_GRID * math.sqrt(3 / F)); ss = np.sqrt(np.maximum(gs - 0.25, 0))[:, None, None]
    G = len(S_GRID); X = np.zeros((len(LMULT), G, len(As), F)); Gam = np.zeros((len(LMULT), G))
    trng = np.random.default_rng(70000 + seed)
    for j, A in enumerate(As):
        n = A.shape[0]; H = np.ones((G, n, F)); V = np.broadcast_to(trng.standard_normal((n, F)), (G, n, F)).copy()
        V /= np.linalg.norm(V, axis=(1, 2), keepdims=True); lg = np.zeros(G)
        for l in range(Lmax):
            Z = ss * (H @ Ws[l]) + 0.5 * ((A @ H) @ Wn[l]); U = ss * (V @ Ws[l]) + 0.5 * ((A @ V) @ Wn[l])
            if arm == "linear":
                sc = np.linalg.norm(Z, axis=(1, 2), keepdims=True) / math.sqrt(n * F) + 1e-300; H = Z / sc; V = U
            else:
                H = np.tanh(Z); V = (1 - H * H) * U
            nv = np.linalg.norm(V, axis=(1, 2)); lg += np.log(nv); V /= nv[:, None, None]
            if (l + 1) % F == 0 and (l + 1) // F in LMULT:
                i = LMULT.index((l + 1) // F); X[i, :, j] = H.mean(1); Gam[i] += lg
    return X, Gam / len(As)


_D = {}


def job(a):
    ds, F, arm, seed = a
    if ds not in _D:
        _D[ds] = S2.load_tu(ds)
    data = _D[ds]; y = np.array([l for _, l in data]); As = [S2.norm_adj(G) for G, _ in data]
    X, Gam = run_reservoir(As, F, arm, seed); rng = np.random.default_rng(seed)
    acc = [[S2.ridge_cv_acc(X[i, k], y, rng) if np.all(np.isfinite(X[i, k])) else float("nan") for k in range(len(S_GRID))]
           for i in range(len(LMULT))]
    return dict(ds=ds, F=F, arm=arm, seed=seed, s=S_GRID.tolist(), L=[m * F for m in LMULT], acc=acc, gamma=Gam.tolist())


def run(procs):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    tasks = [(ds, F, arm, k) for ds in DATASETS for F in sorted(WIDTHS, reverse=True) for arm in ARMS for k in range(SEEDS)]
    todo = [t for t in tasks if not os.path.exists(os.path.join(OUT, "{}_F{}_{}_s{}.json".format(*t)))]
    with get_context("fork").Pool(procs) as P:
        for r in P.imap_unordered(job, todo, chunksize=1):
            json.dump(r, open(os.path.join(OUT, f"{r['ds']}_F{r['F']}_{r['arm']}_s{r['seed']}.json"), "w"))
            print(f"stored {r['ds']} F={r['F']} {r['arm']} seed {r['seed']}", flush=True)


def binned_msr(x, yv, nb=12):
    """Mean squared residual of yv after subtracting quantile-bin means of x."""
    q = np.quantile(x, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nb - 1)
    m = np.array([yv[b == k].mean() if np.any(b == k) else 0.0 for k in range(nb)])
    return float(np.mean((yv - m[b]) ** 2))


def analyze():
    """Registered analysis: see PREREG_s2p_loggain.md."""
    import glob
    files = sorted(glob.glob(os.path.join(OUT, "*.json")))   # sorted (2026-11-11): directory order made the bootstrap ends machine-dependent;
    if not files:                                            # the stored s2p_analysis.json is the original (directory-order) output, verdict unchanged
        raise SystemExit(f"no per-seed outputs in {OUT}; they ship with the supplement, or run `s2p_reservoir.py run` first")
    R = [json.load(open(p)) for p in files]; rng = np.random.default_rng(0); B = 2000
    S = np.array(R[0]["s"]); out = {"datasets": {}}
    def pts(rs):
        """Seed-mean points pooled over (F, L, s): accuracy, measured log-gain Gamma, linear log-gain, s."""
        acc, gam, glin_, sv = [], [], [], []
        for F in WIDTHS:
            sub = [r for r in rs if r["F"] == F]
            if not sub:
                continue
            A = np.nanmean([r["acc"] for r in sub], 0); Gm = np.mean([r["gamma"] for r in sub], 0)
            A = A - np.nanmean(A)            # centre within F: readout capacity grows with F, a baseline neither covariate explains
            for i, m in enumerate(LMULT):
                L = m * F; nu = S * math.sqrt(3 / F)
                acc += list(A[i]); gam += list(Gm[i]); glin_ += list(L * nu / 2); sv += list(S)
        return map(np.array, (acc, gam, glin_, sv))
    n1 = n1r = n3 = 0
    for ds in DATASETS:
        rs = [r for r in R if r["ds"] == ds and r["arm"] == "tanh"]
        if not rs:
            continue
        seeds = sorted({r["seed"] for r in rs})
        def stat(sd):
            sub = [r for r in rs if r["seed"] in sd]
            a, g, gl, sv = pts(sub); ok = np.isfinite(a)
            return binned_msr(g[ok], a[ok]) / binned_msr(gl[ok], a[ok]), binned_msr(g[ok], a[ok]) / binned_msr(sv[ok], a[ok])
        pt = stat(seeds); bs = np.array([stat(list(rng.choice(seeds, len(seeds)))) for _ in range(B)])
        lo, hi = np.nanpercentile(bs[:, 0], [2.5, 97.5]); lo2, hi2 = np.nanpercentile(bs[:, 1], [2.5, 97.5])
        H1 = bool(hi < 1); H1r = bool(lo > 1)
        # H3: the measured band at L = 8F, per F
        h3 = {}
        for F in WIDTHS:
            sub = [r for r in rs if r["F"] == F]
            chi = np.mean([(np.array(r["gamma"][3]) - np.array(r["gamma"][2])) / (4 * F) for r in sub], 0)
            idx = [i for i in range(len(S) - 1) if chi[i] < 0 <= chi[i + 1]]
            sx = float(S[idx[0]] - chi[idx[0]] * (S[idx[0] + 1] - S[idx[0]]) / (chi[idx[0] + 1] - chi[idx[0]])) if idx else float("nan")
            Aall = np.array([r["acc"][3] for r in sub])            # (seeds, s) at L = 8F
            band = (S >= 0) & (S <= sx); above = S > sx + 0.5
            def h3stat(Aa):
                m = np.nanmean(Aa, 0); return int(np.nanargmax(m)), np.nanmean(m[band]) - np.nanmean(m[above])
            k0, d0 = h3stat(Aall); ks, ds_ = zip(*[h3stat(Aall[rng.integers(0, len(Aall), len(Aall))]) for _ in range(B)])
            p_in = float(np.mean([bool(band[k]) for k in ks])); dlo = float(np.percentile(ds_, 2.5))
            h3[F] = dict(s_x=sx, argmax_s=float(S[k0]), p_argmax_in_band=p_in, drop_above=float(d0), drop_lo=dlo,
                         ok=bool(p_in >= 0.8 and dlo >= 0.02))
        H3 = sum(v["ok"] for v in h3.values()) >= 2
        n1 += H1; n1r += H1r; n3 += H3
        out["datasets"][ds] = dict(ratio_vs_linear_loggain=[float(pt[0]), float(lo), float(hi)], ratio_vs_s=[float(pt[1]), float(lo2), float(hi2)],
                                   H1=H1, H1_refuted=H1r, H3=H3, band=h3)
        print(f"{ds:12s} R_Gamma/R_Gamma_lin {pt[0]:.3f} [{lo:.3f},{hi:.3f}] (vs s: {pt[1]:.3f}) H1 {H1} | H3 {H3} " +
              " ".join(f"F={F}: s_x={v['s_x']:.2f} argmax {v['argmax_s']:+.2f} p_in {v['p_argmax_in_band']:.2f} drop {v['drop_above']:+.3f}"
                       for F, v in h3.items()), flush=True)
    V = "SUPPORTED" if (n1 >= 5 and n3 >= 5) else ("REFUTED" if n1r >= 3 else "INCONCLUSIVE")
    out.update(n_H1=n1, n_H1_refuted=n1r, n_H3=n3, verdict=V)
    print(f"verdict {V}: H1 {n1}/6, H1 refuted {n1r}/6, H3 {n3}/6")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "s2p_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    if mode == "time":
        import time
        for ds in ("NCI1", "PROTEINS"):
            data = S2.load_tu(ds); As = [S2.norm_adj(G) for G, _ in data[:40]]
            for F in (32, 64):
                t = time.time(); run_reservoir(As, F, "tanh", 1); dt = time.time() - t
                print(f"{ds} x40, F={F}: {dt:.1f} s -> full dataset ({len(data)} graphs) ~ {dt * len(data) / 40 / 60:.1f} min per (arm, seed)")
    elif mode == "run":
        run(procs)
    else:
        analyze()
