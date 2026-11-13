#!/usr/bin/env python3
"""Exact finite-width reduction of the MLP tangent exponent to a two-state Markov chain
(2026-09-14, review round 5).

Model (n = 1, A = [[2]], sigma_n = 1/4, so g = sigma_s^2 + 1/4; identical in law to the top block of a
d-regular graph with node-uniform input). With post-activation y and tangent w at layer l, the next
pre-activation and linear tangent increment are z = M^T y + sigma_b b and u = M^T w for one matrix M with
i.i.d. N(0, g/F) entries. Channel pairs (z_a, u_a) are therefore i.i.d. bivariate Gaussian with
    Var z = q = g|y|^2/F + sigma_b^2,   corr(z, u) = rho = (g/F)<y, w> / sqrt(q (g/F)|w|^2),
and (q, rho) is an exact Markov chain. Writing z_a = sqrt(q) x_a, u_a ∝ zeta_a, one step gives
    A = sum phi(z)^2,  B = sum phi'(z)^2 zeta^2,  C = sum phi(z) phi'(z) zeta,
    log |w'|/|w| = 1/2 log(g B / F),  q' = g A / F + sigma_b^2,  rho' = C / sqrt(B (A + F sigma_b^2 / g)).

Modes
  validate  the paper's estimator (H0 = ones, random unit tangent, second-half log-norm mean, S fields
            per group, interpolated first sign change on the same grid, 8 seed groups) against the
            full-matrix values stored in iclr_out/scaling_mlp.jsonl.
  true      the stationary exponent near the crossing, variance-reduced with two zero-mean control
            variates (sigma_b = 0 only): E log(sum zeta^2 / sum x^2) = 0 by exchangeability and the
            telescoping log q_L - log q_0. Crossing located with common random numbers across g.
            Compared with the derivation  log g_x - log g_lin(F) = (kappa_p F)^(-1/2) (1 + o(1)).
Usage: python theory/reduced_chain.py validate [--indep] | true [--quick] [--Fs 64,256] [--acts tanh] [--tag T] [--bip]
"""
import json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, os.path.join(ROOT, "theory"))
import finite_width as FWL                                  # noqa: E402
from mf_identity import kappa                                # noqa: E402

SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]

def act_fns(act):
    if act == "tanh":
        return np.tanh, lambda z: 1.0 - np.tanh(z) ** 2
    if act == "softsign":
        return (lambda z: z / (1.0 + np.abs(z))), (lambda z: 1.0 / (1.0 + np.abs(z)) ** 2)
    raise ValueError(act)

def step(q, rho, g, F, sb, rng, phi, dphi, x=None, e=None):
    """One exact transition for a batch of cells. q, rho, g: arrays (nc,). Returns dict."""
    nc = q.size
    if x is None:
        x = rng.standard_normal((nc, F)); e = rng.standard_normal((nc, F))
    zeta = rho[:, None] * x + np.sqrt(np.clip(1.0 - rho * rho, 0.0, 1.0))[:, None] * e
    z = np.sqrt(q)[:, None] * x
    ph, dp = phi(z), dphi(z)
    A = (ph * ph).sum(1); B = (dp * dp * zeta * zeta).sum(1); C = (ph * dp * zeta).sum(1)
    return dict(A=A, B=B, C=C, Sx=(x * x).sum(1), Sz=(zeta * zeta).sum(1),
                q=g * A / F + sb * sb, rho=np.clip(C / np.sqrt(B * (A + F * sb * sb / g)), -1.0, 1.0))

# ---------------------------------------------------------------------------------------------- validate
def paper_field(ss, F, L, S, seed, act, sb=0.0, crn=True):
    """Chain version of e1_width.growth_field_act for the MLP: returns chi-hat per grid point, S-averaged.

    crn=True shares the channel draws across grid points within a realization, mirroring the full
    simulation, which shares its weight matrices across the grid (S must then be 1 per call)."""
    phi, dphi = act_fns(act)
    rng = np.random.default_rng(seed)
    nc = ss.size * S
    g = np.repeat(ss ** 2 + 0.25, S)
    # H0 = ones: |y|^2/F = 1. v0 ~ unit random: cos(1, v0) = sum(v0)/(sqrt(F)|v0|).
    v0 = rng.standard_normal((nc, F)); cos0 = v0.sum(1) / (math.sqrt(F) * np.linalg.norm(v0, axis=1))
    q = g + sb * sb
    rho = np.sqrt(g / q) * cos0
    acc = np.zeros(nc)
    for l in range(L):
        if crn:
            x = rng.standard_normal(F); e = rng.standard_normal(F)
            r = step(q, rho, g, F, sb, rng, phi, dphi, x=np.broadcast_to(x, (nc, F)), e=np.broadcast_to(e, (nc, F)))
        else:
            r = step(q, rho, g, F, sb, rng, phi, dphi)
        if l >= L // 2:
            acc += 0.5 * np.log(g * r["B"] / F)
        q, rho = r["q"], r["rho"]
    return (acc / (L - L // 2)).reshape(ss.size, S).mean(1)

def first_cross_interp(ss, y):
    s = np.sign(y); idx = np.where(np.diff(s) != 0)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return float(ss[i] - y[i] * (ss[i + 1] - ss[i]) / (y[i + 1] - y[i]))

def boot_diff(a, b, n=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = a[rng.integers(0, a.size, (n, a.size))].mean(1) - b[rng.integers(0, b.size, (n, b.size))].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def validate(quick, crn=True):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "iclr_out", "scaling_mlp.jsonl"))]
    rows = [r for r in rows if r["act"] == "tanh"]
    todo = [(16, 160), (48, 160), (128, 160), (256, 160), (16, 640), (48, 640), (128, 640), (256, 640),
            (16, 2560), (48, 2560), (512, 160), (1024, 160)]
    if quick:
        todo = [(16, 160), (48, 160), (128, 160)]
    out = []
    for F, L in todo:
        ref = [r for r in rows if r["F"] == F and r["L"] == L]
        if not ref:
            continue
        ref = ref[0]; lo, hi, npts = ref["grid"]; S = ref["S"]
        base = FWL.ray_boundary(F); ss = np.linspace(lo * base, hi * base, npts)
        t = time.time()
        # different random streams from the full simulation (seed offset), same estimator and grid
        per = [first_cross_interp(ss, np.mean([paper_field(ss, F, L, 1, 10_000_019 + b * 7919 + r, "tanh", crn=crn)
                                                for r in range(S)], axis=0)) for b in SEEDS]
        dc = 100 * (np.array(per) / base - 1); dm = 100 * (np.array(ref["crossing_groups"]) / base - 1)
        dc, dm = dc[np.isfinite(dc)], dm[np.isfinite(dm)]
        d, dl, dh = boot_diff(dc, dm)
        row = dict(F=F, L=L, S=S, chain=float(dc.mean()), full=float(dm.mean()), diff=d, diff_lo=dl, diff_hi=dh,
                   agree=bool(dl <= 0 <= dh), secs=time.time() - t)
        out.append(row)
        print(f"F={F:5d} L={L:5d}  chain {row['chain']:6.2f}%  full {row['full']:6.2f}%  diff {d:+5.2f} [{dl:+.2f},{dh:+.2f}]"
              f"  {'agree' if row['agree'] else 'DISAGREE'}  {row['secs']:.0f}s", flush=True)
    p = os.path.join(ROOT, "theory_out", f"reduced_chain_validate{'' if crn else '_indep'}.json"); json.dump(out, open(p, "w"), indent=1)
    print(f"agree {sum(r['agree'] for r in out)}/{len(out)}; wrote {p}")

def meancurve():
    """Exactness of the reduction, free of grid coupling: mean finite-L estimate at fixed sigma_s, chain vs full matrix."""
    from e1_width import growth_field_act
    A = np.array([[2.0]]); sn = np.array([0.25]); out = []; chi2 = 0.0
    for F, L, reps in ((16, 160, 400), (64, 160, 200), (256, 160, 60)):
        ss = np.array([0.85, 0.95, 1.05, 1.2])
        full = np.array([growth_field_act(A, ss, sn, L, F, 900000 + r, act="tanh")[:, 0] for r in range(reps)])
        ch = np.array([paper_field(ss, F, L, 1, 500000 + r, "tanh", crn=False) for r in range(reps)])
        for j, s_ in enumerate(ss):
            d = ch[:, j].mean() - full[:, j].mean(); se = math.sqrt(ch[:, j].var(ddof=1) / reps + full[:, j].var(ddof=1) / reps)
            chi2 += (d / se) ** 2
            out.append(dict(F=F, L=L, sigma_s=float(s_), full=float(full[:, j].mean()), chain=float(ch[:, j].mean()), z=float(d / se)))
            print(f"F={F:4d} L={L} sigma_s={s_:.2f}  full {full[:, j].mean():+.5f}  chain {ch[:, j].mean():+.5f}  z={d/se:+.2f}", flush=True)
    print(f"sum z^2 = {chi2:.2f} on {len(out)} df")
    json.dump(dict(rows=out, chi2=chi2, df=len(out)), open(os.path.join(ROOT, "theory_out", "reduced_chain_meancurve.json"), "w"), indent=1)

# -------------------------------------------------------------------------------------------------- true
def true_exponent(F, act, mus, L, seed, burn, bip=False):
    """2*chi_F at log g = mus (array), sigma_b = 0, variance-reduced, common random numbers across mus."""
    phi, dphi = act_fns(act)
    c, p = {"tanh": (1 / 3, 2), "softsign": (1.0, 1)}[act]
    from mf_identity import M
    rng = np.random.default_rng(seed)
    g = np.exp(mus); nc = g.size
    # bipartite -d block on the graph-active ray (sigma_n^2 d^2 = 1/4): the tangent increment's matrix has
    # correlation beta = (sigma_s^2 - 1/4)/g = (g - 1/2)/g with the state's, so alignment is contracted by beta
    beta = (g - 0.5) / g if bip else np.ones(nc)
    eps0 = np.clip((mus - 1.0 / F) / (2 * c * M(p + 2)), 1e-6, None)
    q = eps0 ** (2.0 / p); rho = np.zeros(nc)
    tot = np.zeros(nc); align = np.zeros(nc); epsm = np.zeros(nc); tail = np.zeros(nc); n = 0
    for l in range(burn + L):
        x = rng.standard_normal(F); e = rng.standard_normal(F)
        r = step(q, rho, g, F, 0.0, rng, phi, dphi, x=np.broadcast_to(x, (nc, F)), e=np.broadcast_to(e, (nc, F)))
        if l >= burn:
            # log T - log S - log(Sz/Sx):  zero-mean controls removed
            tot += np.log(r["B"] / r["Sz"]) - np.log(r["A"] / (q * r["Sx"]))
            eps = q ** (p / 2.0)
            align += 2 * c * p * (p + 1) * M(p) * eps * rho ** 2
            epsm += eps; tail += q * (rho ** 2 >= 0.5); n += 1
        q, rho = r["q"], beta * r["rho"]
    true_exponent.tail = tail / n                   # hypothesis (A): E_pi[q 1{rho^2 >= 1/2}]
    return tot / n, align / n, epsm / n

def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

def true_mode(quick):
    out = {}
    Fs = tuple(int(f) for f in arg("--Fs", "64,256,1024,4096").split(",")) if not quick else (64, 256)
    acts = arg("--acts", "tanh,softsign").split(",")
    tag = arg("--tag", ""); bip = "--bip" in sys.argv
    for act in acts:
        kp = kappa({"tanh": 2, "softsign": 1}[act])
        for F in Fs:
            pred = 1.0 / F + 1.0 / math.sqrt(kp * F)
            mus = 1.0 / F + (pred - 1.0 / F) * (np.linspace(0.55, 1.6, 12) if F >= 64 else np.linspace(0.4, 2.4, 16))
            if bip:
                mus = 1.0 / F + (pred - 1.0 / F) * np.linspace(0.02, 1.0, 16)
            L = int(min(4e5, max(2e4, 60 * F))) if not quick else 5000
            burn = int(40 * math.sqrt(F) + 2000)
            t = time.time(); roots, al, em = [], [], []
            tails = []
            for b in SEEDS[: (8 if not quick else 2)]:
                y, a_, e_ = true_exponent(F, act, mus, L, b, burn, bip=bip)
                roots.append(first_cross_interp(mus, y)); al.append(a_); em.append(e_); tails.append(true_exponent.tail)
            roots = np.array(roots); R = (roots - 1.0 / F) * math.sqrt(kp * F)
            k = int(np.argmin(np.abs(mus - pred)))
            gx = np.exp(roots); base = FWL.ray_boundary(F)
            disp = 100 * (np.sqrt(gx - 0.25) / base - 1)          # ray displacement of C_q over C_lin(F)
            rec = dict(F=F, act=act, bipartite=bip, F_nu_x=float(np.nanmean(roots - 1.0 / F) * F), kappa=kp, L=L, mu_pred=pred, roots=roots.tolist(), R=R.tolist(),
                       Cq_disp_pct=float(np.nanmean(disp)), Cq_disp_se=float(np.nanstd(disp, ddof=1) / math.sqrt(np.isfinite(disp).sum())),
                       R_mean=float(np.nanmean(R)), R_se=float(np.nanstd(R, ddof=1) / math.sqrt(np.isfinite(R).sum())),
                       F_align_at_pred=float(np.mean([a[k] for a in al]) * F),
                       F_tail_A_at_pred=float(np.mean([t_[k] for t_ in tails]) * F), secs=time.time() - t)
            out[f"{act}_F{F}"] = rec
            print(f"{act:8s} F={F:5d} L={L:7d}  C_q disp {rec['Cq_disp_pct']:.2f}% ± {rec['Cq_disp_se']:.2f}  R=(log g_x - 1/F) sqrt(kappa F) = {rec['R_mean']:.3f} ± {rec['R_se']:.3f}"
                  f"   F*E[alignment] at predicted crossing = {rec['F_align_at_pred']:.3f}   F*E[q 1(rho^2>=1/2)] = {rec['F_tail_A_at_pred']:.2e}   {rec['secs']:.0f}s", flush=True)
    p = os.path.join(ROOT, "theory_out", f"reduced_chain_true{tag}.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)

if __name__ == "__main__":
    mode = sys.argv[1]; quick = "--quick" in sys.argv
    if mode == "meancurve":
        meancurve()
    elif mode == "validate":
        validate(quick, crn="--indep" not in sys.argv)
    else:
        true_mode(quick)
