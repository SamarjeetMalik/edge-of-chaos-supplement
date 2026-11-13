#!/usr/bin/env python3
"""R5 (exploratory, 2026-09-25): the boundary-layer diffusion limit of the exact chain, and the sharp constant.

On the time scale of F layers, with x = F nu, Q = F q and Y = log Q, the chain (Y, rho) should converge to the diffusion
    dY   = (x - c Q) dt + sqrt(2) dW1,
    drho = -(1/2) rho (1 - rho^2)(1 + K Q) dt + (1 - rho^2) dW2,      corr(dW1, dW2) = rho / sqrt(2),
with c = 6|a| and K = K(0) = 12|a| = 2c (tanh: c = 2, K = 4). Its consequences: Q ~ Gamma(x, c) at stationarity, and the
stationary cost E[K Q rho^2] = min(1, 2x), because d log(1 - rho^2) has drift K Q rho^2 - 1 and the corner repels iff 2x > 1.
Checks:
  generator  one-step conditional moments of the exact chain (reduced_chain.step) at small q, scaled by F, against the
             coefficients above
  sde        Euler-Maruyama simulation of the diffusion: E Q against x/c, and E[K Q rho^2] against min(1, 2x)
Usage: python theory/r5_diffusion.py generator | sde [--procs 32]  -> theory_out/r5_diffusion_<mode>.json
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)

C_T, K_T = 2.0, 4.0                                        # tanh: c = 6|a| = 2, K(0) = 12|a| = 4


def _gen_cell(a):
    """Conditional one-step moments at (Q, rho), with control variates: the drifts are regressed on six zero-mean channel
    statistics (their means are known exactly), which removes the O(1) martingale noise and leaves the O(1/F) drift."""
    Q, rho, F, x, N, seed = a
    import reduced_chain as RC
    from scipy.special import digamma
    phi, dphi = RC.act_fns("tanh"); lg = x / F - (digamma(F / 2) - math.log(F / 2))
    rng = np.random.default_rng(seed); rows = []
    for _ in range(N // 20000):
        X = rng.standard_normal((20000, F)); E = rng.standard_normal((20000, F)); q = np.full(20000, Q / F)
        r = RC.step(q, np.full(20000, rho), np.full(20000, math.exp(lg)), F, 0.0, rng, phi, dphi, x=X, e=E)
        dY = np.log(r["q"] / q); dr = r["rho"] - rho; rt = math.sqrt(F)
        U = np.stack([(X * E).sum(1) / rt, (X * X - 1).sum(1) / rt, (E * E - 1).sum(1) / rt, (X ** 4 - 3).sum(1) / rt,
                      (X ** 3 * E).sum(1) / rt, (X * X * E * E - 1).sum(1) / rt], 1)
        rows.append(np.column_stack([dY, dr, U]))
    D = np.vstack(rows); U = np.column_stack([np.ones(len(D)), D[:, 2:]]); out = dict(Q=Q, rho=rho, F=F)
    for j, k in ((0, "Y"), (1, "r")):
        beta, *_ = np.linalg.lstsq(U, D[:, j], rcond=None); res = D[:, j] - U @ beta
        out["E" + k] = F * beta[0]; out["se_E" + k] = F * res.std() / math.sqrt(len(D)); out["V" + k] = F * D[:, j].var()
    out["Cov"] = F * np.cov(D[:, 0], D[:, 1])[0, 1]
    out.update(pred_EY=x - C_T * Q, pred_Er=-0.5 * rho * (1 - rho * rho) * (1 + K_T * Q), pred_VY=2.0,
               pred_Vr=(1 - rho * rho) ** 2, pred_Cov=rho * (1 - rho * rho))
    return out


def generator(procs):
    from multiprocessing import Pool
    cells = [(Q, rho, F, 1.0, 400000, 11 + i) for i, (Q, rho, F) in
             enumerate((Q, rho, F) for F in (256, 1024) for Q in (0.25, 1.0, 3.0) for rho in (0.0, 0.5, 0.9))]
    with Pool(procs) as P:
        out = P.map(_gen_cell, cells)
    print("   F    Q    rho | F E[dY] (pred)        | F Var dY | F E[drho] (pred)             | F Var drho (pred) | F Cov (pred)")
    for m in out:
        print(f" {m['F']:4d} {m['Q']:4.2f}  {m['rho']:3.1f} | {m['EY']:+.3f} ({m['pred_EY']:+.3f}) ±{m['se_EY']:.3f} | {m['VY']:.3f}    "
              f"| {m['Er']:+.4f} ({m['pred_Er']:+.4f}) ±{m['se_Er']:.4f} | {m['Vr']:.4f} ({m['pred_Vr']:.4f})  | {m['Cov']:+.4f} ({m['pred_Cov']:+.4f})")
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r5_diffusion_generator.json"), "w"), indent=1)


def _sde(a):
    """Euler-Maruyama in (Y, eta = atanh rho), where the noise is additive:
    d eta = (1/2) tanh(eta) (1 - K Q) dt + dW2,   dY = (x - c Q) dt + sqrt(2) dW1,   corr(dW1, dW2) = tanh(eta) / sqrt(2).
    Returns the time averages of K Q rho^2, Q and rho^2, and the fraction of time with rho^2 > 0.99."""
    x, seed, dt, T = a
    rng = np.random.default_rng(seed); M = 64; burn = T // 8
    Y = np.full(M, math.log(x / C_T)); eta = np.zeros(M); acc = np.zeros(4); n = 0
    for t in range(T + burn):
        Q = np.exp(Y); r = np.tanh(eta); z1 = rng.standard_normal(M); z2 = rng.standard_normal(M)
        cr = r / math.sqrt(2); w2 = cr * z1 + np.sqrt(1 - cr * cr) * z2
        Y = Y + (x - C_T * Q) * dt + math.sqrt(2 * dt) * z1
        eta = eta + 0.5 * r * (1 - K_T * Q) * dt + math.sqrt(dt) * w2
        if t >= burn:
            r2 = r * r; acc += (np.mean(K_T * Q * r2), Q.mean(), r2.mean(), np.mean(r2 > 0.99)); n += 1
    return (acc / n).tolist()


def sde(procs):
    from multiprocessing import Pool
    xs = (0.1, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 4.0)
    jobs = [(x, 100 + 10 * i + j, dt, int(round(Tt / dt))) for i, x in enumerate(xs) for j, (dt, Tt) in enumerate(((4e-3, 2000.0), (1e-3, 1000.0)))]
    with Pool(procs) as P:
        res = P.map(_sde, jobs)
    out = []
    print("   x   dt     | E[K Q rho^2] (min(1, 2x)) | E Q (x/c)       | E rho^2 | P(rho^2 > .99)")
    for (x, _, dt, _), (c, eq, r2, pc) in zip(jobs, res):
        out.append(dict(x=x, dt=dt, cost=c, pred=min(1.0, 2 * x), EQ=eq, pred_EQ=x / C_T, Erho2=r2, corner=pc))
        print(f" {x:4.2f}  {dt:.0e} | {c:.4f} ({min(1, 2 * x):.4f})          | {eq:.4f} ({x / C_T:.4f}) | {r2:.4f}  | {pc:.4f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r5_diffusion_sde.json"), "w"), indent=1)


def _chain(a):
    """The exact chain (tanh, sigma_b = 0) at log g = log g_lin + x/F, independent draws per cell: time averages over
    [burn, burn + T] (time in units of F layers) of K Q rho^2, Q, rho^2 and 1{rho^2 > .99}, in two halves."""
    x, F, T, seed = a
    import reduced_chain as RC
    from scipy.special import digamma
    phi, dphi = RC.act_fns("tanh"); M = 16; rng = np.random.default_rng(seed)
    g = np.full(M, math.exp(math.log(F / 2) - digamma(F / 2) + x / F)); q = np.full(M, x / (C_T * F)); rho = np.zeros(M)
    burn = 50 * F; L = int(T * F); acc = np.zeros((2, 4))
    for l in range(burn + L):
        if l >= burn:
            h = int(l - burn >= L // 2); r2 = rho * rho; Q = F * q
            acc[h] += (np.mean(K_T * Q * r2), Q.mean(), r2.mean(), np.mean(r2 > 0.99))
        r = RC.step(q, rho, g, F, 0.0, rng, phi, dphi); q, rho = r["q"], r["rho"]
    return (acc / (L // 2)).tolist()


def chain(procs):
    from multiprocessing import Pool
    jobs = [(x, F, 1200.0, 500 + 7 * i + k) for i, (x, F) in enumerate((x, F) for F in (64, 256, 1024) for x in (0.25, 0.6, 1.0, 2.0))
            for k in range(2)]
    with Pool(procs) as P:
        res = P.map(_chain, jobs)
    out = []
    print("   F     x  | cost 1st half, 2nd half (min(1, 2x)) | F E q (x/c) | E rho^2 (1/2x) | P(rho^2 > .99)")
    for i in range(0, len(jobs), 2):
        x, F = jobs[i][:2]; A = np.array(res[i] + res[i + 1]).reshape(2, 2, 4).mean(0)
        out.append(dict(x=x, F=F, halves=A.tolist(), pred=min(1.0, 2 * x)))
        print(f" {F:5d} {x:4.2f} | {A[0, 0]:.4f}, {A[1, 0]:.4f} ({min(1, 2 * x):.3f})             | {A[:, 1].mean():.4f} ({x / C_T:.4f}) "
              f"| {A[:, 2].mean():.4f} ({min(1, 1 / (2 * x)):.4f}) | {A[:, 3].mean():.4f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r5_diffusion_chain.json"), "w"), indent=1)


def _sde_corner(a):
    """The diffusion plus the chain's corner injection: at rho = +-1 one step of the exact chain puts
    E[1 - rho'^2] = 24 a^2 q^2 (measured 2.63 Q^2/F^2 at F = 1024 against 24 a^2 = 8/3), i.e. 24 a^2 Q^2 / F per unit time, which in
    eta adds the drift -sign(eta) 12 a^2 Q^2 cosh(eta)^2 / F. Same outputs as _sde."""
    x, F, seed, dt, T = a
    rng = np.random.default_rng(seed); M = 64; burn = T // 8; k24 = 8.0 / 3.0
    Y = np.full(M, math.log(x / C_T)); eta = np.zeros(M); acc = np.zeros(4); n = 0
    for t in range(T + burn):
        Q = np.exp(Y); r = np.tanh(eta); z1 = rng.standard_normal(M); z2 = rng.standard_normal(M)
        cr = r / math.sqrt(2); w2 = cr * z1 + np.sqrt(1 - cr * cr) * z2
        corner = np.minimum(0.5 * k24 * Q * Q * np.cosh(np.minimum(np.abs(eta), 30)) ** 2 / F * dt, 0.1)
        Y = Y + (x - C_T * Q) * dt + math.sqrt(2 * dt) * z1
        eta = eta + 0.5 * r * (1 - K_T * Q) * dt + math.sqrt(dt) * w2 - np.sign(eta) * corner
        if t >= burn:
            r2 = r * r; acc += (np.mean(K_T * Q * r2), Q.mean(), r2.mean(), np.mean(r2 > 0.99)); n += 1
    return (acc / n).tolist()


def sde_corner(procs):
    from multiprocessing import Pool
    jobs = [(x, F, 900 + i, 1e-3, 1000000) for i, (F, x) in enumerate((F, x) for F in (64, 256, 1024) for x in (0.25, 0.6, 1.0, 2.0))]
    with Pool(procs) as P:
        res = P.map(_sde_corner, jobs)
    ch = {(d["F"], d["x"]): np.array(d["halves"]).mean(0) for d in json.load(open(os.path.join(ROOT, "theory_out", "r5_diffusion_chain.json")))}
    out = []
    print("   F     x  | cost: diffusion+corner / exact chain | E rho^2: diff+corner / chain | P(rho^2 > .99): diff+corner / chain")
    for (x, F, *_), (c, eq, r2, pc) in zip(jobs, res):
        k = ch.get((F, x)); out.append(dict(x=x, F=F, cost=c, EQ=eq, Erho2=r2, corner=pc, chain=None if k is None else k.tolist()))
        print(f" {F:5d} {x:4.2f} | {c:.4f} / {k[0]:.4f}                     | {r2:.4f} / {k[2]:.4f}              | {pc:.4f} / {k[3]:.4f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "r5_diffusion_sde_corner.json"), "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 16
    {"generator": lambda: generator(procs), "sde": lambda: sde(procs), "chain": lambda: chain(procs), "corner": lambda: sde_corner(procs)}[mode]()
