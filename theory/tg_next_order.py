#!/usr/bin/env python3
"""T-g (exploratory, 2026-09-24): which term carries the next-order correction to the window law?

At each width's stored exact-chain crossing mu_x = log g_x (theory_out/reduced_chain_true*.json, tanh, sigma_b = 0) this runs
the chain again and splits F * 2chi into
    T1 = F E_pi Lambda(q),   Lambda(q) = log m(q) - log(Phi(q)/q)     (eq. Hexp; -> F nu^2/3 = s_x^2 at leading order, eq. Lambda)
    TA = F E_pi[rho^2 q K(q)], K(q) = -E[(phi'^2)''(sqrt(q) xi)]    (the alignment cost; -> 1, eq. align1F)
    TR = F * 2chi - T1 + TA                                          (the remainder R of eq. Hexp; -> 0)
Since F 2chi = 0 at the crossing, s_x^2 - 1 = -(T1 - s_x^2) + (TA - 1) - TR: the sqrt(F)-scaled pieces say which term carries
the O(F^-1/2) correction to s_x.
2chi uses the same zero-mean controls as reduced_chain.true_exponent. Usage: python theory/tg_next_order.py [--procs 64]
"""
import glob, json, math, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import digamma
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import reduced_chain as RC

X, W = np.polynomial.hermite_e.hermegauss(120); W = W / W.sum()
SEEDS = 16


def logglin(F):
    return -(digamma(F / 2) - math.log(F / 2))


def roots():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "theory_out", "reduced_chain_true*.json"))):
        for r in json.load(open(f)).values():
            if isinstance(r, dict) and r.get("act") == "tanh" and not r.get("bipartite"):
                out[r["F"]] = float(np.nanmean(r["roots"]))
    return out


def run(arg):
    F, mu, seed = arg
    phi, dphi = RC.act_fns("tanh"); rng = np.random.default_rng(seed); g = np.array([math.exp(mu)])
    L = int(min(4e5, max(4e4, 120 * F))); burn = int(40 * math.sqrt(F) + 2000)
    q = np.array([2 * (mu - 1 / F) + 1e-3]); rho = np.zeros(1); y = lam = al = 0.0
    for l in range(burn + L):
        r = RC.step(q, rho, g, F, 0.0, rng, phi, dphi)
        if l >= burn:
            y += float((np.log(r["B"] / r["Sz"]) - np.log(r["A"] / (q * r["Sx"])))[0])
            z = math.sqrt(q[0]) * X; sh2 = 1 / np.cosh(z) ** 2; th = np.tanh(z)
            m, Phi = float((W * sh2 ** 2).sum()), float((W * th ** 2).sum())
            K = -float((W * (16 * sh2 ** 2 * th ** 2 - 4 * sh2 ** 3)).sum())          # -(sech^4)''
            lam += math.log(m) - math.log(Phi / q[0]); al += float(rho[0] ** 2) * q[0] * K
        q, rho = r["q"], r["rho"]
    return F * y / L, F * lam / L, F * al / L


def main(procs):
    R = roots(); Fs = [F for F in (64, 128, 256, 512, 1024, 2048) if F in R]
    with Pool(procs) as P:
        res = P.map(run, [(F, R[F], 500 + k) for F in Fs for k in range(SEEDS)])
    out = {}
    for i, F in enumerate(Fs):
        a = np.array(res[i * SEEDS:(i + 1) * SEEDS]); tot, T1, TA = a[:, 0], a[:, 1], a[:, 2]; TR = tot - T1 + TA
        s = (R[F] - logglin(F)) * math.sqrt(F / 3); rf = math.sqrt(F)
        se = lambda v: float(v.std(ddof=1) / math.sqrt(SEEDS))
        pieces = dict(Lambda=-(T1 - s * s) * rf, align=(TA - 1) * rf, R=-TR * rf)      # s_x^2 - 1 = sum / sqrt(F)
        out[F] = dict(s_x=s, F2chi=[float(tot.mean()), se(tot)], T1=[float(T1.mean()), se(T1)], TA=[float(TA.mean()), se(TA)],
                      TR=[float(TR.mean()), se(TR)], **{k + "_sqrtF": [float(v.mean()), se(v)] for k, v in pieces.items()},
                      lhs_sqrtF=(s * s - 1) * rf)
        print(f"F={F:5d} s_x={s:.4f} F2chi={tot.mean():+.3f}±{se(tot):.3f} T1={T1.mean():.4f} TA={TA.mean():.4f} TR={TR.mean():+.4f}  | "
              f"sqrtF(s^2-1)={(s*s-1)*rf:.3f} = Lambda {pieces['Lambda'].mean():+.3f}±{se(pieces['Lambda']):.3f}"
              f" + align {pieces['align'].mean():+.3f}±{se(pieces['align']):.3f} + R {pieces['R'].mean():+.3f}±{se(pieces['R']):.3f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "tg_next_order.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64)
