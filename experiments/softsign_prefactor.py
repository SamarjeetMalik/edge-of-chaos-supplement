#!/usr/bin/env python3
"""Pre-registered test of the kappa_p prefactor: softsign vs tanh on the full MLP (2026-09-14, review round 5).

Written and committed BEFORE running, and before the softsign magnitudes of the existing width corpus
(e1_out/e1_width.json) were looked at.

Theory. The exact mean-field identity (theory/mf_identity.py) gives G(g) - 1 = kappa_p (g - 1)^2 (1 + o(1))
with kappa_2 = 1/3 for tanh (psi = 1 - x^2/3 + ...) and kappa_1 = pi/32 for softsign (psi = 1 - |x| + ...).
The critical-window derivation gives log g_x - log g_lin(F) = (kappa_p F)^(-1/2) (1 + o(1)) for both, so the
displacement ratio softsign/tanh tends to sqrt(kappa_2 / kappa_1) = sqrt(32 / (3 pi)) = 1.843. The exact
reduced chain (theory/reduced_chain.py, true stationary exponent) gives C_q displacements over C_lin(F) of
    softsign 20.95 / 14.14 / 9.81 %  and  tanh 11.39 / 7.65 / 5.32 %  at F = 128 / 256 / 512,
ratios 1.84 / 1.85 / 1.84 (theory_out/reduced_chain_true_e2pred.json, reduced_chain_true_softsign.json).
A reading in which the displacement is a generic finite-width effect of similar size for any saturating odd
activation predicts a ratio near 1.

Design. MLP (A = [[2]], sigma_n = 1/4), softsign, sigma_b = 0, F in {128, 256, 512, 1024}, L = 2560, S = 8,
8 seed groups (SEEDS), 64-point grid [0.97, hi] x exact baseline with hi = 1.45 / 1.35 / 1.3 / 1.25, the
estimator of experiments/scaling_study.py. The tanh comparison is the existing L = 2560 row of
iclr_out/scaling_mlp.jsonl at the same F (same estimator, S, seeds).

DECISION RULE. Ratio R_F = softsign displacement / tanh displacement, 95% CI by independent bootstrap of the
8 groups of each activation (10,000 resamples).
  SUPPORTED   if at F = 256 and at F = 512 the CI contains 1.84 and excludes 1.3;
  FALSIFIED   if at F = 256 or at F = 512 the CI lies entirely outside [1.47, 2.21] (1.84 +/- 20%);
  otherwise INCONCLUSIVE. F = 128 and F = 1024 are secondary, reported without a separate verdict.
Also reported: each softsign value against its chain C_q prediction.

Usage: python experiments/softsign_prefactor.py -> iclr_out/softsign_prefactor.jsonl, then --analyze
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from scaling_study import field  # noqa: E402

HI = {128: 1.45, 256: 1.35, 512: 1.3, 1024: 1.25}
PRED = {128: 20.95, 256: 14.14, 512: 9.81}

def run():
    out = os.path.join(ROOT, "iclr_out", "softsign_prefactor.jsonl")
    done = {json.loads(l)["F"] for l in open(out)} if os.path.exists(out) else set()
    for F in (128, 256, 512, 1024):
        if F in done:
            continue
        t = time.time()
        r = field(np.array([[2.0]]), "softsign", F, 2560, 8, 0.97, HI[F], 64); r.update(graph="mlp", secs=time.time() - t)
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"softsign F={F:5d} L=2560 disp {r['disp_pct']:+6.2f}% [{r['lo']:+.2f},{r['hi']:+.2f}] groups {r['groups']}/8 {r['secs']:.0f}s", flush=True)

def analyze():
    ss = {r["F"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "softsign_prefactor.jsonl")))}
    th = {r["F"]: r for r in map(json.loads, open(os.path.join(ROOT, "iclr_out", "scaling_mlp.jsonl")))
          if r["act"] == "tanh" and r["L"] == 2560}
    rng = np.random.default_rng(0); res = {}
    for F in sorted(ss):
        if F not in th:
            continue
        a = 100 * (np.array(ss[F]["crossing_groups"]) / ss[F]["baseline"] - 1); a = a[np.isfinite(a)]
        b = 100 * (np.array(th[F]["crossing_groups"]) / th[F]["baseline"] - 1); b = b[np.isfinite(b)]
        bs = a[rng.integers(0, a.size, (10000, a.size))].mean(1) / b[rng.integers(0, b.size, (10000, b.size))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[F] = dict(softsign=float(a.mean()), tanh=float(b.mean()), ratio=float(a.mean() / b.mean()), lo=float(lo), hi=float(hi),
                      chain_pred_softsign=PRED.get(F))
        print(f"F={F:5d} softsign {a.mean():6.2f}% (chain C_q {PRED.get(F)})  tanh {b.mean():5.2f}%  ratio {a.mean()/b.mean():.2f} [{lo:.2f}, {hi:.2f}]")
    ok = all(F in res and res[F]["lo"] <= 1.84 <= res[F]["hi"] and res[F]["lo"] > 1.3 for F in (256, 512))
    bad = any(F in res and (res[F]["hi"] < 1.47 or res[F]["lo"] > 2.21) for F in (256, 512))
    verdict = "FALSIFIED" if bad else "SUPPORTED" if ok else "INCONCLUSIVE"
    print("pre-registered verdict:", verdict)
    json.dump(dict(rows=res, verdict=verdict), open(os.path.join(ROOT, "iclr_out", "softsign_prefactor.json"), "w"), indent=1)

if __name__ == "__main__":
    analyze() if "--analyze" in sys.argv else run()
