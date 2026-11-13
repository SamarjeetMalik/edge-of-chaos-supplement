#!/usr/bin/env python3
"""E1b out-of-sample test: the C_q batch-gradient slope at settings the model has never seen.
Pre-registration: experiments/PREREG_e1b_oos.md. This file, the predictions (theory_out/e1b_oos_predictions.json)
and the pre-registration are committed together BEFORE --measure is first run.

The model (experiments/e1b_step2b_model.py, fixed 2026-09-19): per input, log||delta_b||^2 does a zero-drift walk
from the output whose across-input variance grows at v = psi'(F/2)(3E c^2/(E c)^2 - 1)/2 per layer, with
c = phi'(sqrt(q*) xi)^2 and q* the mean-field fixed point at the frozen C_q gain; the batch profile is
1/2 log sum_b exp(X_b) over B inputs; slope = minus the least-squares slope over layers >= L/8. Nothing is fitted.

Settings (never measured before; seeds 100..131 are also new):
  S1  F = 128, L = 2048 (L/F = 16), B = 128     new width
  S2  F = 32,  L = 256  (L/F = 8),  B = 128     new depth ratio
  S3  F = 32,  L = 768  (L/F = 24), B = 128     new depth ratio
  S4  F = 32,  L = 512  (L/F = 16), B = 32      new batch size
  S5  F = 32,  L = 512  (L/F = 16), B = 512     new batch size

Usage: --predict (writes the predictions), --measure (32 seeds per setting), --analyze (applies the rule).
"""
import argparse, json, math, os, sys
import numpy as np, torch
from scipy.special import polygamma, digamma

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_depth as E  # noqa: E402

PRED = os.path.join(ROOT, "theory_out", "e1b_oos_predictions.json")
MEAS = os.path.join(ROOT, "theory_out", "e1b_oos_measurements.json")
SEEDS = list(range(100, 132))
SETTINGS = {"S1": (128, 2048, 128), "S2": (32, 256, 128), "S3": (32, 768, 128), "S4": (32, 512, 32), "S5": (32, 512, 512)}


def gx(F):
    if F == 32:
        return E.FROZEN[32]["gx"]                                   # frozen in PREREG_e1_depth.md
    d = json.load(open(os.path.join(ROOT, "theory_out", "reduced_chain_true_e1b128.json")))
    return float(math.exp(np.mean(d[f"tanh_F{F}"]["roots"])))       # frozen here, computed 2026-09-19

xs, ws = np.polynomial.hermite_e.hermegauss(200); ws = ws / ws.sum()


def qstar(g):
    q = 1.0
    for _ in range(20000):
        q = g * (ws * np.tanh(np.sqrt(q) * xs) ** 2).sum()
    return float(q)


def vrate(F, g, linear=False):
    if linear:
        return float(polygamma(1, F / 2))
    c = 1 / np.cosh(np.sqrt(qstar(g)) * xs) ** 4
    return float(polygamma(1, F / 2)) * (3 * (ws * c * c).sum() / (ws * c).sum() ** 2 - 1) / 2


def model_slope(F, L, B, v, reps=2000, seed=1):
    rng = np.random.default_rng(seed); n = np.arange(L)[::-1]; out = []
    for _ in range(reps):
        Z = np.sqrt(v * n)[:, None] * rng.standard_normal((L, B))
        h = 0.5 * np.log(np.exp(Z).sum(1)); out.append(-np.polyfit(np.arange(L)[L // 8:], h[L // 8:], 1)[0])
    return float(np.mean(out)), float(np.std(out) / math.sqrt(reps))


def predict():
    out = {}
    for k, (F, L, B) in SETTINGS.items():
        g = gx(F); v = vrate(F, g); vl = vrate(F, g, linear=True)
        m, se = model_slope(F, L, B, v); ml, _ = model_slope(F, L, B, vl)
        out[k] = dict(F=F, L=L, B=B, gx=g, qstar=qstar(g), v=v, slope=m, slope_mc_se=se, rival_linear_slope=ml)
        print(f"{k}: F={F:3d} L={L:5d} B={B:4d}  g_x={g:.5f} q*={qstar(g):.3f} v={v:.5f}  predicted slope {m:.5f} (MC se {se:.5f})"
              f"   rival linear-limit {ml:.5f}", flush=True)
    json.dump(out, open(PRED, "w"), indent=1)


def one(F, L, B, seed):
    torch.manual_seed(0)                                            # inputs and labels fixed per B, as in step 2b
    X = torch.randn(B, E.NPCA, dtype=torch.float64); y = torch.randint(0, 10, (B,))
    Win, Ws, Wout = E.build(F, L, seed, gx(F), "cpu")
    zs = []; z = X @ Win
    for l in range(L):
        a = torch.tanh(z); zl = a @ Ws[l]; zl.retain_grad(); zs.append((a.detach(), zl)); z = zl
    torch.nn.functional.cross_entropy(torch.tanh(z) @ Wout, y).backward()
    G = np.array([0.5 * math.log(float(((a.T @ zl.grad) ** 2).sum())) for a, zl in zs])
    Xb = np.array([np.log((zl.grad ** 2).sum(1).numpy()) for _, zl in zs])
    n = L - 1 - np.arange(L); m = np.arange(L) >= L // 8
    return float(-np.polyfit(np.arange(L)[m], G[m], 1)[0]), float(np.polyfit(n[n > 0], Xb.var(1)[n > 0], 1)[0])


def measure():
    res = json.load(open(MEAS)) if os.path.exists(MEAS) else {}
    for k, (F, L, B) in SETTINGS.items():
        done = res.get(k, {"slopes": [], "vrates": [], "seeds": []})
        for s in SEEDS:
            if s in done["seeds"]:
                continue
            sl, vr = one(F, L, B, s)
            done["slopes"].append(sl); done["vrates"].append(vr); done["seeds"].append(s)
            res[k] = done; json.dump(res, open(MEAS, "w"), indent=1)
        print(f"{k}: {len(done['seeds'])} seeds measured", flush=True)       # no outcome printed while measuring


def analyze():
    P, M = json.load(open(PRED)), json.load(open(MEAS))
    rows, chi2, void = {}, 0.0, []
    for k in SETTINGS:
        s = np.array(M[k]["slopes"]); m = s.mean(); se = s.std(ddof=1) / math.sqrt(len(s))
        tot = math.hypot(se, P[k]["slope_mc_se"]); z = (m - P[k]["slope"]) / tot
        v = np.array(M[k]["vrates"])
        informative = m - 1.96 * se > 0                               # must reject the zero-slope rival
        rows[k] = dict(measured=m, se=se, predicted=P[k]["slope"], z=z, informative=bool(informative),
                       rival_linear=P[k]["rival_linear_slope"], vrate=float(v.mean()),
                       vrate_se=float(v.std(ddof=1) / math.sqrt(len(v))), vrate_pred=P[k]["v"])
        if informative:
            chi2 += z * z
        else:
            void.append(k)
        print(f"{k}: measured {m:.5f} +/- {se:.5f}   predicted {P[k]['slope']:.5f}   z = {z:+.2f}"
              f"{'' if informative else '   VOID (cannot reject zero slope)'}   | v measured {v.mean():.5f} vs {P[k]['v']:.5f}")
    k_eff = len(SETTINGS) - len(void)
    crit = {5: 11.070, 4: 9.488, 3: 7.815, 2: 5.991, 1: 3.841}.get(k_eff)
    if k_eff < 3:
        verdict = "VOID (fewer than 3 informative settings)"
    elif chi2 <= crit and all(abs(r["z"]) <= 3 for r in rows.values() if r["informative"]):
        verdict = "SUPPORTED"
    else:
        verdict = "FALSIFIED"
    print(f"chi2 = {chi2:.2f} on {k_eff} settings (critical {crit})  ->  {verdict}")
    json.dump(dict(rows=rows, chi2=chi2, k=k_eff, crit=crit, verdict=verdict, void=void),
              open(os.path.join(ROOT, "theory_out", "e1b_oos_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--predict", action="store_true"); g.add_argument("--measure", action="store_true")
    g.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    predict() if a.predict else measure() if a.measure else analyze()
