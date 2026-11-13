#!/usr/bin/env python3
"""E-c: non-odd activations as controls (pre-registration: experiments/PREREG_ec_relu.md).

ReLU is positively homogeneous: v' = 1{z > 0} (M^T v), and given the past the channel pairs are i.i.d. with P(z_a > 0) = 1/2,
so ||v'||^2 / ||v||^2 = (g/F) chi^2_N with N ~ Bin(F, 1/2) for every tangent direction (the state direction included). The exact
finite-width top exponent is therefore 2 chi = log g + E_N[psi(N/2) + log 2] - log F (N >= 1; P(N = 0) = 2^-F), and its zero is
    log g_x(F) = log F - E_N[psi(N/2) + log 2],
a SIMPLE root in log g at the mean-field edge g = 2 (He), displaced by O(1/F). GELU is exploratory: no exact prediction.
Network: the paper's MLP (A = [[2]], sigma_n = 1/4, g = sigma_s^2 + 1/4), sigma_b = 0, H0 = ones, float64 CUDA, second-half
log-norm average, pooled crossing (mean of all 64 fields) with a bootstrap over the 8 seed groups.
Usage: python experiments/ec_relu.py predict | run --device cuda:0 | analyze
"""
import argparse, json, math, os, sys
import numpy as np
from scipy.special import digamma, gammaln

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
SEEDS8 = [42, 7, 13, 21, 37, 55, 71, 89]
WIDTHS, L, S = (16, 64, 256, 1024), 640, 8
OUT = os.path.join(ROOT, "theory_out", "ec_audit")


def gx_relu(F):
    N = np.arange(1, F + 1)
    logp = gammaln(F + 1) - gammaln(N + 1) - gammaln(F - N + 1) - F * math.log(2)
    p = np.exp(logp); p /= p.sum()
    return math.exp(math.log(F) - float((p * (digamma(N / 2) + math.log(2))).sum()))


def disp(g):                                    # displacement (%) in sigma_s over the mean-field edge g = 2
    return 100 * (math.sqrt(g - 0.25) / math.sqrt(2 - 0.25) - 1)


def predict():
    out = {F: dict(g_x=gx_relu(F), disp_pct=disp(gx_relu(F))) for F in WIDTHS}
    for F, r in out.items():
        print(f"F={F:5d}: exact ReLU crossing g_x = {r['g_x']:.6f}, displacement {r['disp_pct']:+.3f}% over g = 2")
    x = np.log(WIDTHS); print("slope of log displacement vs log F:", np.polyfit(x, np.log([out[F]["disp_pct"] for F in WIDTHS]), 1)[0])
    json.dump(out, open(os.path.join(ROOT, "theory_out", "ec_relu_predictions.json"), "w"), indent=1)


def run(device):
    import gpu_field as GF
    GF.ACTS.update({"relu": (lambda Z, t: t.relu(Z), lambda Z, t, H: (Z > 0).to(Z.dtype)),
                    "gelu": (lambda Z, t: 0.5 * Z * (1 + t.erf(Z / math.sqrt(2))),
                             lambda Z, t, H: 0.5 * (1 + t.erf(Z / math.sqrt(2))) + Z * t.exp(-Z * Z / 2) / math.sqrt(2 * math.pi))})
    os.makedirs(OUT, exist_ok=True)
    base = math.sqrt(2 - 0.25)
    for act in ("relu", "gelu"):
        for F in WIDTHS:
            p = os.path.join(OUT, f"{act}_F{F}.npz")
            if os.path.exists(p):
                continue
            ss = np.linspace(0.97 * base, (1.35 if F <= 16 else 1.12) * base, 64) if act == "relu" else np.linspace(0.6 * base, 1.6 * base, 64)
            fl = np.array([[GF.gpu_field(np.array([[2.0]]), ss, 0.25, L, F, b * 7919 + r, act=act, device=device) for r in range(S)] for b in SEEDS8])
            np.savez(p, fields=fl, ss=ss, base=base)
            print(f"{act} F={F}: stored {fl.shape}", flush=True)          # no outcome printed while running


def analyze():
    from gpu_field import first_cross_interp
    rng = np.random.default_rng(0); pred = json.load(open(os.path.join(ROOT, "theory_out", "ec_relu_predictions.json")))
    res = {}
    for act in ("relu", "gelu"):
        for F in WIDTHS:
            d = np.load(os.path.join(OUT, f"{act}_F{F}.npz")); grp = d["fields"].mean(1); ss, base = d["ss"], float(d["base"])
            pct = lambda s: 100 * (s / base - 1)
            pt = pct(first_cross_interp(ss, grp.mean(0)))
            bs = np.array([pct(first_cross_interp(ss, grp[rng.integers(0, 8, 8)].mean(0))) for _ in range(4000)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5]); res[f"{act}_F{F}"] = (float(pt), float(lo), float(hi))
            extra = f"   exact {pred[str(F)]['disp_pct']:+.3f}%" if act == "relu" else ""
            print(f"{act:5s} F={F:5d}: pooled crossing {pt:+.3f}% [{lo:+.3f}, {hi:+.3f}] over g = 2{extra}")
    inside = sum(res[f"relu_F{F}"][1] <= pred[str(F)]["disp_pct"] <= res[f"relu_F{F}"][2] for F in WIDTHS)
    V = "SUPPORTED" if inside >= 3 else "FALSIFIED"
    print(f"ReLU: exact crossing inside the pooled CI at {inside}/4 widths -> {V}")
    json.dump(dict(rows=res, relu_inside=int(inside), verdict=V), open(os.path.join(ROOT, "theory_out", "ec_relu_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["predict", "run", "analyze"]); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); {"predict": predict, "run": lambda: run(a.device), "analyze": analyze}[a.mode]()
