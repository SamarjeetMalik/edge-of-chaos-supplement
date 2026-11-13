#!/usr/bin/env python3
"""Post hoc sensitivity of the width exponent to the range of widths (written 2026-11-13, discussion period; NOT registered).

Question (an outside reader's): is the fitted exponent of the displacement against the width, about -1/2 in the paper, a property of
the law or of the chosen range of widths?  This script only re-reads the stored analysis theory_out/eg_audit_analysis.json (the pooled
estimator of E-g) and re-fits the log-log slope on every contiguous range of at least three widths, and on the full range.  It runs no
network and no chain.

What is compared
  (a) MLP, tanh, zero bias, depth L = 2560 (the converged depth), pooled displacement in % of the baseline, F = 16, 48, 128, 256, 512, 1024
      (L = 640 and L = 160 are reported as well).
  (b) The 24-graph mean of E-g (graphs of the width study; F = 16, 48, 128, 256): the stored means_pooled of the analysis file.
  (c) Two references, fitted over the same ranges: the leading-order law d(F) = 100 (exp(sqrt(3/F) / 2) - 1) (the displacement of the location
      law, in percent of the linearized boundary on the sigma scale), and the EXACT chain's own stored C_q displacement (the field 'Cq' of
      theory_out/eg_chain_crosscheck.json at F = 16, 48, 128, 256, 512, 1024 with L = 160; the F = 2048 point is Cq_disp_pct of
      theory_out/reduced_chain_true_std2048.json).  The exact chain is what the network should follow; the leading-order law is the asymptote.
      Where the exact chain is steeper than the leading-order law, the steepness is pre-asymptotic.
Uncertainty: a parametric bootstrap that draws each stored value from a normal law whose standard deviation is (hi - lo) / 3.92, taken from the
stored 95% interval (a crude stand-in: the stored intervals are percentile intervals and can be asymmetric).  4000 draws, seed 2027.

  python theory/width_sensitivity.py     prints the tables and writes theory_out/width_sensitivity.json
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "theory_out")
rng = np.random.default_rng(2027)


def slope(F, y):
    return float(np.polyfit(np.log(F), np.log(y), 1)[0])


def ranges(Fs):
    idx = list(range(len(Fs)))
    return [(i, j) for i in idx for j in idx if j - i >= 2]


def boot(F, mu, sd, i, j, n=4000):
    out = []
    for _ in range(n):
        y = np.maximum(rng.normal(mu[i:j + 1], sd[i:j + 1]), 1e-3)
        out.append(slope(F[i:j + 1], y))
    return np.percentile(out, [2.5, 97.5])


CHAIN = None


def chain_ref():
    global CHAIN
    if CHAIN is None:
        c = json.load(open(os.path.join(OUT, "eg_chain_crosscheck.json")))
        CHAIN = {int(v["F"]): float(v["Cq"]) for k, v in c.items() if k.endswith("_L160")}
        CHAIN[2048] = float(json.load(open(os.path.join(OUT, "reduced_chain_true_std2048.json")))["tanh_F2048"]["Cq_disp_pct"])
    return CHAIN


def table(name, Fs, mu, sd):
    Fs, mu, sd = np.array(Fs, float), np.array(mu, float), np.array(sd, float)
    rows = []
    for i, j in ranges(Fs):
        s = slope(Fs[i:j + 1], mu[i:j + 1]); lo, hi = boot(Fs, mu, sd, i, j)
        ref = slope(Fs[i:j + 1], 100 * (np.exp(np.sqrt(3 / Fs[i:j + 1]) / 2) - 1))
        ch = slope(Fs[i:j + 1], np.array([chain_ref()[int(f)] for f in Fs[i:j + 1]]))
        rows.append(dict(F_from=int(Fs[i]), F_to=int(Fs[j]), n_widths=j - i + 1, slope=s, lo=float(lo), hi=float(hi), leading_order_slope=ref, exact_chain_slope=ch,
                         contains_minus_half=bool(lo <= -0.5 <= hi), contains_minus_one=bool(lo <= -1 <= hi)))
    print(f"\n{name}")
    print("  widths        slope   [95% parametric bootstrap]   leading-order law | exact chain (same range)   -1/2 inside?  -1 inside?")
    for r in rows:
        print(f"  {r['F_from']:5d}-{r['F_to']:<5d} {r['slope']:+.2f}   [{r['lo']:+.2f}, {r['hi']:+.2f}]                 {r['leading_order_slope']:+.3f} | {r['exact_chain_slope']:+.3f}"
              f"                          {'yes' if r['contains_minus_half'] else 'no':>3}          {'yes' if r['contains_minus_one'] else 'no':>3}")
    return rows


def main():
    d = json.load(open(os.path.join(OUT, "eg_audit_analysis.json")))
    res = {}
    for L in (2560, 640, 160):
        rows = sorted([r for r in d["rows"] if r["arm"] == "mlp" and r["act"] == "tanh" and r["L"] == L], key=lambda r: r["F"])
        Fs = [r["F"] for r in rows]; mu = [r["pooled"][0] for r in rows]; sd = [(r["pooled"][2] - r["pooled"][1]) / 3.92 for r in rows]
        res[f"mlp_L{L}"] = table(f"MLP, tanh, zero bias, L = {L}, pooled; F = {Fs}", Fs, mu, sd)
    v = d["verdicts"]
    # the 24-graph mean has only the four widths and the stored mean; its spread is the stored interval of the pooled slope
    Fs = [16, 48, 128, 256]; mu = v["means_pooled"]
    ci = v["i_pooled"]
    print("\n24-graph pooled mean at F = 16, 48, 128, 256:", [round(x, 2) for x in mu])
    print("stored pooled slope (E-g, all four widths): %+.2f [%+.2f, %+.2f]" % tuple(ci))
    sub = []
    for i, j in ranges(Fs):
        s = slope(np.array(Fs[i:j + 1], float), np.array(mu[i:j + 1]))
        ref = slope(np.array(Fs[i:j + 1], float), 100 * (np.exp(np.sqrt(3 / np.array(Fs[i:j + 1], float)) / 2) - 1))
        ch = slope(np.array(Fs[i:j + 1], float), np.array([chain_ref()[f] for f in Fs[i:j + 1]]))
        sub.append(dict(F_from=Fs[i], F_to=Fs[j], slope=s, leading_order_slope=ref, exact_chain_slope=ch))
        print(f"  {Fs[i]:4d}-{Fs[j]:<4d} point slope {s:+.2f} (leading-order law {ref:+.3f}, exact chain {ch:+.3f}); no interval: only the stored mean is kept per width")
    res["graphs24_pooled_mean"] = dict(F=Fs, mean=mu, stored_slope=ci, subranges=sub)
    json.dump(res, open(os.path.join(OUT, "width_sensitivity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
