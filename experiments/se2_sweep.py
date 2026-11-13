#!/usr/bin/env python3
"""S-e2: does trainability collapse where the finite-width crossing sits? (pre-registration: experiments/PREREG_se2_sweep.md)

E1's tanh MLP (experiments/se_train.build_split/forward_split: E1's exact draws, per-layer tensors), MNIST PCA-64, depth L = 4F,
F in {16, 32, 64, 128}. Gains on a grid in s = nu sqrt(F/3), nu = log g - log g_lin(F), s in [-0.5, 3.0] (15 points), so the exact
C_q sits at s_q(F) ~ 1.1-1.6 at every width. SGD, learning rate tuned per (F, s) on TUNE_SEED over se_train.LRS_SGD, then 8 seeds.
Score: test cross-entropy (2000 examples) capped at chance log 10.
Collapse point s_c(F): the first s above the best-scoring grid point where the seed-mean score crosses the midpoint between that best
score and chance (linear interpolation); CI by bootstrap over seeds. Delta_c(F) = s_c sqrt(3/F) = log g_c - log g_lin(F).
Usage: python experiments/se2_sweep.py predict | run --phase tune|eval --shard K/N --device D --procs P | analyze
"""
import argparse, json, math, os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "theory")); sys.path.insert(0, ROOT)
import se_train as T  # noqa: E402

WIDTHS, R, S_GRID = (16, 32, 64, 128), 4, tuple(np.round(np.linspace(-0.5, 3.0, 15), 4))
OUT_DIR = os.path.join(ROOT, "iclr_out", "se2_sweep")


def glin(F):
    from scipy.special import digamma
    return math.exp(-(digamma(F / 2) - math.log(F / 2)))


def gain(F, s):
    return glin(F) * math.exp(s * math.sqrt(3 / F))


def s_q(F):
    """Exact-chain C_q in s units, from the committed chain tables."""
    import finite_width as FWL
    tabs = {}
    for f in ("reduced_chain_true_table.json", "reduced_chain_true.json", "reduced_chain_true_sg32.json"):
        p = os.path.join(ROOT, "theory_out", f)
        if os.path.exists(p):
            for k, r in json.load(open(p)).items():
                if isinstance(r, dict) and r.get("act") == "tanh" and "Cq_disp_pct" in r and not r.get("bipartite"):
                    tabs.setdefault(r["F"], r["Cq_disp_pct"])
    if F in T.E.FROZEN:                                    # E1's frozen C_q (same exact chain), used by S-e too
        return math.sqrt(F / 3) * math.log(T.E.FROZEN[F]["gx"] / glin(F))
    d = tabs[F]; sl = math.sqrt(glin(F) - 0.25); sx = sl * (1 + d / 100)
    return math.sqrt(F / 3) * math.log((sx * sx + 0.25) / glin(F))


def train_g(F, s, lr, seed, device):
    import torch
    torch.set_num_threads(1)
    Xtr, ytr, Xte, yte = (t.to(device) for t in T.data("mnist")); L = R * F
    P = T.build_split(F, L, seed, gain(F, s), device)
    idx = torch.as_tensor(np.random.default_rng([int(seed), 1]).integers(0, len(Xtr), size=(T.STEPS, T.BATCH)), device=device)
    for t in range(T.STEPS):
        loss = torch.nn.functional.cross_entropy(T.forward_split(Xtr[idx[t]], P), ytr[idx[t]])
        if not torch.isfinite(loss):
            return float("inf")
        gs = torch.autograd.grad(loss, P)
        with torch.no_grad():
            for p, g in zip(P, gs):
                p -= lr * g
    with torch.no_grad():
        v = torch.nn.functional.cross_entropy(T.forward_split(Xte, P), yte)
    return float(v) if torch.isfinite(v) else float("inf")


def rows():
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT_DIR, "*.jsonl"))) for l in open(f)]


KEY = lambda j: (j["F"], j["s"], j["lr"], j["seed"])


def jobs(phase, widths=WIDTHS):
    if phase == "tune":
        return [dict(F=F, s=s, lr=lr, seed=T.TUNE_SEED, stage="tune") for F in widths for s in S_GRID for lr in T.LRS_SGD]
    best = {}
    for r in rows():
        if r["stage"] == "tune":
            k = (r["F"], r["s"])
            if k not in best or r["loss"] < best[k][1]:
                best[k] = (r["lr"], r["loss"])
    return [dict(F=F, s=s, lr=best[(F, s)][0], seed=sd, stage="eval") for F in widths for s in S_GRID for sd in T.SEEDS]


def _one(arg):
    j, device = arg
    return dict(j, loss=train_g(j["F"], j["s"], j["lr"], j["seed"], device), device=device)


def run(phase, shard, procs, device, widths=WIDTHS):
    from multiprocessing import get_context
    os.makedirs(OUT_DIR, exist_ok=True); k, n = map(int, shard.split("/"))
    have = {KEY(r) for r in rows()}
    mine = [j for i, j in enumerate(jobs(phase, widths)) if i % n == k and KEY(j) not in have]
    mine.sort(key=lambda j: -j["F"])
    tag = "-".join(map(str, widths))
    with get_context("spawn").Pool(procs) as pool, open(os.path.join(OUT_DIR, f"{phase}_{tag}_{k}of{n}_{device.replace(':', '')}.jsonl"), "a") as fh:
        for res in pool.imap_unordered(_one, [(j, device) for j in mine]):
            fh.write(json.dumps(res) + "\n"); fh.flush()
    print(f"shard {shard} {phase} on {device}: {len(mine)} jobs done", flush=True)


def collapse(s_vals, M):
    """M: (seeds, len(s)) capped scores. First s above argmin(mean) where the mean crosses (best + chance)/2."""
    m = M.mean(0); i0 = int(np.argmin(m)); half = 0.5 * (m[i0] + math.log(10))
    for i in range(i0, len(s_vals) - 1):
        if m[i] < half <= m[i + 1]:
            return float(s_vals[i] + (half - m[i]) * (s_vals[i + 1] - s_vals[i]) / (m[i + 1] - m[i]))
    return float("nan")


def analyze():
    R_ = [r for r in rows() if r["stage"] == "eval"]; cap = math.log(10); rng = np.random.default_rng(0)
    sv = np.array(S_GRID); out = {}
    for F in WIDTHS:
        M = np.array([[min(next(r["loss"] for r in R_ if r["F"] == F and r["s"] == s and r["seed"] == sd), cap) for s in S_GRID]
                      for sd in T.SEEDS])
        sc = collapse(sv, M); bs = [collapse(sv, M[rng.integers(0, 8, 8)]) for _ in range(4000)]
        bs = np.array([b for b in bs if np.isfinite(b)])
        out[F] = dict(s_c=sc, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], s_q=s_q(F), boots=bs.tolist(),
                      curve=M.mean(0).tolist())
        print(f"F={F:4d}: collapse s_c = {sc:.3f} [{out[F]['ci'][0]:.3f}, {out[F]['ci'][1]:.3f}]   exact C_q s_q = {out[F]['s_q']:.3f}   "
              "mean score: " + " ".join(f"{v:.2f}" for v in M.mean(0)), flush=True)
    x = np.log(WIDTHS); dc = lambda sc, F: sc * math.sqrt(3 / F)
    pt = float(np.polyfit(x, np.log([dc(out[F]["s_c"], F) for F in WIDTHS]), 1)[0])
    k = min(len(out[F]["boots"]) for F in WIDTHS)
    sl = [np.polyfit(x, np.log([dc(out[F]["boots"][i], F) for F in WIDTHS]), 1)[0] for i in range(k)
          if all(out[F]["boots"][i] > 0 for F in WIDTHS)]
    lo, hi = (float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))) if sl else (float("nan"),) * 2
    V = ("SUPPORTED" if lo <= -0.5 <= hi and not (lo <= 0 <= hi) else
         "FALSIFIED" if lo <= 0 <= hi and not (lo <= -0.5 <= hi) else "INCONCLUSIVE")
    ratio = [out[F]["s_c"] / out[F]["s_q"] for F in WIDTHS]
    print(f"slope of log Delta_c vs log F: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  (C_q: -1/2; fixed gain: ~0)  -> {V}")
    print("secondary: s_c / s_q = " + ", ".join(f"{r:.2f}" for r in ratio) + f"  (all in [0.5, 2]: {all(0.5 <= r <= 2 for r in ratio)})")
    json.dump(dict(widths={str(F): {k2: v for k2, v in out[F].items() if k2 != "boots"} for F in WIDTHS}, slope=[pt, lo, hi],
                   verdict=V, ratio=ratio), open(os.path.join(ROOT, "theory_out", "se2_sweep_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["predict", "run", "analyze"])
    ap.add_argument("--phase", default="tune"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--procs", type=int, default=3); ap.add_argument("--widths", default="16,32,64,128")
    a = ap.parse_args()
    if a.mode == "predict":
        for F in WIDTHS:
            print(f"F={F:4d}: g_lin = {glin(F):.5f}, exact C_q at s_q = {s_q(F):.3f} (g = {gain(F, s_q(F)):.5f})")
    elif a.mode == "run":
        run(a.phase, a.shard, a.procs, a.device, tuple(int(w) for w in a.widths.split(",")))
    else:
        analyze()
