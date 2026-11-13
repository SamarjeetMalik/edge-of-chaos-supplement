#!/usr/bin/env python3
"""S1 Stage A' (pre-registration: experiments/PREREG_s1_stageAprime.md): re-measure the S-e2 collapse point on a fine grid.

Same network, data, score and training as S-e2 (se2_sweep.train_g: E1's tanh MLP, L = 4F, MNIST PCA-64, SGD 3000 steps, test
cross-entropy capped at chance), but:
  grid   s on multiples of 1/16 within [s_c^S-e2(F) - 1/2, s_c^S-e2(F) + 1/2] (16 gains per width)
  seeds  16 fresh seeds, 2001..2016 (S-e2 used se_train.SEEDS)
  lr     the better, on S-e2's tuning seed (se_train.TUNE_SEED) at this gain, of the two S-e2 tuned learning rates at the
         neighbouring S-e2 grid gains (one candidate if they agree or s is itself a grid gain). This guards against a
         learning rate "tuned" at a gain where every rate was at chance.
s_c: as in S-e2, the first s above the best-scoring gain where the seed-mean score crosses halfway between that best score
and chance; the CI is a 4000-resample bootstrap over the 16 seeds.
Then the six Stage A statistics (theory_out/s1_stageA.json, unchanged) are re-scored against the new s_c by the same
leave-one-width-out rule.
Usage: python experiments/s1_stageAprime.py run --shard K/N --device D --procs P --widths W | analyze
"""
import json, math, os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
WIDTHS = (16, 32, 64, 128)
SEEDS16 = tuple(range(2001, 2017))
OUT_DIR = os.path.join(ROOT, "iclr_out", "s1_stageAprime")


def s_c_se2():
    A = json.load(open(os.path.join(ROOT, "theory_out", "se2_sweep_analysis.json")))
    return {F: A["widths"][str(F)]["s_c"] for F in WIDTHS}


def grid(F):
    c = s_c_se2()[F]; lo, hi = math.ceil((c - 0.5) * 16) / 16, math.floor((c + 0.5) * 16) / 16
    return tuple(round(lo + k / 16, 6) for k in range(int(round((hi - lo) * 16)) + 1))


_TUNED = {}


def candidates(F, s):
    """The S-e2 tuned learning rates at the grid gains bracketing s."""
    import se2_sweep as S
    if F not in _TUNED:
        t = {}
        for r in S.rows():
            if r["stage"] == "tune" and r["F"] == F and (r["s"] not in t or r["loss"] < t[r["s"]][1]):
                t[r["s"]] = (r["lr"], r["loss"])
        _TUNED[F] = {k: v[0] for k, v in t.items()}
    g = sorted(S.S_GRID); lo = max(x for x in g if x <= s + 1e-9); hi = min(x for x in g if x >= s - 1e-9)
    return tuple(sorted({_TUNED[F][lo], _TUNED[F][hi]}))


def rows():
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT_DIR, "*.jsonl"))) for l in open(f)]


def lr_for(F, s, R=None):
    c = candidates(F, s)
    if len(c) == 1:
        return c[0]
    import se_train as T
    R = rows() if R is None else R
    got = {r["lr"]: r["loss"] for r in R if r.get("stage") == "tune" and r["F"] == F and abs(r["s"] - s) < 1e-9}
    if not all(l in got for l in c):
        return None
    return min(c, key=lambda l: (got[l], l))


def jobs(phase, widths):
    import se_train as T
    if phase == "tune":
        return [dict(F=F, s=s, lr=l, seed=T.TUNE_SEED, stage="tune") for F in widths for s in grid(F) for l in candidates(F, s)
                if len(candidates(F, s)) > 1]
    R = rows()
    return [dict(F=F, s=s, lr=lr_for(F, s, R), seed=sd, stage="eval") for F in widths for s in grid(F) for sd in SEEDS16]


def _one(arg):
    j, device = arg
    import se2_sweep as S
    return dict(j, loss=S.train_g(j["F"], j["s"], j["lr"], j["seed"], device), device=device)


def run(phase, shard, procs, device, widths):
    from multiprocessing import get_context
    os.makedirs(OUT_DIR, exist_ok=True); k, n = map(int, shard.split("/"))
    have = {(r["stage"], r["F"], r["s"], r["lr"], r["seed"]) for r in rows()}
    js = jobs(phase, widths); assert all(j["lr"] is not None for j in js), "tuning incomplete"
    mine = [j for i, j in enumerate(js) if i % n == k and (j["stage"], j["F"], j["s"], j["lr"], j["seed"]) not in have]
    tag = "-".join(map(str, widths))
    with get_context("spawn").Pool(procs) as pool, open(os.path.join(OUT_DIR, f"{phase}_{tag}_{k}of{n}_{device.replace(':', '')}.jsonl"), "a") as fh:
        for res in pool.imap_unordered(_one, [(j, device) for j in mine]):
            fh.write(json.dumps(res) + "\n"); fh.flush()
    print(f"shard {shard} on {device}: {len(mine)} jobs done", flush=True)


def analyze():
    import se2_sweep as S, s1_stageA as SA
    R = [r for r in rows() if r["stage"] == "eval"]; cap = math.log(10); rng = np.random.default_rng(0); new = {}
    for F in WIDTHS:
        sv = np.array(grid(F))
        M = np.array([[min(next(r["loss"] for r in R if r["F"] == F and abs(r["s"] - s) < 1e-9 and r["seed"] == sd), cap) for s in sv]
                      for sd in SEEDS16])
        sc = S.collapse(sv, M); bs = np.array([S.collapse(sv, M[rng.integers(0, 16, 16)]) for _ in range(4000)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); new[F] = dict(s_c=sc, ci=[float(lo), float(hi)], nan_frac=float(np.isnan(bs).mean()),
                                                                 curve=M.mean(0).tolist(), grid=sv.tolist())
        print(f"F={F:4d}: s_c = {sc:.3f} [{lo:.3f}, {hi:.3f}] (S-e2: {s_c_se2()[F]:.3f})   mean score: " + " ".join(f"{v:.2f}" for v in M.mean(0)), flush=True)
    halfw = max((new[F]["ci"][1] - new[F]["ci"][0]) / 2 for F in WIDTHS)
    A = json.load(open(os.path.join(ROOT, "theory_out", "s1_stageA.json"))); sg = np.array(S.S_GRID); out = {}
    rival = [new[F]["s_c"] - np.mean([new[G]["s_c"] for G in WIDTHS if G != F]) for F in WIDTHS]
    rrm = math.sqrt(np.mean(np.square(rival)))
    print(f"rival (fixed s_c): LOO " + " ".join(f"{e:+.2f}" for e in rival) + f"  RMSE {rrm:.3f}")
    best = None
    for st in SA.STATS:
        cur = {F: np.array(A[st]["curves"][str(F)]) for F in WIDTHS}
        at = {F: float(np.interp(new[F]["s_c"], sg, cur[F])) for F in WIDTHS}
        err = [SA.cross(sg, cur[F], np.mean([at[G] for G in WIDTHS if G != F])) - new[F]["s_c"] for F in WIDTHS]
        rm = math.sqrt(np.nanmean(np.square(err))) if np.isfinite(err).any() else float("nan")
        passes = bool(np.all(np.isfinite(err)) and max(abs(e) for e in err) <= 0.25 and rm <= 0.6 * rrm)
        out[st] = dict(loo_err=err, rmse=rm, passes=passes)
        print(f"{st:10s} LOO " + " ".join(f"{e:+.2f}" for e in err) + f"  RMSE {rm:.3f}  {'PASSES' if passes else ''}")
        if passes and (best is None or rm < out[best]["rmse"]):
            best = st
    V = ("GO to Stage B with '%s'" % best) if best else "STOP (no statistic passes; S-e2 stays a characterisation)"
    print(f"max CI half-width {halfw:.3f}; decision: {V}")
    json.dump(dict(s_c={str(F): new[F] for F in WIDTHS}, rival=dict(loo_err=rival, rmse=rrm), stats=out, decision=V, max_ci_halfwidth=halfw),
              open(os.path.join(ROOT, "theory_out", "s1_stageAprime.json"), "w"), indent=1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "analyze", "grid"])
    ap.add_argument("--phase", default="tune"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="cpu"); ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--widths", default="16,32,64,128"); a = ap.parse_args()
    if a.mode == "grid":
        for F in WIDTHS:
            g = grid(F); print(F, len(g), g[0], g[-1], "lr candidates", [candidates(F, s) for s in g])
    elif a.mode == "run":
        run(a.phase, a.shard, a.procs, a.device, tuple(int(w) for w in a.widths.split(",")))
    else:
        analyze()
