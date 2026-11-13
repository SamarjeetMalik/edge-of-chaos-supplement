#!/usr/bin/env python3
"""S1 Stage A (EXPLORATORY, PLAN_2028_SCORE.md): which statistic computed AT INITIALIZATION predicts where S-e2's training collapses?

The networks are exactly S-e2's: se_train.build_split(F, L = 4F, seed, g), with g = se2_sweep.gain(F, s) on se2_sweep.S_GRID
(15 gains, s = nu sqrt(F/3) in [-0.5, 3]), the 8 evaluation seeds se_train.SEEDS, and MNIST PCA-64 from se_train.data. No
training. For every (F, s, seed) the script computes, on a fixed batch of 256 training inputs:
  merge    median over 64 natural cross-class nearest-neighbour test pairs of log(1 - cos) of the last hidden layer (S-g's
           statistic, with natural rather than infinitesimal pairs)
  gspread  max - min over hidden layers of log ||dLoss/dW_l|| for the batch gradient (S-e Stage 0's "batch spread")
  gin      log ||dLoss/dW_1||, the batch-gradient norm at the first hidden layer
  erank    effective rank of the last hidden layer over the batch (exp of the entropy of the normalized squared singular
           values), divided by F
  lchi     mean over the batch of log(||J v||^2 / ||v||^2) through the L hidden layers, v a random unit tangent at the first
           hidden layer: L times the network's own finite-depth 2 chi-hat
  logq     log of the mean squared last-layer pre-activation
Scoring: for each statistic take the seed-mean curve m_F(s) and the S-e2 collapse point s_c(F)
(theory_out/se2_sweep_analysis.json). Leave one width out: set the threshold to the mean of m_F'(s_c(F')) over the other
three widths, predict s_c(F) as the first s above the grid's lowest point where m_F crosses it (interpolated), and report
the error. The rival "s_c is a fixed s" predicts the mean of the other three s_c. Nothing here is a registered test.
Usage: python experiments/s1_stageA.py run [--procs 64] | analyze     -> theory_out/s1_stageA.npz, s1_stageA.json
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
STATS = ("merge", "gspread", "gin", "erank", "lchi", "logq")
WIDTHS = (16, 32, 64, 128)
OUT = os.path.join(ROOT, "theory_out", "s1_stageA.npz")


def natural_pairs(Xte, yte, n=64):
    X = Xte[:2000].astype(np.float64); y = yte[:2000]
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True); C = Xn @ Xn.T
    C[y[:, None] == y[None, :]] = -2
    j = C.argmax(1); best = C[np.arange(len(X)), j]; used, P = set(), []
    for i in np.argsort(-best):
        if i in used or j[i] in used:
            continue
        P.append((i, j[i])); used |= {i, j[i]}
        if len(P) == n:
            break
    return np.array([p[0] for p in P]), np.array([p[1] for p in P])


_CACHE = {}


def _data():
    if not _CACHE:
        import se_train as T
        Xtr, ytr, Xte, yte = T.data("mnist")
        ia, ib = natural_pairs(Xte.numpy(), yte.numpy())
        _CACHE.update(Xb=Xtr[:256], yb=ytr[:256], Xa=Xte[ia], Xp=Xte[ib])
    return _CACHE


def one(arg):
    F, s, seed = arg
    import torch
    torch.set_num_threads(1)
    import se_train as T, se2_sweep as S
    D = _data(); Xb, yb = D["Xb"], D["yb"]
    L = S.R * F; P = T.build_split(F, L, seed, S.gain(F, s), "cpu")
    # forward with the hidden states kept
    def hidden(X):
        z = X @ P[0]; hs = []
        for W in P[1:-1]:
            h = torch.tanh(z); hs.append(z); z = h @ W
        return z, hs                                             # z: last pre-activation before the readout's tanh
    with torch.no_grad():
        za, _ = hidden(D["Xa"]); zb, _ = hidden(D["Xp"])
        ha, hb = torch.tanh(za), torch.tanh(zb)
        cos = (ha * hb).sum(1) / (ha.norm(dim=1) * hb.norm(dim=1))
        merge = float(torch.median(torch.log((1 - cos).clamp_min(1e-300))))
        zL, hs = hidden(Xb); hL = torch.tanh(zL)
        sv = torch.linalg.svdvals(hL - hL.mean(0)); p = sv ** 2 / (sv ** 2).sum(); p = p[p > 0]
        erank = float(torch.exp(-(p * torch.log(p)).sum())) / F
        logq = float(torch.log((zL * zL).mean()))
        g = torch.Generator().manual_seed(int(seed) + 17)
        v = torch.randn((Xb.shape[0], F), dtype=zL.dtype, generator=g); v /= v.norm(dim=1, keepdim=True)
        lg = torch.zeros(Xb.shape[0], dtype=zL.dtype)
        for l, W in enumerate(P[1:-1]):
            v = ((1 - torch.tanh(hs[l]) ** 2) * v) @ W
            nv = v.norm(dim=1); lg += torch.log(nv); v = v / nv[:, None]
        lchi = float(lg.mean())
    loss = torch.nn.functional.cross_entropy(T.forward_split(Xb, P), yb)
    gr = torch.autograd.grad(loss, P)
    ln = np.array([float(torch.log(gw.norm())) for gw in gr[1:-1]])
    return dict(F=F, s=float(s), seed=int(seed), merge=merge, gspread=float(ln.max() - ln.min()), gin=float(ln[0]),
                erank=erank, lchi=lchi, logq=logq)


def run(procs):
    from multiprocessing import get_context
    import se_train as T, se2_sweep as S
    jobs = [(F, s, sd) for F in sorted(WIDTHS, reverse=True) for s in S.S_GRID for sd in T.SEEDS]
    with get_context("spawn").Pool(procs) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    np.savez(OUT, rows=json.dumps(rows))
    print(f"stored {len(rows)} rows -> {OUT}")


def cross(s, m, thr):
    """First s where m crosses thr, scanning upward from the lowest grid point (linear interpolation)."""
    d = m - thr
    for i in range(len(s) - 1):
        if d[i] == 0:
            return float(s[i])
        if d[i] * d[i + 1] < 0:
            return float(s[i] - d[i] * (s[i + 1] - s[i]) / (d[i + 1] - d[i]))
    return float("nan")


def analyze():
    import se2_sweep as S
    rows = json.loads(str(np.load(OUT)["rows"])); A = json.load(open(os.path.join(ROOT, "theory_out", "se2_sweep_analysis.json")))
    sc = {F: A["widths"][str(F)]["s_c"] for F in WIDTHS}; sv = np.array(S.S_GRID)
    curves = {st: {F: np.array([np.mean([r[st] for r in rows if r["F"] == F and abs(r["s"] - s) < 1e-9]) for s in sv]) for F in WIDTHS}
              for st in STATS}
    out = {}
    print("s_c(F) from S-e2: " + ", ".join(f"F={F}: {sc[F]:.3f}" for F in WIDTHS))
    rival = [sc[F] - np.mean([sc[G] for G in WIDTHS if G != F]) for F in WIDTHS]
    print(f"{'rival: fixed s_c':18s} LOO errors " + " ".join(f"{e:+.2f}" for e in rival) + f"   RMSE {math.sqrt(np.mean(np.square(rival))):.3f}")
    for st in STATS:
        at = {F: float(np.interp(sc[F], sv, curves[st][F])) for F in WIDTHS}
        err = []
        for F in WIDTHS:
            thr = np.mean([at[G] for G in WIDTHS if G != F]); p = cross(sv, curves[st][F], thr); err.append(p - sc[F])
        rm = math.sqrt(np.nanmean(np.square(err))) if np.isfinite(err).any() else float("nan")
        out[st] = dict(at_sc={str(F): at[F] for F in WIDTHS}, loo_err=err, rmse=rm, curves={str(F): curves[st][F].tolist() for F in WIDTHS})
        print(f"{st:18s} LOO errors " + " ".join(f"{e:+.2f}" for e in err) + f"   RMSE {rm:.3f}   value at s_c: "
              + " ".join(f"{at[F]:.3g}" for F in WIDTHS))
    out["rival"] = dict(loo_err=rival, rmse=math.sqrt(np.mean(np.square(rival)))); out["s_c"] = {str(F): sc[F] for F in WIDTHS}
    json.dump(out, open(os.path.join(ROOT, "theory_out", "s1_stageA.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64)
    else:
        analyze()
