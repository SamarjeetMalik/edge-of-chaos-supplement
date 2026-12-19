#!/usr/bin/env python3
"""S-e Stage 1 trainer (registered in experiments/PREREG_se_training.md; runs only after the Stage 0 gate and the Stage 1 amendment).

Network: E1's tanh MLP (experiments/e1_depth.py build/forward): 64 PCA inputs, width F, depth L = rF, 10-way linear readout,
float64, weights N(0, g/F), no biases. Initializations: g_lin(F), C_q (E1's frozen g_x), and 'beyond' (log g = log g_lin + 1.5 (log g_x
- log g_lin)). Tasks: MNIST PCA-64 (E1's cache) and CIFAR-10 PCA-64 (same recipe: centre, top-64 principal directions of the
training set, standardize each component).
Optimizers, 3000 steps, batch 128:
  (a) sgd_tuned   plain SGD, learning rate tuned per arm on TUNE_SEED over LRS_SGD
  (b) sgd_fixed   plain SGD at one learning rate per (task, F, r): the rate tuned for the g_lin(F) arm, applied to every init
  (c) lars        per-layer-normalized SGD: each weight matrix steps by lr * ||W|| * grad / ||grad|| (removes cross-layer spread),
                  tuned per arm over LRS_LARS
  (d) adam        Adam (default betas), tuned per arm over LRS_ADAM
Metric: test cross-entropy on 2000 fixed test examples after training (divergence = +inf). 8 evaluation seeds shared across inits.
Usage: python experiments/se_train.py build-cifar
       python experiments/se_train.py run --phase tune|eval --shard K/N --device cpu|cuda:X --procs P
         (N workers across CPUs and GPUs each take the jobs with index % N == K; each writes its own file; eval needs all tuning)
       python experiments/se_train.py analyze
"""
import argparse, json, math, os, sys, pickle, tarfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import e1_depth as E  # noqa: E402

TASKS, WIDTHS, RS, INITS = ("mnist", "cifar"), (16, 32, 64), (4, 16), ("lin", "q", "beyond")
OPTS = ("sgd_tuned", "sgd_fixed", "lars", "adam")
LRS_SGD = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
LRS_LARS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
LRS_ADAM = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
STEPS, BATCH, NTEST, TUNE_SEED = 3000, 128, 2000, 1000
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
OUT_DIR = os.path.join(ROOT, "iclr_out", "se_train")
CIFAR = os.path.join(ROOT, "iclr_out", "se_cifar_pca64.npz")


def build_cifar():
    tgz = os.path.join(ROOT, "data", "cifar10", "cifar-10-python.tar.gz")
    X, y = {}, {}
    with tarfile.open(tgz) as t:
        for split, names in (("tr", [f"data_batch_{i}" for i in range(1, 6)]), ("te", ["test_batch"])):
            xs, ys = [], []
            for n in names:
                d = pickle.load(t.extractfile(f"cifar-10-batches-py/{n}"), encoding="bytes")
                xs.append(d[b"data"].astype(np.float64) / 255.0); ys.append(np.array(d[b"labels"], np.int64))
            X[split], y[split] = np.concatenate(xs), np.concatenate(ys)
    assert X["tr"].shape == (50000, 3072) and X["te"].shape == (10000, 3072)
    m = X["tr"].mean(0); _, _, Vt = np.linalg.svd(X["tr"] - m, full_matrices=False); P = Vt[:E.NPCA].T
    Ztr = (X["tr"] - m) @ P; Zte = (X["te"] - m) @ P; s = Ztr.std(0); Ztr /= s; Zte /= s
    np.savez(CIFAR, Xtr=Ztr, ytr=y["tr"], Xte=Zte, yte=y["te"]); print("wrote", CIFAR, Ztr.shape, Zte.shape)


def data(task):
    if task == "mnist":
        Xtr, ytr, Xte, yte, _ = E.load_data(os.path.join(ROOT, "data", "mnist"), False)
    else:
        z = np.load(CIFAR); Xtr, ytr, Xte, yte = z["Xtr"], z["ytr"], z["Xte"], z["yte"]
    return (torch.as_tensor(Xtr), torch.as_tensor(ytr).long(), torch.as_tensor(Xte[:NTEST]), torch.as_tensor(yte[:NTEST]).long())


def gain(F, init):
    gl, gx = E.FROZEN[F]["glin"], E.FROZEN[F]["gx"]
    return {"lin": gl, "q": gx, "beyond": math.exp(math.log(gl) + 1.5 * (math.log(gx) - math.log(gl)))}[init]


def build_split(F, L, seed, g, device):
    """E1's network with the same draws (e1_depth.draw_weights) and scaling, but one leaf tensor per layer. E1's single (L, F, F) tensor
    indexed as Ws[l] makes autograd materialize a full (L, F, F) gradient per layer, O(L^2 F^2) per step; the maths is identical."""
    Win, Ws, Wout = E.draw_weights(F, L, seed)
    ps = [Win / math.sqrt(E.NPCA)] + [Ws[l] * math.sqrt(g / F) for l in range(L)] + [Wout / math.sqrt(F)]
    return [p.clone().to(device).requires_grad_(True) for p in ps]


def forward_split(X, P):
    z = X @ P[0]
    for W in P[1:-1]:
        z = torch.tanh(z) @ W
    return torch.tanh(z) @ P[-1]


def train(task, F, r, init, opt, lr, seed, device="cpu"):
    torch.set_num_threads(1)
    Xtr, ytr, Xte, yte = (t.to(device) for t in data(task)); L = r * F
    P = build_split(F, L, seed, gain(F, init), device)
    idx = torch.as_tensor(np.random.default_rng([int(seed), 1]).integers(0, len(Xtr), size=(STEPS, BATCH)), device=device)
    o = torch.optim.Adam(P, lr=lr) if opt == "adam" else None
    for t in range(STEPS):
        loss = torch.nn.functional.cross_entropy(forward_split(Xtr[idx[t]], P), ytr[idx[t]])
        if not torch.isfinite(loss):
            return float("inf")
        if o is not None:
            o.zero_grad(); loss.backward(); o.step(); continue
        gs = torch.autograd.grad(loss, P)
        with torch.no_grad():
            for p, g in zip(P, gs):
                if opt == "lars":                                # per-matrix trust ratio (every layer is its own matrix)
                    p -= lr * p.norm() * g / g.norm().clamp_min(1e-300)
                else:
                    p -= lr * g
    with torch.no_grad():
        v = torch.nn.functional.cross_entropy(forward_split(Xte, P), yte)
    return float(v) if torch.isfinite(v) else float("inf")


DEVICE = "cpu"


def _job(j):
    return dict(j, loss=train(j["task"], j["F"], j["r"], j["init"], j["opt"], j["lr"], j["seed"], DEVICE))


def done_rows():
    import glob
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT_DIR, "*.jsonl"))) for l in open(f)]


KEY = lambda j: (j["task"], j["F"], j["r"], j["init"], j["opt"], j["lr"], j["seed"])
GRID = {"sgd_tuned": LRS_SGD, "lars": LRS_LARS, "adam": LRS_ADAM}


def tune_jobs(tasks):
    return [dict(task=k, F=F, r=r, init=i, opt=o, lr=lr, seed=TUNE_SEED, stage="tune")
            for k in tasks for F in WIDTHS for r in RS for i in INITS for o in GRID for lr in GRID[o]]


def eval_jobs(tasks, rows):
    best = {}
    for r_ in rows:
        if r_["stage"] == "tune":
            k = (r_["task"], r_["F"], r_["r"], r_["init"], r_["opt"])
            if k not in best or r_["loss"] < best[k][1]:
                best[k] = (r_["lr"], r_["loss"])
    return [dict(task=k, F=F, r=r, init=i, opt=o, lr=(best[(k, F, r, "lin", "sgd_tuned")][0] if o == "sgd_fixed" else best[(k, F, r, i, o)][0]),
                 seed=s, stage="eval") for k in tasks for F in WIDTHS for r in RS for i in INITS for o in OPTS for s in SEEDS]


def run(phase, shard, procs, device, only_task=None):
    global DEVICE
    from multiprocessing import get_context
    DEVICE = device; os.makedirs(OUT_DIR, exist_ok=True)
    tasks = [only_task] if only_task else list(TASKS); k, n = map(int, shard.split("/"))
    jobs = tune_jobs(tasks) if phase == "tune" else eval_jobs(tasks, done_rows())
    have = {KEY(r_) for r_ in done_rows()}
    mine = [j for idx, j in enumerate(jobs) if idx % n == k and KEY(j) not in have]
    mine.sort(key=lambda j: -j["F"] * j["r"] * j["F"])                  # longest first
    out = os.path.join(OUT_DIR, f"{phase}_{k}of{n}_{device.replace(':', '')}.jsonl")
    with get_context("spawn").Pool(procs) as pool, open(out, "a") as fh:
        for res in pool.imap_unordered(_run_one, [(j, device) for j in mine]):
            fh.write(json.dumps(res) + "\n"); fh.flush()
    print(f"shard {shard} {phase} on {device}: {len(mine)} jobs done", flush=True)


def _run_one(arg):
    j, device = arg
    return dict(j, loss=train(j["task"], j["F"], j["r"], j["init"], j["opt"], j["lr"], j["seed"], device), device=device)


def analyze():
    """Stage 1 rule (PREREG_se_training.md, Amendment 1). Score = test cross-entropy capped at chance, log 10 (divergence counts as
    chance). Paired difference q - lin over the 8 shared seeds, 95% CI by 10,000 bootstrap resamples of seeds. Primary depth r = RS[-1].
    Per task: SUPPORTED if at >= 2 of 3 widths sgd_tuned has CI > 0 (C_q worse) AND lars has CI containing 0; FALSIFIED if sgd_tuned
    has CI containing 0 at every width; otherwise INCONCLUSIVE. Overall SUPPORTED iff both tasks SUPPORTED; FALSIFIED iff both FALSIFIED."""
    rows = [r_ for r_ in done_rows() if r_["stage"] == "eval"]
    cap = math.log(10); sc = {}
    for r_ in rows:
        sc[(r_["task"], r_["F"], r_["r"], r_["init"], r_["opt"], r_["seed"])] = min(r_["loss"], cap)
    rng = np.random.default_rng(0); res = {}; verdicts = {}
    for k in TASKS:
        for r in RS:
            for o in OPTS:
                for F in WIDTHS:
                    try:
                        d = np.array([sc[(k, F, r, "q", o, s)] - sc[(k, F, r, "lin", o, s)] for s in SEEDS])
                        db = np.array([sc[(k, F, r, "beyond", o, s)] - sc[(k, F, r, "lin", o, s)] for s in SEEDS])
                    except KeyError:
                        continue
                    bs = d[rng.integers(0, 8, (10000, 8))].mean(1)
                    res[(k, r, o, F)] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(db.mean()))
                    print(f"{k:5s} r={r:2d} {o:9s} F={F:3d}: q - lin {d.mean():+.4f} [{res[(k, r, o, F)][1]:+.4f}, {res[(k, r, o, F)][2]:+.4f}]"
                          f"   beyond - lin {db.mean():+.4f}")
        R = RS[-1]
        try:
            pos = [F for F in WIDTHS if res[(k, R, "sgd_tuned", F)][1] > 0 and res[(k, R, "lars", F)][1] <= 0 <= res[(k, R, "lars", F)][2]]
            null = all(res[(k, R, "sgd_tuned", F)][1] <= 0 <= res[(k, R, "sgd_tuned", F)][2] for F in WIDTHS)
            verdicts[k] = "SUPPORTED" if len(pos) >= 2 else "FALSIFIED" if null else "INCONCLUSIVE"
        except KeyError:
            verdicts[k] = "INCOMPLETE"
        print(f"{k}: {verdicts[k]}")
    v = list(verdicts.values())
    overall = "SUPPORTED" if all(x == "SUPPORTED" for x in v) else "FALSIFIED" if all(x == "FALSIFIED" for x in v) else "MIXED/INCONCLUSIVE"
    print("OVERALL:", overall)
    json.dump(dict(rows={"|".join(map(str, key)): val for key, val in res.items()}, per_task=verdicts, overall=overall),
              open(os.path.join(ROOT, "theory_out", "se_stage1_analysis.json"), "w"), indent=1)


def selftest():
    """build_split/forward_split must equal E1's build/forward exactly (values and gradients)."""
    F, L = 8, 12; X = torch.randn(5, E.NPCA, dtype=torch.float64); y = torch.randint(0, 10, (5,))
    P1 = E.build(F, L, 3, 1.4, "cpu"); P2 = build_split(F, L, 3, 1.4, "cpu")
    o1 = E.forward(X, P1, "tanh"); o2 = forward_split(X, P2)
    g1 = torch.autograd.grad(torch.nn.functional.cross_entropy(o1, y), P1)[1]; g2 = torch.autograd.grad(torch.nn.functional.cross_entropy(o2, y), P2)[1:-1]
    d = max((o1 - o2).abs().max().item(), max((g1[l] - g2[l]).abs().max().item() for l in range(L)))
    print(f"selftest: max |E1 - split| over outputs and layer gradients = {d:.1e} -> {'PASS' if d < 1e-13 else 'FAIL'}")


def bench(device):
    import time
    for F, r in ((16, 4), (64, 16)):
        t = time.time(); global STEPS; s0 = STEPS; STEPS = 50
        train("mnist", F, r, "q", "sgd_tuned", 0.01, 1, device); STEPS = s0
        print(f"{device}: F={F} L={F * r}: {(time.time() - t) / 50 * 1000:.1f} ms/step", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["build-cifar", "run", "analyze", "bench", "selftest"])
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--only-task"); ap.add_argument("--phase", default="tune")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.mode == "build-cifar":
        build_cifar()
    elif a.mode == "selftest":
        selftest()
    elif a.mode == "bench":
        bench(a.device)
    elif a.mode == "run":
        run(a.phase, a.shard, a.procs, a.device, a.only_task)
    else:
        analyze()
