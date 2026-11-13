#!/usr/bin/env python3
"""E1 runner: trainability against depth/width. Implements experiments/PREREG_e1_depth.md (commit 6d97b08).

Written 2026-09-18, before any outcome-bearing run. Everything below that the pre-registration fixes is
implemented as written there; the details it leaves open are fixed HERE, before any run, and listed so an
auditor can check them:

  D1  Network: z0 = x W_in, W_in ~ N(0, 1/64); z_l = phi(z_{l-1}) W_l for l = 1..L, W_l ~ N(0, g/F);
      logits = phi(z_L) W_out, W_out ~ N(0, 1/F). No biases anywhere. phi = tanh or identity.
  D2  Common random numbers: all weights come from one CPU generator seeded by the seed alone, drawn as
      standard normals in a fixed order and then scaled, so every arm at (F, L, seed) shares its draws and
      differs only in the scale g. Batch indices come from a second generator seeded by (seed, 1).
  D3  Batches: 128 indices drawn uniformly with replacement from the 60,000 training images at each step.
  D4  SGD is plain: p <- p - lr * grad, no momentum, no weight decay. Adam is torch.optim.Adam with
      default betas and eps.
  D5  A run whose loss becomes non-finite is recorded with diverged = true and final loss log(10) (chance).
      During tuning a diverged LR therefore loses to any LR that trains.
  D6  LR choice: the tuning-seed run with the lowest final loss; ties go to the smaller LR.
  D7  Test accuracy: the full 10,000-image test set, once, after the last step.
  D8  PCA: 64 components from an SVD of the centred training images (float64). Each component is
      standardized with the training-set std, and the same transform is applied to the test set.
  D9  H2's interval: the two cells (F=16, L=256) and (F=64, L=256) are different networks, so their
      seed-level log-loss differences are resampled independently (10,000 resamples each).

The calibration gate is as amended in PREREG_e1_depth_amendment1.md: it needs the predicted sign.

Stages (the order is enforced):
  calib   linear arms L0 and L1: the positive-control GATE, which runs first
  tanh    arms A0, A1 and A2; refused unless calib is complete and its gate PASSES
  adam    arms A0adam and A1adam (secondary)
Each stage has a tuning pass (--tune, seed 1000, seven LRs) and an evaluation pass (--eval, 8 seeds).

Usage
  python experiments/e1_depth.py --selftest                      # no data needed
  python experiments/e1_depth.py --prepare --data DIR            # build the PCA cache once, before sharding
  python experiments/e1_depth.py --pilot --data DIR              # runtime only, reads no loss
  python experiments/e1_depth.py --stage calib --tune --data DIR [--shard i/n] [--device cuda:0]
  python experiments/e1_depth.py --stage calib --eval --data DIR [--shard i/n]
  python experiments/e1_depth.py --analyze
DIR holds the four MNIST IDX files (train-images-idx3-ubyte, train-labels-idx1-ubyte, t10k-..., .gz or not).
--synthetic swaps in a Gaussian-mixture stand-in for testing the mechanics. Its rows are tagged
data = "synthetic", and --analyze will not give a verdict from them.
"""
import argparse, gzip, json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "iclr_out")
PREREG_COMMIT = "6d97b08"

FROZEN = {16: dict(gx=2.09054, glin=1.06588),       # PREREG_e1_depth.md, frozen operating points
          32: dict(gx=1.52005, glin=1.03208),
          64: dict(gx=1.30283, glin=1.01584)}
RS = (0.5, 1, 2, 4, 8)
LRS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
TUNE_SEED = 1000
SEEDS = [42, 7, 13, 21, 37, 55, 71, 89]
BATCH, STEPS, LAST, NPCA, NCLS = 128, 3000, 100, 64, 10
CHANCE = math.log(NCLS)
ARMS = {"L0": ("linear", "one", "sgd"), "L1": ("linear", "glin", "sgd"),
        "A0": ("tanh", "one", "sgd"), "A1": ("tanh", "gx", "sgd"), "A2": ("tanh", "glin", "sgd"),
        "A0adam": ("tanh", "one", "adam"), "A1adam": ("tanh", "gx", "adam")}
STAGES = {"calib": ["L0", "L1"], "tanh": ["A0", "A1", "A2"], "adam": ["A0adam", "A1adam"]}


def gain(arm, F):
    k = ARMS[arm][1]
    return 1.0 if k == "one" else FROZEN[F][k]


def cells():
    return [(F, int(round(2 * F * r)), r) for F in (16, 32, 64) for r in RS]


# ---------------------------------------------------------------------------- data
def _idx(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as fh:
        b = fh.read()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)


def _find(d, stem):
    for s in (stem, stem + ".gz"):
        if os.path.exists(os.path.join(d, s)):
            return os.path.join(d, s)
    raise FileNotFoundError(f"{stem}[.gz] not found in {d}")


def load_data(data_dir, synthetic):
    if synthetic:
        rng = np.random.default_rng(0)
        mu = rng.standard_normal((NCLS, NPCA)) * 0.6
        ytr = rng.integers(0, NCLS, 60000); yte = rng.integers(0, NCLS, 10000)
        Xtr = mu[ytr] + rng.standard_normal((60000, NPCA)); Xte = mu[yte] + rng.standard_normal((10000, NPCA))
        s = Xtr.std(0); m = Xtr.mean(0)
        return (Xtr - m) / s, ytr, (Xte - m) / s, yte, "synthetic"
    cache = os.path.join(OUTDIR, "e1_mnist_pca64.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Xtr"], z["ytr"], z["Xte"], z["yte"], "mnist"
    Xtr = _idx(_find(data_dir, "train-images-idx3-ubyte")).reshape(-1, 784).astype(np.float64) / 255.0
    ytr = _idx(_find(data_dir, "train-labels-idx1-ubyte")).astype(np.int64)
    Xte = _idx(_find(data_dir, "t10k-images-idx3-ubyte")).reshape(-1, 784).astype(np.float64) / 255.0
    yte = _idx(_find(data_dir, "t10k-labels-idx1-ubyte")).astype(np.int64)
    assert Xtr.shape == (60000, 784) and Xte.shape == (10000, 784), (Xtr.shape, Xte.shape)
    m = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - m, full_matrices=False)
    P = Vt[:NPCA].T
    Ztr = (Xtr - m) @ P; Zte = (Xte - m) @ P
    s = Ztr.std(0)
    Ztr /= s; Zte /= s
    os.makedirs(OUTDIR, exist_ok=True)
    tmp = cache + f".tmp{os.getpid()}.npz"                    # atomic: shards never read a half-written cache
    np.savez(tmp, Xtr=Ztr, ytr=ytr, Xte=Zte, yte=yte)
    os.replace(tmp, cache)
    return Ztr, ytr, Zte, yte, "mnist"


# ---------------------------------------------------------------------------- model
def draw_weights(F, L, seed):
    """Standard-normal draws in a fixed order from a generator seeded by the seed alone (D2)."""
    gen = torch.Generator().manual_seed(int(seed))
    Win = torch.randn(NPCA, F, generator=gen, dtype=torch.float64)
    Ws = torch.randn(L, F, F, generator=gen, dtype=torch.float64)
    Wout = torch.randn(F, NCLS, generator=gen, dtype=torch.float64)
    return Win, Ws, Wout


def build(F, L, seed, g, device):
    Win, Ws, Wout = draw_weights(F, L, seed)
    ps = [Win / math.sqrt(NPCA), Ws * math.sqrt(g / F), Wout / math.sqrt(F)]
    return [p.to(device).requires_grad_(True) for p in ps]


def forward(X, params, act):
    Win, Ws, Wout = params
    phi = torch.tanh if act == "tanh" else (lambda t: t)
    z = X @ Win
    for l in range(Ws.shape[0]):
        z = phi(z) @ Ws[l]
    return phi(z) @ Wout


def batches(seed, n):
    return np.random.default_rng([int(seed), 1]).integers(0, n, size=(STEPS, BATCH))


def train_one(data, arm, F, L, seed, lr, device, steps=STEPS, time_only=False):
    Xtr, ytr, Xte, yte = data
    act, _, opt = ARMS[arm]
    params = build(F, L, seed, gain(arm, F), device)
    Xt = torch.as_tensor(Xtr, dtype=torch.float64, device=device)
    yt = torch.as_tensor(ytr, dtype=torch.int64, device=device)
    idx = batches(seed, Xtr.shape[0])
    adam = torch.optim.Adam(params, lr=lr) if opt == "adam" else None
    losses = []; diverged = False; t0 = time.time()
    for s in range(steps):
        b = torch.as_tensor(idx[s], device=device)
        loss = torch.nn.functional.cross_entropy(forward(Xt[b], params, act), yt[b])
        if not torch.isfinite(loss):
            diverged = True
            break
        if adam is not None:
            adam.zero_grad(); loss.backward(); adam.step()
        else:
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, gr in zip(params, grads):
                    p -= lr * gr
        if not time_only:
            losses.append(float(loss.detach()))
    secs = time.time() - t0
    if time_only:
        return dict(secs_per_step=secs / steps)
    if diverged or not all(map(math.isfinite, losses[-LAST:])):
        final, diverged = CHANCE, True                      # D5
    else:
        final = float(np.mean(losses[-LAST:]))
    with torch.no_grad():
        acc = float((forward(torch.as_tensor(Xte, dtype=torch.float64, device=device), params, act).argmax(1)
                     == torch.as_tensor(yte, device=device)).double().mean()) if not diverged else float("nan")
    return dict(final_loss=final, diverged=diverged, test_acc=acc, secs=secs)


# ---------------------------------------------------------------------------- bookkeeping
def out_path(shard):
    return os.path.join(OUTDIR, f"e1_depth.shard{shard[0]}of{shard[1]}.jsonl")


def load_rows():
    rows = []
    if os.path.isdir(OUTDIR):
        for f in sorted(os.listdir(OUTDIR)):
            if f.startswith("e1_depth.shard") and f.endswith(".jsonl"):
                rows += [json.loads(l) for l in open(os.path.join(OUTDIR, f)) if l.strip()]
    return rows


def key(r):
    return (r["arm"], r["F"], r["L"], r["seed"], r["lr"], r["tuning"], r["data"])


def chosen_lr(rows, arm, F, L, data):
    t = [r for r in rows if r["tuning"] and r["arm"] == arm and r["F"] == F and r["L"] == L and r["data"] == data]
    if len(t) < len(LRS):
        return None
    best = min(t, key=lambda r: (r["final_loss"], r["lr"]))   # D6
    return best["lr"]


def jobs(stage, tune, rows, data):
    out = []
    for arm in STAGES[stage]:
        for F, L, r in cells():
            if tune:
                out += [(arm, F, L, r, TUNE_SEED, lr, True) for lr in LRS]
            else:
                lr = chosen_lr(rows, arm, F, L, data)
                if lr is None:
                    continue
                out += [(arm, F, L, r, s, lr, False) for s in SEEDS]
    return out


# ---------------------------------------------------------------------------- statistics
def boot_mean(x, n=10000, seed=0):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, x.size, (n, x.size))].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), b


def paired(rows, a, b, F, L, data):
    """Seed-paired log-loss differences log l_a - log l_b (positive: b trains better)."""
    ev = {(r["arm"], r["seed"]): r for r in rows
          if not r["tuning"] and r["F"] == F and r["L"] == L and r["data"] == data}
    d = [math.log(ev[(a, s)]["final_loss"]) - math.log(ev[(b, s)]["final_loss"])
         for s in SEEDS if (a, s) in ev and (b, s) in ev]
    return d if len(d) == len(SEEDS) else None


def seed_mean_loss(rows, arm, F, L, data):
    v = [r["final_loss"] for r in rows if not r["tuning"] and r["arm"] == arm and r["F"] == F
         and r["L"] == L and r["data"] == data]
    return float(np.mean(v)) if len(v) == len(SEEDS) else None


def gate(rows, data):
    """Positive control, as amended (PREREG_e1_depth_amendment1.md): at r = 8, PASS iff Delta_lin's CI lies
    entirely above 0 for 2+ widths and entirely below 0 for none. A CI below 0 is the control running backwards."""
    res, miss = {}, []
    for F in (16, 32, 64):
        d = paired(rows, "L0", "L1", F, 16 * F, data)
        if d is None:
            miss.append(F); continue
        m, lo, hi, _ = boot_mean(d)
        res[F] = dict(delta_lin=m, lo=lo, hi=hi, detects=lo > 0, backwards=hi < 0)
    if miss:
        return "INCOMPLETE", res
    if any(v["backwards"] for v in res.values()):
        return "VOID (CONTROL CONTRADICTS THEORY)", res
    return ("PASS" if sum(v["detects"] for v in res.values()) >= 2 else "VOID"), res


def decide(rows, data):
    g, gres = gate(rows, data)
    out = dict(gate=g, gate_cells=gres)
    if g != "PASS":
        out["verdict"] = "INCOMPLETE" if g == "INCOMPLETE" else "VOID"
        return out
    h1, void_cells, below = {}, [], 0
    for F in (16, 32, 64):
        L = 16 * F
        a1 = seed_mean_loss(rows, "A1", F, L, data)
        d = paired(rows, "A0", "A1", F, L, data)
        if d is None or a1 is None:
            out["verdict"] = "INCOMPLETE"; return out
        m, lo, hi, _ = boot_mean(d)
        floor = a1 >= 0.95 * CHANCE
        h1[F] = dict(delta=m, lo=lo, hi=hi, A1_loss=a1, void_floor=floor)
        if floor:
            void_cells.append(F)
        elif hi <= 0:
            below += 1
    d16, d64 = paired(rows, "A0", "A1", 16, 256, data), paired(rows, "A0", "A1", 64, 256, data)
    if d16 is None or d64 is None:
        out["verdict"] = "INCOMPLETE"; return out
    _, _, _, b16 = boot_mean(d16, seed=1)
    _, _, _, b64 = boot_mean(d64, seed=2)                               # D9: independent resampling
    diff = b16 - b64
    h2 = dict(diff=float(np.mean(d16) - np.mean(d64)), lo=float(np.percentile(diff, 2.5)),
              hi=float(np.percentile(diff, 97.5)))
    H1 = all(not h1[F]["void_floor"] and h1[F]["lo"] > 0 for F in h1)
    H2 = h2["lo"] > 0
    if below >= 2 or h2["hi"] < 0:
        v = "FALSIFIED"
    elif H1 and H2:
        v = "SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    out.update(H1=H1, H1_cells=h1, H2=H2, H2_cell=h2, void_floor_widths=void_cells, verdict=v)
    return out


def secondary(rows, data):
    sec = {}
    for F, L, r in cells():
        c = {}
        for name, (a, b) in {"A0_vs_A1": ("A0", "A1"), "A2_vs_A1": ("A2", "A1"),
                             "adam_A0_vs_A1": ("A0adam", "A1adam"), "lin_L0_vs_L1": ("L0", "L1")}.items():
            d = paired(rows, a, b, F, L, data)
            if d is not None:
                m, lo, hi, _ = boot_mean(d)
                c[name] = dict(delta=m, lo=lo, hi=hi)
        if "A0_vs_A1" in c and r <= 1:
            c["equivalent_0.1"] = c["A0_vs_A1"]["lo"] > -0.1 and c["A0_vs_A1"]["hi"] < 0.1
        if "A0_vs_A1" in c and "lin_L0_vs_L1" in c and abs(c["lin_L0_vs_L1"]["delta"]) > 1e-12:
            c["ratio_to_linear"] = c["A0_vs_A1"]["delta"] / c["lin_L0_vs_L1"]["delta"]
        acc = {}
        for a in ARMS:
            v = [x["test_acc"] for x in rows if not x["tuning"] and x["arm"] == a and x["F"] == F
                 and x["L"] == L and x["data"] == data and math.isfinite(x["test_acc"])]
            if v:
                acc[a] = float(np.mean(v))
        c["test_acc"] = acc
        sec[f"F{F}_L{L}_r{r}"] = c
    return sec


# ---------------------------------------------------------------------------- self-test
def selftest():
    ok = True
    def check(name, cond):
        nonlocal ok
        print(f"  [{'ok' if cond else 'FAIL'}] {name}"); ok &= bool(cond)
    print("self-test")
    a = build(16, 8, 42, 1.0, "cpu"); b = build(16, 8, 42, FROZEN[16]["gx"], "cpu")
    check("common random numbers: hidden weights differ only by sqrt(g ratio)",
          torch.allclose(b[1] / a[1], torch.full_like(a[1], math.sqrt(FROZEN[16]["gx"]))))
    check("common random numbers: input and readout identical across arms",
          torch.equal(a[0], b[0]) and torch.equal(a[2], b[2]))
    check("float64 throughout", all(p.dtype == torch.float64 for p in a))
    check("depth grid is 2F*r", [L for _, L, _ in cells()][:5] == [16, 32, 64, 128, 256]
          and max(L for _, L, _ in cells()) == 1024)
    check("matched-depth cell L=256 exists at F=16 (r=8) and F=64 (r=2)",
          (16, 256, 8) in cells() and (64, 256, 2) in cells())
    X = torch.randn(5, NPCA, dtype=torch.float64)
    W = build(16, 3, 7, 1.0, "cpu")
    lin = X @ W[0] @ W[1][0] @ W[1][1] @ W[1][2] @ W[2]
    check("linear arm is exactly the matrix product", torch.allclose(forward(X, W, "linear"), lin))
    # the linear exponent: a width-F linear chain at g = g_lin(F) has zero growth rate, at g = 1 it has gamma_F
    F, L, n = 16, 400, 64
    rates = {}
    for gg in (1.0, FROZEN[F]["glin"]):
        vals = []
        for s in range(n):
            gen = torch.Generator().manual_seed(s)
            v = torch.randn(1, F, generator=gen, dtype=torch.float64); tot = 0.0
            for _ in range(L):
                v = v @ (torch.randn(F, F, generator=gen, dtype=torch.float64) * math.sqrt(gg / F))
                nv = float(v.norm()); tot += math.log(nv); v = v / nv
            vals.append(tot / L)
        rates[gg] = float(np.mean(vals))
    check(f"linear calibration gap is 1/(2F) per layer: measured {rates[FROZEN[F]['glin']] - rates[1.0]:.4f}"
          f" vs {1 / (2 * F):.4f}", abs((rates[FROZEN[F]["glin"]] - rates[1.0]) - 1 / (2 * F)) < 0.006)
    # decision logic on fabricated rows (never written to disk)
    def fake(delta_tanh, delta_lin, a1loss=0.5):
        rows = []
        rng = np.random.default_rng(3)
        for F, L, r in cells():
            for s in SEEDS:
                for arm, base in (("L1", 0.5), ("L0", 0.5 * math.exp(delta_lin * r / 8)),
                                  ("A1", a1loss), ("A0", a1loss * math.exp(delta_tanh * r / 8))):
                    rows.append(dict(arm=arm, F=F, L=L, seed=s, lr=0.01, tuning=False, data="fake",
                                     final_loss=base * math.exp(0.01 * rng.standard_normal()), test_acc=0.9))
        return rows
    check("decision: clear L/F effect -> SUPPORTED", decide(fake(1.0, 1.0), "fake")["verdict"] == "SUPPORTED")
    check("decision: tanh arms equal -> FALSIFIED", decide(fake(-0.3, 1.0), "fake")["verdict"] == "FALSIFIED")
    check("decision: control undetectable -> VOID", decide(fake(1.0, 0.0), "fake")["verdict"] == "VOID")
    bk = decide(fake(1.0, -1.0), "fake")
    check("decision: control running BACKWARDS -> VOID, flagged (amendment 1)",
          bk["verdict"] == "VOID" and "CONTRADICTS" in bk["gate"])
    fl = decide(fake(1.0, 1.0, a1loss=2.25), "fake")
    check("decision: A1 at the floor -> cells void, not SUPPORTED",
          fl["verdict"] != "SUPPORTED" and len(fl.get("void_floor_widths", [])) == 3)
    check("tuning picks the lowest loss, smaller LR on ties",
          chosen_lr([dict(arm="A0", F=16, L=16, lr=lr, tuning=True, data="x", final_loss=1.0 if lr in (1e-2, 3e-2) else 2.0)
                     for lr in LRS], "A0", 16, 16, "x") == 1e-2)
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prepare", action="store_true", help="build the PCA cache once, before launching shards")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--stage", choices=list(STAGES))
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "mnist"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--steps", type=int, default=STEPS, help="ONLY for --synthetic smoke tests")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.steps != STEPS and not a.synthetic:
        sys.exit("--steps may only be changed with --synthetic (the pre-registration fixes 3000)")
    if a.analyze:
        rows = load_rows()
        for data in sorted({r["data"] for r in rows}):
            res = dict(decision=decide(rows, data), secondary=secondary(rows, data), prereg=PREREG_COMMIT)
            if data != "mnist":
                res["decision"]["verdict"] = f"NOT A VERDICT (data = {data})"
            p = os.path.join(OUTDIR, f"e1_depth_analysis_{data}.json")
            json.dump(res, open(p, "w"), indent=1)
            print(f"[{data}] gate {res['decision']['gate']}  ->  {res['decision']['verdict']}   ({p})")
        return
    Xtr, ytr, Xte, yte, data = load_data(a.data, a.synthetic)
    D = (Xtr, ytr, Xte, yte)
    if a.prepare:
        print(f"data ready: {data}  train {Xtr.shape}  test {Xte.shape}  classes {np.bincount(ytr).tolist()}")
        return
    if a.pilot:                                   # runtime only: no loss or accuracy is read or printed
        for F in (16, 32, 64):
            for L in (2 * F, 16 * F):
                t = train_one(D, "A1", F, L, TUNE_SEED, 1e-3, a.device, steps=20, time_only=True)
                print(f"F={F:3d} L={L:5d}  {t['secs_per_step'] * 1e3:7.1f} ms/step  -> {t['secs_per_step'] * STEPS:6.0f} s/run")
        return
    if not a.stage or a.tune == a.eval:
        sys.exit("give --stage and exactly one of --tune / --eval")
    rows = load_rows()
    if a.stage in ("tanh", "adam") and data == "mnist":
        g, _ = gate(rows, data)
        if g != "PASS":
            sys.exit(f"refused: the calibration gate is {g}. The pre-registration runs the tanh test only after it PASSES.")
    i, n = map(int, a.shard.split("/"))
    done = {key(r) for r in rows}
    todo = [j for k, j in enumerate(jobs(a.stage, a.tune, rows, data)) if k % n == i]
    os.makedirs(OUTDIR, exist_ok=True)
    print(f"{a.stage} {'tune' if a.tune else 'eval'}  shard {i}/{n}  {len(todo)} jobs  device {a.device}  data {data}", flush=True)
    for arm, F, L, r, seed, lr, tuning in todo:
        if (arm, F, L, seed, lr, tuning, data) in done:
            continue
        res = train_one(D, arm, F, L, seed, lr, a.device, steps=a.steps)
        row = dict(arm=arm, act=ARMS[arm][0], opt=ARMS[arm][2], F=F, L=L, r=r, g=gain(arm, F), seed=seed, lr=lr,
                   tuning=tuning, data=data, steps=a.steps, platform=a.device.split(":")[0],
                   torch=torch.__version__, prereg=PREREG_COMMIT, **res)
        with open(out_path((i, n)), "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"  {arm:7s} F={F:3d} L={L:5d} seed={seed:5d} lr={lr:.0e}  {'DIVERGED' if res['diverged'] else ''}"
              f"  {res['secs']:.0f}s", flush=True)      # loss deliberately not printed during runs


if __name__ == "__main__":
    main()
