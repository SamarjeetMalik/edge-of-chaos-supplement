#!/usr/bin/env python3
"""E-h: first-sign-change audit of the remaining per-group results (pre-registered: experiments/PREREG_eh_audit.md).

Arms (settings copied from the stored rows):
  A  bias test         iclr_out/bias_scaling.json          MLP, sigma_b in {0.3, 0}, F 16..1024, L 160, S 8, 64-pt grid
  B  softsign test     iclr_out/softsign_prefactor.jsonl    MLP, softsign, F 128..1024, L 2560, S 8
  C  graph re-measures iclr_out/scaling_graphs{2,3,4}.jsonl 19 cells, S 4
  D  corpus, 4 acts    e1_out/e1_width.json                 erf, arctan, softsign, sublinear; 24 graphs; F 16..256; L 160; S 8
  E  rate test v2      iclr_out/bipartite_rate_v2.jsonl     Q4, rr4-n16; F 256, 512, 1024; L 2560; 32 groups x 4 (CUDA rows)
  F  rate test v3      iclr_out/bipartite_rate_v3.jsonl     Q4, rr4-n16; F 2048; L 2560; 32 groups x 4 (amendment 2: host CPUs,
                                                            torch CPU generator, so a fresh replication, not a bit-exact one)
Usage: python experiments/eh_audit.py selftest --device cuda:0
       python experiments/eh_audit.py run {A,B,C,D,E} --device cuda:0
       python experiments/eh_audit.py run F --cpu --procs 128        (amendment 2)
       python experiments/eh_audit.py analyze
"""
import argparse, json, math, os, sys, time
import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
import gpu_field as GF                                            # noqa: E402
from gpu_field import gpu_field, first_cross_interp, boot         # noqa: E402
import finite_width as FWL                                        # noqa: E402

# activations exactly as experiments/e1_width.growth_field_act (torch versions)
GF.ACTS.update({
    "erf": (lambda Z, t: t.erf(math.sqrt(math.pi) * Z / 2.0), lambda Z, t, H: t.exp(-math.pi * Z * Z / 4.0)),
    "arctan": (lambda Z, t: t.atan(Z), lambda Z, t, H: 1.0 / (1.0 + Z * Z)),
    "sublinear": (lambda Z, t: Z * (1.0 + Z ** 2) ** -0.25, lambda Z, t, H: (1.0 + Z ** 2) ** -1.25 * (1.0 + 0.5 * Z ** 2)),
    "linear": (lambda Z, t: Z, lambda Z, t, H: t.ones_like(Z)),         # arm C's linear control (not present in the first run)
})
SEEDS8 = [42, 7, 13, 21, 37, 55, 71, 89]
SEEDS32 = SEEDS8 + [97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223]
OUT = os.path.join(ROOT, "theory_out", "eh_audit")
IO = lambda f: os.path.join(ROOT, "iclr_out", f)


def gpu_field_bias(A, ss, sn, L, F, seed, sb, device):
    """gpu_field with the reference's bias term sigma_b * b, b ~ N(0, I_F) per layer (tanh)."""
    import torch
    dev = torch.device(device); dt = torch.float64; n = A.shape[0]; nc = ss.size
    At = torch.as_tensor(A, dtype=dt, device=dev)
    ss_ = torch.as_tensor(ss / math.sqrt(F), dtype=dt, device=dev).view(nc, 1, 1)
    sn_ = torch.full((nc, 1, 1), sn / math.sqrt(F), dtype=dt, device=dev)
    g = torch.Generator(device=dev); g.manual_seed(int(seed))
    H = torch.ones((nc, n, F), dtype=dt, device=dev)
    v = torch.randn((nc, n, F), dtype=dt, device=dev, generator=g); v = v / v.flatten(1).norm(dim=1).view(nc, 1, 1)
    logs = torch.empty((L, nc), dtype=dt, device=dev)
    for l in range(L):
        Ws = torch.randn((F, F), dtype=dt, device=dev, generator=g); Wn = torch.randn((F, F), dtype=dt, device=dev, generator=g)
        b = torch.randn((1, F), dtype=dt, device=dev, generator=g)
        Z = ss_ * (H @ Ws) + sn_ * ((At @ H) @ Wn) + sb * b
        H = torch.tanh(Z); v = (1.0 - H * H) * (ss_ * (v @ Ws) + sn_ * ((At @ v) @ Wn))
        nrm = v.flatten(1).norm(dim=1); logs[l] = torch.log(nrm + 1e-300); v = v / nrm.view(nc, 1, 1)
    return logs[L // 2:].mean(0).cpu().numpy()


def corpus_graph(name):
    G = {g["graph"]: g for g in json.load(open(os.path.join(ROOT, "e8_out", "e8_corpus.json")))["graphs"]}
    return nx.to_numpy_array(nx.from_graph6_bytes(G[name]["g6"].encode()))


def graph(name):
    if name == "mlp": return np.array([[2.0]])
    if name == "Q4":
        G = nx.hypercube_graph(4); return np.asarray(nx.to_numpy_array(G, nodelist=sorted(G.nodes())))
    if name == "rr4-n16": return nx.to_numpy_array(nx.random_regular_graph(4, 16, seed=7))
    return corpus_graph(name)


def mid_cross(ss, y):
    i = np.where(np.diff(np.sign(y)) != 0)[0]
    return float(0.5 * (ss[i[0]] + ss[i[0] + 1])) if i.size else float("nan")


def cells(arm):
    if arm == "A":
        for r in json.load(open(IO("bias_scaling.json")))["rows"]:
            s = r["sigma_ind"]; F = r["F"]
            yield dict(arm=arm, key=f"sb{r['sigma_b']}_F{F}", graph="mlp", act="tanh", F=F, L=160, S=8, sb=r["sigma_b"],
                       ss=np.linspace(0.97 * s, (1.9 if F <= 48 else 1.4) * s, 64), base=s, loc="interp", seeds=SEEDS8, stored=r)
    elif arm == "B":
        for r in map(json.loads, open(IO("softsign_prefactor.jsonl"))):
            lo, hi, n = r["grid"]; b = FWL.ray_boundary(r["F"])
            yield dict(arm=arm, key=f"F{r['F']}", graph="mlp", act="softsign", F=r["F"], L=r["L"], S=r["S"], sb=0.0,
                       ss=np.linspace(lo * b, hi * b, n), base=b, loc="interp", seeds=SEEDS8, stored=r)
    elif arm == "C":
        for f in ("scaling_graphs2.jsonl", "scaling_graphs3.jsonl", "scaling_graphs4.jsonl"):
            for r in map(json.loads, open(IO(f))):
                lo, hi, n = r["grid"]; b = FWL.ray_boundary(r["F"])
                yield dict(arm=arm, key=f"{r['graph']}_{r['act']}_F{r['F']}_L{r['L']}", graph=r["graph"], act=r["act"], F=r["F"],
                           L=r["L"], S=r["S"], sb=0.0, ss=np.linspace(lo * b, hi * b, n), base=b, loc="interp", seeds=SEEDS8, stored=r)
    elif arm == "D":
        d = json.load(open(os.path.join(ROOT, "e1_out", "e1_width.json")))
        for r in d["rows"]:
            if r["act"] != "tanh" and r["F"] in (16, 48, 128, 256):
                yield dict(arm=arm, key=f"{r['graph']}_{r['act']}_F{r['F']}", graph=r["graph"], act=r["act"], F=r["F"], L=d["L"],
                           S=d["S"], sb=0.0, ss=np.linspace(0.3, 3.0, d["res"]), base=FWL.ray_boundary(r["F"]), loc="mid",
                           seeds=SEEDS8, stored=r)
    elif arm == "E":
        for r in map(json.loads, open(IO("bipartite_rate_v2.jsonl"))):
            lo, hi, n = r["grid"]; b = FWL.ray_boundary(r["F"])
            yield dict(arm=arm, key=f"{r['graph']}_F{r['F']}", graph=r["graph"], act="tanh", F=r["F"], L=r["L"], S=r["S"], sb=0.0,
                       ss=np.linspace(lo * b, hi * b, n), base=b, loc="interp", seeds=SEEDS32, stored=r)
    elif arm == "F":
        for r in map(json.loads, open(IO("bipartite_rate_v3.jsonl"))):
            lo, hi, n = r["grid"]; b = FWL.ray_boundary(r["F"])
            yield dict(arm=arm, key=f"{r['graph']}_F{r['F']}", graph=r["graph"], act="tanh", F=r["F"], L=r["L"], S=r["S"], sb=0.0,
                       ss=np.linspace(lo * b, hi * b, n), base=b, loc="interp", seeds=SEEDS32, stored=r)


def path(c):
    if c["arm"] == "D":                                   # amendment 1: arm D uses the CPU reference executor
        return os.path.join(OUT_CPU, f"D_{c['key']}.npz")
    if c["arm"] == "F":                                   # amendment 2: arm F on the host CPUs
        return os.path.join(OUT_CPU, f"F_{c['key']}.npz")
    return os.path.join(OUT, f"{c['arm']}_{c['key']}.npz")


def fields(c, device):
    A = graph(c["graph"]); mu = float(np.abs(np.linalg.eigvalsh(A)).max()); sn = 1.0 / (2 * mu)
    one = (lambda sd: gpu_field_bias(A, c["ss"], sn, c["L"], c["F"], sd, c["sb"], device)) if c["sb"] > 0 else \
          (lambda sd: gpu_field(A, c["ss"], sn, c["L"], c["F"], sd, act=c["act"], device=device))
    return np.array([[one(b * 7919 + r) for r in range(c["S"])] for b in c["seeds"]])


def run(arm, device):
    os.makedirs(OUT, exist_ok=True)
    for c in cells(arm):
        if os.path.exists(path(c)):
            continue
        t = time.time(); fl = fields(c, device)
        np.savez(path(c), fields=fl, ss=c["ss"], base=c["base"], secs=time.time() - t)
        print(f"{arm} {c['key']}: {fl.shape} in {time.time() - t:.0f} s", flush=True)      # no outcome printed while running


OUT_CPU = os.path.join(ROOT, "theory_out", "eh_audit_cpu")


def _cpu_field(task):
    """One single-realization field with the ORIGINAL CPU executor (e1_width.growth_field_act, numpy RNG)."""
    import os as _os
    _os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from e1_width import growth_field_act
    key, A, ss, sn, L, F, seed, act = task
    return key, seed, growth_field_act(A, ss, np.array([sn]), L, F, seed, act=act)[:, 0]


def run_cpu_D(procs):
    """Amendment 1 (PREREG_eh_audit.md): arm D on the host CPUs with the reference executor."""
    from multiprocessing import Pool
    os.makedirs(OUT_CPU, exist_ok=True)
    todo = [c for c in cells("D") if not os.path.exists(os.path.join(OUT_CPU, f"D_{c['key']}.npz"))]
    tasks, meta = [], {}
    for c in todo:
        A = graph(c["graph"]); sn = 1.0 / (2 * float(np.abs(np.linalg.eigvalsh(A)).max())); meta[c["key"]] = c
        tasks += [(c["key"], A, c["ss"], sn, c["L"], c["F"], b * 7919 + r, c["act"]) for b in c["seeds"] for r in range(c["S"])]
    got = {k: {} for k in meta}
    with Pool(procs) as pool:
        for key, seed, fld in pool.imap_unordered(_cpu_field, tasks, chunksize=1):
            got[key][seed] = fld; c = meta[key]
            if len(got[key]) == len(c["seeds"]) * c["S"]:
                fl = np.array([[got[key][b * 7919 + r] for r in range(c["S"])] for b in c["seeds"]])
                np.savez(os.path.join(OUT_CPU, f"D_{key}.npz"), fields=fl, ss=c["ss"], base=c["base"])
                print(f"D(cpu) {key}: stored {fl.shape}", flush=True); del got[key]


def _cpu_torch_field(task):
    """One single-realization field with gpu_field on the host CPU (torch CPU generator), one thread."""
    import torch
    torch.set_num_threads(1)
    key, A, ss, sn, L, F, seed = task
    return key, seed, gpu_field(A, ss, sn, L, F, seed, act="tanh", device="cpu")


def run_cpu_F(procs):
    """Amendment 2 (PREREG_eh_audit.md): arm F (rate v3, F = 2048) on the host CPUs."""
    from multiprocessing import get_context
    os.makedirs(OUT_CPU, exist_ok=True)
    todo = [c for c in cells("F") if not os.path.exists(path(c))]
    tasks, meta = [], {}
    for c in todo:
        A = graph(c["graph"]); sn = 1.0 / (2 * float(np.abs(np.linalg.eigvalsh(A)).max())); meta[c["key"]] = c
        tasks += [(c["key"], A, c["ss"], sn, c["L"], c["F"], b * 7919 + r) for b in c["seeds"] for r in range(c["S"])]
    got = {k: {} for k in meta}; t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        for key, seed, fld in pool.imap_unordered(_cpu_torch_field, tasks, chunksize=1):
            got[key][seed] = fld; c = meta[key]
            if len(got[key]) == len(c["seeds"]) * c["S"]:
                fl = np.array([[got[key][b * 7919 + r] for r in range(c["S"])] for b in c["seeds"]])
                np.savez(path(c), fields=fl, ss=c["ss"], base=c["base"], secs=time.time() - t0)
                print(f"F(cpu) {key}: stored {fl.shape} in {time.time() - t0:.0f} s", flush=True); del got[key]


def slope_samples(cols, Fs, n=2000):
    """Per-resample slopes (NaN where any width's resample has no crossing); widths resampled independently."""
    x = np.log(Fs); B = np.array([c[1][:n] for c in cols]); ok = np.isfinite(B).all(0) & (B > 0).all(0)
    out = np.full(B.shape[1], np.nan)
    for k in np.nonzero(ok)[0]:
        out[k] = np.polyfit(x, np.log(B[:, k]), 1)[0]
    return float(np.polyfit(x, np.log([c[0] for c in cols]), 1)[0]), out


def selftest(device):
    """(1) E arm code path reproduces the stored CUDA group-42 crossing of Q4 F=256 bit-exactly; (2) the torch activations match
    the reference numpy ones to 1e-15; (3) the bias field runs."""
    c = next(c for c in cells("E") if c["key"] == "Q4_F256")
    A = graph("Q4"); sn = 1.0 / (2 * float(np.abs(np.linalg.eigvalsh(A)).max()))
    got = first_cross_interp(c["ss"], np.mean([gpu_field(A, c["ss"], sn, c["L"], 256, 42 * 7919 + r, device=device) for r in range(4)], 0))
    ok1 = got == c["stored"]["crossing_groups"][0]
    import torch
    from scipy.special import erf
    z = np.linspace(-6, 6, 1001); Z = torch.as_tensor(z, dtype=torch.float64)
    ref = {"erf": (erf(np.sqrt(np.pi) * z / 2), np.exp(-np.pi * z * z / 4)), "arctan": (np.arctan(z), 1 / (1 + z * z)),
           "sublinear": (z * (1 + z ** 2) ** -0.25, (1 + z ** 2) ** -1.25 * (1 + 0.5 * z ** 2))}
    err = max(max(np.abs(GF.ACTS[k][0](Z, torch).numpy() - v[0]).max(), np.abs(GF.ACTS[k][1](Z, torch, None).numpy() - v[1]).max())
              for k, v in ref.items())
    fb = gpu_field_bias(np.array([[2.0]]), np.array([1.2, 1.5]), 0.25, 40, 16, 1, 0.3, device)
    print(f"selftest: crossing {got!r} vs stored {c['stored']['crossing_groups'][0]!r} -> {'PASS' if ok1 else 'FAIL'}; "
          f"activation max err {err:.1e} -> {'PASS' if err < 1e-14 else 'FAIL'}; bias field {fb}")
    sys.exit(0 if ok1 and err < 1e-14 else 1)


# ------------------------------------------------------------------------------------------------ analysis
def load(c):
    d = np.load(path(c)); grp = d["fields"].mean(1)
    loc = mid_cross if c["loc"] == "mid" else first_cross_interp
    pct = lambda x: 100 * (np.asarray(x) / c["base"] - 1)
    return grp, c["ss"], loc, pct


def pooled_boot(c, rng, n=2000):
    grp, ss, loc, pct = load(c)
    per = pct([loc(ss, y) for y in grp]); pt = float(pct(loc(ss, grp.mean(0))))
    bs = np.array([loc(ss, grp[rng.integers(0, len(grp), len(grp))].mean(0)) for _ in range(n)])
    return dict(paper=boot(per), pooled=pt, boots=pct(bs), multi=int(sum((np.diff(np.sign(y)) != 0).sum() > 1 for y in grp)), ngroups=len(grp))


def slope_boot(cols, Fs, n=2000):
    """cols: list of (pooled point, bootstrap array) per width. Slope of log displacement vs log F."""
    x = np.log(Fs); pt = float(np.polyfit(x, np.log([c[0] for c in cols]), 1)[0])
    B = np.array([c[1][:n] for c in cols]); ok = np.isfinite(B).all(0) & (B > 0).all(0)
    s = [np.polyfit(x, np.log(B[:, k]), 1)[0] for k in np.nonzero(ok)[0]]
    return pt, float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), int((~ok).sum())


def analyze():
    rng = np.random.default_rng(0); V = {}
    C = {arm: [c for c in cells(arm) if os.path.exists(path(c))] for arm in "ABCDEF"}
    S = {(c["arm"], c["key"]): pooled_boot(c, rng) for arm in "ABCDE" for c in C[arm]}
    rngF = np.random.default_rng(1)                   # amendment 2: arm F draws from its own stream, so A-E are untouched
    S.update({(c["arm"], c["key"]): pooled_boot(c, rngF) for c in C["F"]})
    ci = lambda b: (float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5)))
    for (arm, key), r in sorted(S.items()):
        if arm != "D":
            lo, hi = ci(r["boots"])
            print(f"{arm} {key:32s} paper-style {r['paper'][0]:6.2f} [{r['paper'][1]:.2f},{r['paper'][2]:.2f}] groups>1 {r['multi']}/{r['ngroups']}"
                  f" | pooled {r['pooled']:6.2f} [{lo:.2f},{hi:.2f}]")
    # A: bias exponent over F >= 48, sigma_b = 0.3 (registered rule of bias_scaling.py / bias_exponent_ci.py)
    if len(C["A"]) == 12:
        for sb in (0.3, 0.0):
            Fs = [48, 128, 256, 512, 1024]; cols = [(S[("A", f"sb{sb}_F{F}")]["pooled"], S[("A", f"sb{sb}_F{F}")]["boots"]) for F in Fs]
            V[f"A_exponent_sb{sb}"] = slope_boot(cols, Fs)
        pt, lo, hi, _ = V["A_exponent_sb0.3"]
        V["A_verdict"] = ("CONFIRMED" if (hi < -0.5 or lo > -0.5) else "FALSIFIED" if not (lo <= -1 <= hi) else "INCONCLUSIVE")
        print(f"A: sigma_b=0.3 exponent (pooled) {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {V['A_verdict']} (was CONFIRMED, -1.07 [-1.57, -0.85]);"
              f" sigma_b=0 {V['A_exponent_sb0.0'][0]:+.3f} [{V['A_exponent_sb0.0'][1]:+.3f}, {V['A_exponent_sb0.0'][2]:+.3f}]")
    # B: softsign / tanh ratio against the E-g pooled tanh MLP at L = 2560
    if C["B"]:
        res = {}
        for F in (256, 512):
            sB = S.get(("B", f"F{F}")); tp = os.path.join(ROOT, "theory_out", "eg_audit", f"mlp_mlp_tanh_F{F}_L2560.npz")
            if sB is None or not os.path.exists(tp):
                continue
            ct = dict(arm="eg", key="", loc="interp", ss=np.load(tp)["ss"], base=float(np.load(tp)["base"]))
            d = np.load(tp); grp = d["fields"].mean(1); pct = lambda x: 100 * (np.asarray(x) / ct["base"] - 1)
            tpt = float(pct(first_cross_interp(ct["ss"], grp.mean(0))))
            tb = pct([first_cross_interp(ct["ss"], grp[rng.integers(0, 8, 8)].mean(0)) for _ in range(2000)])
            ratio = sB["pooled"] / tpt; rb = sB["boots"][:2000] / tb; lo, hi = ci(rb)
            res[F] = (ratio, lo, hi)
            print(f"B: F={F} softsign {sB['pooled']:.2f} / tanh {tpt:.2f} = {ratio:.2f} [{lo:.2f}, {hi:.2f}]")
        ok = all(F in res and res[F][1] <= 1.84 <= res[F][2] and res[F][1] > 1.3 for F in (256, 512))
        bad = any(F in res and (res[F][2] < 1.47 or res[F][1] > 2.21) for F in (256, 512))
        V["B_ratios"] = res; V["B_verdict"] = "FALSIFIED" if bad else "SUPPORTED" if ok else "INCONCLUSIVE"
        print(f"B: verdict {V['B_verdict']} (was SUPPORTED, 1.97 and 2.07)")
    # C: 'more depth removes the excess' (graphs4 rule): each of four graphs falls at F=1024 from L=160 to L=640 by more than
    #    its L=160 CI half-width. L=160 values for NCI1-g2, PROTEINS-g0, ENZYMES-g7 come from the E-g graphs8 arm.
    if C["C"]:
        eg = {r["graph"]: r for r in json.load(open(os.path.join(ROOT, "theory_out", "eg_audit_analysis.json")))["rows"]
              if r["arm"] == "graphs8" and r["F"] == 1024 and r["act"] == "tanh"}
        fall = {}
        for gname in ("NCI1-g2", "PROTEINS-g0", "ENZYMES-g7", "IMDB-MULTI-g5"):
            deep = S.get(("C", f"{gname}_tanh_F1024_L640"))
            if gname in eg:
                p160, lo160, hi160 = eg[gname]["pooled"]
            else:
                sh = S.get(("C", f"{gname}_tanh_F1024_L160")); p160 = sh["pooled"]; lo160, hi160 = ci(sh["boots"])
            if deep is None:
                continue
            fall[gname] = (p160, deep["pooled"], (hi160 - lo160) / 2, lo160, hi160)
            print(f"C: {gname:14s} F=1024 pooled L=160 {p160:.2f} -> L=640 {deep['pooled']:.2f} (L=160 CI half-width {(hi160 - lo160) / 2:.2f})")
        V["C_falls"] = fall                        # rule of scaling_study.py Q6: supported if each falls by more than its L=160
        V["C_verdict"] = ("REFUTED" if any(lo <= b <= hi for a, b, h, lo, hi in fall.values()) else   # CI half-width; refuted if
                          "SUPPORTED" if len(fall) == 4 and all(a - b > h for a, b, h, lo, hi in fall.values())   # any stays within
                          else "INCONCLUSIVE")                                                                  # its L=160 interval
        print(f"C: 'more depth removes the excess' {V['C_verdict']} (was: held on all four)")
    # D: exponents of the other four activations (pooled), rule as for tanh in E-g
    if len(C["D"]) == 384:
        graphs = sorted({c["graph"] for c in C["D"]}); Ws = [16, 48, 128, 256]; V["D"] = {}
        for act in ("erf", "arctan", "softsign", "sublinear"):
            X = np.array([[S[("D", f"{g}_{act}_F{F}")]["pooled"] for F in Ws] for g in graphs])
            lx = np.log(Ws); pt = float(np.polyfit(lx, np.log(X.mean(0)), 1)[0])
            bs = [np.polyfit(lx, np.log(X[i].mean(0)), 1)[0] for i in rng.integers(0, len(graphs), (10000, len(graphs)))]
            lo, hi = np.percentile(bs, [2.5, 97.5]); V["D"][act] = (pt, float(lo), float(hi), X.mean(0).tolist())
            print(f"D: {act:9s} exponent {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  means " + " ".join(f"{m:.1f}" for m in X.mean(0)))
        V["D_verdict"] = "STANDS" if all(v[1] <= -0.5 <= v[2] and not (v[1] <= -1 <= v[2]) for v in V["D"].values()) else "CHANGED"
        print(f"D: range {min(v[0] for v in V['D'].values()):+.2f} to {max(v[0] for v in V['D'].values()):+.2f} -> {V['D_verdict']}"
              " (was -0.53 to -0.61)")
    # E: rate v2 rule on pooled
    if len(C["E"]) == 6:
        res = {}
        for gname in ("Q4", "rr4-n16"):
            Fs = [256, 512, 1024]; cols = [(S[("E", f"{gname}_F{F}")]["pooled"], S[("E", f"{gname}_F{F}")]["boots"]) for F in Fs]
            res[gname] = slope_boot(cols, Fs); print(f"E: {gname} slope (pooled) {res[gname][0]:+.2f} [{res[gname][1]:+.2f}, {res[gname][2]:+.2f}]")
        b, nb = res["Q4"], res["rr4-n16"]
        V["E_verdict"] = ("SUPPORTED" if b[2] < -0.5 and b[2] < nb[1] else
                          "REFUTED" if (b[1] <= -0.5 <= b[2]) or not (b[2] < nb[1] or nb[2] < b[1]) else "INCONCLUSIVE")
        V["E_slopes"] = res; print(f"E: rate verdict {V['E_verdict']} (was REFUTED)")
    # F (amendment 2): the v3 rule on pooled values, four widths (arm E's pooled F = 256..1024 + arm F's F = 2048)
    if len(C["F"]) == 2 and len(C["E"]) == 6:
        Fs = [256, 512, 1024, 2048]; sl = {}
        for gname in ("Q4", "rr4-n16"):
            r = S[("F", f"{gname}_F2048")]
            print(f"F: {gname} F=2048 pooled {r['pooled']:.3f}% [{ci(r['boots'])[0]:.3f}, {ci(r['boots'])[1]:.3f}]  no-cross "
                  f"{np.isnan(r['boots']).mean():.3f}   per-group (paper-style, fresh draws) {r['paper'][0]:.3f}%   stored v3 per-group {next(c for c in C['F'] if c['graph'] == gname)['stored']['disp_pct']:.3f}%")
            cols = [(S[("E", f"{gname}_F{F}")]["pooled"], S[("E", f"{gname}_F{F}")]["boots"]) for F in Fs[:3]] + [(r["pooled"], r["boots"])]
            sl[gname] = slope_samples(cols, Fs)
        (pb, bb), (pn, bn) = sl["Q4"], sl["rr4-n16"]; d = bb - bn
        q = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))
        void = any(np.isnan(S[("F", f"{g}_F2048")]["boots"]).mean() > 0.25 for g in ("Q4", "rr4-n16"))
        (dlo, dhi), (blo, bhi) = q(d), q(bb)
        V["F_verdict"] = ("VOID" if void else
                          "SUPPORTED" if dhi < 0 and not (blo <= -0.5 <= bhi) else
                          "REFUTED" if dlo <= 0 <= dhi and pb > -0.75 else "INCONCLUSIVE")
        V["F_slopes"] = dict(Q4=[pb, blo, bhi], rr4=[pn, *q(bn)], diff=[pb - pn, dlo, dhi], valid=int(np.isfinite(d).sum()))
        print(f"F: slopes (pooled, 4 widths) Q4 {pb:+.2f} [{blo:+.2f}, {bhi:+.2f}]  rr4-n16 {pn:+.2f} [{q(bn)[0]:+.2f}, {q(bn)[1]:+.2f}]"
              f"  diff {pb - pn:+.2f} [{dlo:+.2f}, {dhi:+.2f}] ({np.isfinite(d).sum()} valid resamples) -> {V['F_verdict']} (v3 per-group: SUPPORTED)")
    json.dump(dict(verdicts=V, rows={f"{a}:{k}": dict(paper=r["paper"], pooled=r["pooled"], ci=ci(r["boots"]), multi=r["multi"])
                                     for (a, k), r in S.items()}),
              open(os.path.join(ROOT, "theory_out", "eh_audit_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "run", "analyze"]); ap.add_argument("arm", nargs="?")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--procs", type=int, default=96)
    a = ap.parse_args()
    if a.mode == "run" and a.arm == "D" and a.cpu:
        run_cpu_D(a.procs)
    elif a.mode == "run" and a.arm == "F" and a.cpu:
        run_cpu_F(a.procs)
    else:
        {"selftest": lambda: selftest(a.device), "run": lambda: run(a.arm, a.device), "analyze": analyze}[a.mode]()
