#!/usr/bin/env python3
"""E2 post hoc (exploratory, NOT registered; written after the registered verdict INCONCLUSIVE, 2026-09-25).

The registered analysis found the hub-dominated families (BA m = 2, 3; power-law cluster; max degree 6-15x the mean) with a flat
displacement Delta_x ~ 0.35 over F = 16..128, while ER, SBM, WS and geometric graphs shrink. Two artefacts could produce that:
  depth   L = 400 (100 burn-in) may be too short where the top eigenvalues are nearly degenerate (slow rotation of the
          node-uniform state onto the top eigenvector);
  grid    s <= 3.5 truncates a fixed Delta ~ 0.35 at F = 256 (s ~ 3.2).
Modes:
  split   re-analyse the stored registered fields with the families split by hubness (dmax/dmean < 3 vs >= 3)
  depth   ba2-n256, plc-n256 and er6-n256 (control) at F in {32, 64, 128, 256}, L in {400, 1600} (burn-in L/4), s in [0, 6]
          (25 gains), 32 fields each; pooled first crossing with a field bootstrap
  depth6400  the same three graphs at F in {128, 256} with L = 6400 added (reuses the stored L = 400, 1600 fields)
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import e2_corpus as E2

S2 = np.linspace(0.0, 6.0, 25)
OUT = os.path.join(ROOT, "theory_out", "e2_posthoc")


def cross(m, grid):
    for i in range(len(grid) - 1):
        if m[i] < 0 <= m[i + 1]:
            return float(grid[i] - m[i] * (grid[i + 1] - grid[i]) / (m[i + 1] - m[i]))
    return float("nan")


def split():
    C = E2.corpus(); x = np.log(E2.WIDTHS); out = {}
    for label, keep in (("low-hub", lambda A: A.sum(1).max() / A.sum(1).mean() < 3), ("hub", lambda A: A.sum(1).max() / A.sum(1).mean() >= 3)):
        names = [n for n, (f, A, b) in C.items() if not b and keep(A)]
        D = []; nsc = []
        for F in E2.WIDTHS:
            ss = []
            for n in names:
                Y = np.load(os.path.join(E2.OUT, f"{n}_F{F}.npz"))["fields"]; m = Y.mean(0); ss.append(E2.cross(m))
                nsc.append(int((np.diff(np.sign(m)) != 0).sum()))
            ss = np.array(ss); D.append((np.nanmean(ss) * math.sqrt(3 / F), np.nanstd(ss, ddof=1), int(np.isnan(ss).sum())))
        D = np.array(D); sl = np.polyfit(x, np.log(D[:, 0]), 1)[0]; sl_sd = np.polyfit(x, np.log(D[:, 1]), 1)[0]
        out[label] = dict(n=len(names), Delta=D[:, 0].tolist(), sd_s=D[:, 1].tolist(), missing=D[:, 2].tolist(), slope=sl, slope_sd=sl_sd,
                          multi_sign_change_frac=float(np.mean(np.array(nsc) > 1)))
        print(f"{label:8s} ({len(names)} graphs): Delta_x", " ".join(f"{v:.3f}" for v in D[:, 0]), f"slope {sl:+.3f};",
              "SD(s_x)", " ".join(f"{v:.2f}" for v in D[:, 1]), f"slope {sl_sd:+.3f}; no crossing", D[:, 2].astype(int).tolist(),
              f"; pooled fields with >1 sign change {out[label]['multi_sign_change_frac']:.2f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "theory_out", "e2_posthoc_split.json"), "w"), indent=1)


_C = {}


def _field(a):
    name, F, L, k = a
    import ed_reimpl as E
    if not _C:
        _C.update(E2.corpus())
    E.LBURN = L // 4
    gs = [E.glin(F) * math.exp(s * math.sqrt(3 / F)) for s in S2]
    return name, F, L, k, (E.chi_graph((_C[name][1], gs, F, L, 0.0, "tanh", 90000 + k)) * 2 * F).tolist()


def depth(procs, Ls=(400, 1600), Fs=(32, 64, 128, 256)):
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True)
    cells = [(n, F, L) for L in sorted(Ls, reverse=True) for F in sorted(Fs, reverse=True) for n in ("ba2-n256", "plc-n256", "er6-n256")]
    tasks = [(n, F, L, k) for n, F, L in cells if not os.path.exists(os.path.join(OUT, f"{n}_F{F}_L{L}.npz")) for k in range(32)]
    got = {}
    with get_context("fork").Pool(procs) as P:
        for n, F, L, k, y in P.imap_unordered(_field, tasks, chunksize=1):
            got.setdefault((n, F, L), {})[k] = y
            if len(got[(n, F, L)]) == 32:
                np.savez(os.path.join(OUT, f"{n}_F{F}_L{L}.npz"), fields=np.array([got[(n, F, L)][j] for j in range(32)]))
                del got[(n, F, L)]
    rng = np.random.default_rng(0); res = []
    print("graph       L     " + "  ".join(f"F={F:<14d}" for F in Fs) + " (Delta_x = s_x sqrt(3/F), 95% CI)")
    for n in ("ba2-n256", "plc-n256", "er6-n256"):
        for L in Ls:
            row = []
            for F in Fs:
                Y = np.load(os.path.join(OUT, f"{n}_F{F}_L{L}.npz"))["fields"]; f = math.sqrt(3 / F)
                b = np.array([cross(Y[rng.integers(0, 32, 32)].mean(0), S2) for _ in range(1000)]) * f
                row.append((cross(Y.mean(0), S2) * f, *np.nanpercentile(b, [2.5, 97.5])))
            res.append(dict(graph=n, L=L, cells=row))
            print(f"{n:10s} {L:5d}  " + "  ".join(f"{d:.3f}[{lo:.2f},{hi:.2f}]" for d, lo, hi in row), flush=True)
    json.dump(res, open(os.path.join(ROOT, "theory_out", f"e2_posthoc_depth{'_L' + str(max(Ls)) if max(Ls) > 1600 else ''}.json"), "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 64
    {"split": split, "depth": lambda: depth(procs), "depth6400": lambda: depth(procs, Ls=(400, 1600, 6400), Fs=(128, 256))}[mode]()
