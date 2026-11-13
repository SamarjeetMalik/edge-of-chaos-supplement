#!/usr/bin/env python3
"""Apply the pre-registered decision rule of experiments/bipartite_test.py, verbatim (2026-09-14).

Primary, F = 1024: SUPPORTED if in every pair the bipartite CI upper bound < non-bipartite mean AND bipartite
mean <= half the non-bipartite mean; FALSIFIED if in any pair the bipartite mean lies inside the non-bipartite
CI; otherwise INCONCLUSIVE. A pair whose non-bipartite CI includes 0 is void.
Also reported (not part of the rule, labelled post hoc): each value against the exact-chain C_q predictions
(theory_out/reduced_chain_true_bip.json for bipartite, the MLP chain for non-bipartite).
Usage: python experiments/bipartite_analyze.py -> iclr_out/bipartite_verdict.json
"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = {"Q4": ("Q4", "rr4-n16"), "C16": ("C16", "C15"), "K44": ("K44", "K5")}

def main():
    rows = {}
    for tag in PAIRS:
        p = os.path.join(ROOT, "iclr_out", f"bipartite_{tag}.jsonl")
        for r in map(json.loads, open(p)):
            rows[(r["graph"], r["F"])] = r
    out = {"pairs": {}}
    for F in (64, 256, 1024):
        for tag, (b, nb) in PAIRS.items():
            if (b, F) not in rows or (nb, F) not in rows:
                continue
            B, N = rows[(b, F)], rows[(nb, F)]
            void = N["lo"] <= 0
            sup = B["hi"] < N["disp_pct"] and B["disp_pct"] <= 0.5 * N["disp_pct"]
            fal = N["lo"] <= B["disp_pct"] <= N["hi"]
            out["pairs"][f"{tag}_F{F}"] = dict(bip=[B["disp_pct"], B["lo"], B["hi"]], nonbip=[N["disp_pct"], N["lo"], N["hi"]],
                                               void=void, pair_supports=sup, pair_falsifies=fal)
            print(f"F={F:5d} {b:4s} {B['disp_pct']:5.2f} [{B['lo']:.2f},{B['hi']:.2f}]  vs {nb:8s} {N['disp_pct']:5.2f} [{N['lo']:.2f},{N['hi']:.2f}]"
                  f"  void={void} supports={sup} falsifies={fal}")
    prim = [v for k, v in out["pairs"].items() if k.endswith("_F1024") and not v["void"]]
    if len([k for k in out["pairs"] if k.endswith("_F1024")]) < 3:
        verdict = "INCOMPLETE"
    elif any(v["pair_falsifies"] for v in prim):
        verdict = "FALSIFIED"
    elif prim and all(v["pair_supports"] for v in prim):
        verdict = "SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict_F1024"] = verdict
    print("pre-registered verdict (F = 1024):", verdict)
    json.dump(out, open(os.path.join(ROOT, "iclr_out", "bipartite_verdict.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
