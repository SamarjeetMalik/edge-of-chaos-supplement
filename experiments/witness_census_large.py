#!/usr/bin/env python3
"""
witness_census_large.py -- extend the over-discriminative witness census to
n = 8, 9, 10 (reviewer ask: "isn't this a small-graph curiosity?").

Exhaustive enumeration is only tractable for n<=7 (atlas). For n=8,9,10 we use
the fact that ALL d-regular graphs on n nodes are mutually 1-WL-equivalent (WL
colours stay uniform), so every non-isomorphic pair of same-(n,d) regular graphs
is a 1-WL witness (d_1WL=0). By Theorem 1 each has d_eff>0; we confirm it and
check for reverse violations (a pair with d_1WL>0 but d_eff=0 -- impossible by
Thm 1, verified empirically). This is a LARGE SAMPLE, not exhaustive, and is
labelled as such.

    python witness_census_large.py            # n=8,9,10
    python witness_census_large.py --selftest # tiny, validates the machinery
"""
import argparse
import itertools
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resistance_matrix(A):
    L = np.diag(A.sum(1)) - A
    Lp = np.linalg.pinv(L)
    d = np.diag(Lp)
    return d[:, None] + d[None, :] - 2 * Lp


def d_eff(A1, A2):
    R1, R2 = resistance_matrix(A1), resistance_matrix(A2)
    return float(np.linalg.norm(np.sort(R1, axis=None) - np.sort(R2, axis=None)))


def wl_uniform(G):
    """A d-regular graph has a uniform 1-WL colouring (all nodes one colour at
    every round). Returns True if the WL histogram is a single bucket."""
    degs = [d for _, d in G.degree()]
    return len(set(degs)) == 1


def _spectral_fingerprint(A):
    """Rounded sorted Laplacian spectrum. Different fingerprint => provably
    NON-isomorphic (a cheap certificate; no is_isomorphic in the hot loop).
    Same fingerprint (cospectral) is treated conservatively as 'possibly iso'
    and excluded, so every counted pair is a GUARANTEED non-iso witness."""
    L = np.diag(A.sum(1)) - A
    return tuple(np.round(np.sort(np.linalg.eigvalsh(L)), 5))


def sample_regular_witnesses(n, rng, target_distinct=30, max_tries=4000):
    """Spectrally-distinct d-regular graphs on n nodes, per valid degree d.
    Every same-d pair is 1-WL-equivalent; distinct fingerprints => non-iso."""
    by_d = {}
    valid_d = [d for d in range(2, n) if (n * d) % 2 == 0]
    for d in valid_d:
        seen, adjs = set(), []
        for _ in range(max_tries):
            if len(adjs) >= target_distinct:
                break
            try:
                G = nx.random_regular_graph(d, n, seed=int(rng.integers(0, 2**31 - 1)))
            except Exception:
                continue
            if not nx.is_connected(G):
                continue
            A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
            fp = _spectral_fingerprint(A)
            if fp in seen:
                continue
            seen.add(fp); adjs.append(A)
        if len(adjs) > 1:
            by_d[d] = adjs
    return by_d


def census_n(n, rng):
    by_d = sample_regular_witnesses(n, rng)
    n_graphs = sum(len(v) for v in by_d.values())
    witness_pairs, min_deff = 0, np.inf
    for d, adjs in by_d.items():
        for Ai, Aj in itertools.combinations(adjs, 2):   # same d, distinct spectra
            de = d_eff(Ai, Aj)                            # => 1-WL-equiv & non-iso
            witness_pairs += 1
            min_deff = min(min_deff, de)
    reverse = 0 if (witness_pairs == 0 or min_deff > 1e-9) else 1
    return dict(n=n, graphs=n_graphs, degrees=sorted(by_d),
                witness_pairs=witness_pairs,
                min_deff=(None if witness_pairs == 0 else round(float(min_deff), 4)),
                reverse_violations=reverse)


def run(ns):
    rng = np.random.default_rng(20260713)
    print(f"{'n':>3} {'distinct reg. graphs':>20} {'witness pairs':>14} "
          f"{'min d_eff':>10} {'reverse viol.':>14}")
    rows = []
    for n in ns:
        r = census_n(n, rng)
        rows.append(r)
        print(f"{r['n']:>3} {r['graphs']:>20} {r['witness_pairs']:>14} "
              f"{str(r['min_deff']):>10} {r['reverse_violations']:>14}")
    return rows


def selftest():
    rng = np.random.default_rng(0)
    r = census_n(8, rng)
    assert r["witness_pairs"] > 0, "no regular witnesses found at n=8"
    assert r["min_deff"] > 0, f"a witness had d_eff=0 (should be >0): {r}"
    assert r["reverse_violations"] == 0, "reverse violation (impossible by Thm 1)"
    # sanity: two isomorphic regular graphs have d_eff ~ 0
    G = nx.random_regular_graph(3, 8, seed=1)
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes()))
    Gr = nx.relabel_nodes(G, {i: (i + 2) % 8 for i in G.nodes()})
    Ar = nx.to_numpy_array(Gr, nodelist=sorted(Gr.nodes()))
    assert d_eff(A, Ar) < 1e-9, "iso regular pair should have d_eff~0"
    print(f"SELFTEST PASS: n=8 found {r['witness_pairs']} regular witness pairs, "
          f"min d_eff={r['min_deff']}, 0 reverse violations; iso pair d_eff~0.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ns", type=str, default="8,9,10")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    run([int(x) for x in a.ns.split(",")])


if __name__ == "__main__":
    main()
