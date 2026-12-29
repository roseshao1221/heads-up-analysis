"""Step 3: real partners versus matched nonpartners, constrained permutation test (Fig. 4C).

Within each stratum (same condition, interaction language and conversation position), each dyad's
participant 1 is re-paired with participant 2 of another dyad, using 10,000 random
derangements with a fixed seed. Nonpartner coherence is averaged over both directions.
The one-sided p-value is the share of permutations whose mean coherence is at least
the real-partner mean.

Usage:
    python 03_surrogates.py DATA_DIR OUT_DIR [--permutations 10000]
"""
import argparse
import os

import numpy as np
import pandas as pd

import common as c

SEED = 20250820


def derangement(rng, n):
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--permutations", type=int, default=10_000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cells = c.inventory(a.data_dir)
    # Iterate dyads in sorted order, PAV before PANV: this fixes the order in which the
    # seeded random generator is used, so the published p-values reproduce exactly.
    order = sorted(cells, key=lambda k: (k[0], k[1] != "PAV"))
    aligned = {k: c.clock_align(*cells[k]["frames"]) for k in order}
    mats = {}
    for s, ks in c.strata(aligned).items():
        n = len(ks)
        m = np.full((n, n), np.nan)
        for i, k1 in enumerate(ks):
            m[i, i] = c.wavelet_coherence(*aligned[k1])["broad"]
            for j in range(i + 1, n):
                k2 = ks[j]
                fwd = c.wavelet_coherence(aligned[k1][0], aligned[k2][1])["broad"]
                rev = c.wavelet_coherence(aligned[k1][1], aligned[k2][0])["broad"]
                m[i, j] = m[j, i] = (fwd + rev) / 2
        mats[s] = m

    rng = np.random.default_rng(SEED)
    null = {cond: [] for cond in ("PAV", "PANV", "Pooled")}
    for _ in range(a.permutations):
        tot = {"PAV": [0.0, 0], "PANV": [0.0, 0]}
        for (cond, _, _), m in mats.items():
            p = derangement(rng, len(m))
            tot[cond][0] += m[np.arange(len(m)), p].sum()
            tot[cond][1] += len(m)
        for cond in ("PAV", "PANV"):
            null[cond].append(tot[cond][0] / tot[cond][1])
        null["Pooled"].append((tot["PAV"][0] + tot["PANV"][0]) / (tot["PAV"][1] + tot["PANV"][1]))

    rows = []
    for cond in ("PAV", "PANV", "Pooled"):
        real = np.concatenate([np.diag(m) for (cd, _, _), m in mats.items() if cond in (cd, "Pooled")])
        obs, nv = real.mean(), np.array(null[cond])
        lo, hi = np.quantile(nv, [0.025, 0.975])
        rows.append({"condition": cond, "n_cells": len(real), "real_mean": obs, "nonpartner_mean": nv.mean(),
                     "nonpartner_95_low": lo, "nonpartner_95_high": hi,
                     "p_one_sided": (1 + (nv >= obs).sum()) / (len(nv) + 1)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out_dir, "surrogates.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
