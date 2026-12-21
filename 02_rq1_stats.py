"""Step 2: visibility contrast, nonpartner tests, movement and estimator checks (Sec. 4.1).

Usage:
    python 02_rq1_stats.py OUT_DIR
Reads the files written by 01_coherence.py and prints the statistics reported in
Sec. 4.1. Uses only dyads with intact recordings in both conditions.
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats


def paired(w, a="PAV", b="PANV"):
    d = w[a] - w[b]
    t = stats.ttest_rel(w[a], w[b])
    return f"PAV {w[a].mean():.4f}, PANV {w[b].mean():.4f}, diff {d.mean():+.4f}, d_z {d.mean() / d.std(ddof=1):.2f}, p {t.pvalue:.3f}"


def sign_flip(x):
    """Exact one-sided sign-flip permutation test of mean(x) > 0 over all 2^n sign patterns."""
    x = np.asarray(x)
    signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
    null = (signs * x).mean(axis=1)
    return x.mean(), float((null >= x.mean() - 1e-15).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    a = ap.parse_args()
    cells = pd.read_csv(os.path.join(a.out_dir, "cells.csv"))
    wide = lambda df, v: df.pivot(index="dyad", columns="condition", values=v).dropna()

    w = wide(cells, "coh_broad")
    print(f"Paired dyads: {len(w)}")
    print("Broad 0.3-2.0 Hz:", paired(w))
    print("Post hoc 0.6-1.2 Hz:", paired(wide(cells, "coh_focal")))
    print("Welch, broad:", paired(wide(cells, "welch_broad")))
    print("Welch, post hoc:", paired(wide(cells, "welch_focal")))
    for fs in (10, 15):
        p = os.path.join(a.out_dir, f"cells_{fs}hz.csv")
        if os.path.exists(p):
            print(f"Broad at {fs} Hz:", paired(wide(pd.read_csv(p), "coh_broad")))

    # Nonpartner coherence and the partner-specific part of the visibility gain
    npw = wide(cells, "nonpartner_broad").loc[w.index]
    gain_np = npw.PAV - npw.PANV
    gain_real = w.PAV - w.PANV
    m, p = sign_flip(gain_np)
    print(f"\nNonpartner PAV-PANV gain {m:+.4f} (of real {gain_real.mean():+.4f}), one-sided sign-flip p {p:.3f}")
    m, p = sign_flip(gain_real - gain_np)
    print(f"Partner-specific part {m:+.4f}, one-sided sign-flip p {p:.3f}")

    # Movement: dyad means of the two partners, dyads with both conditions
    mv = pd.read_csv(os.path.join(a.out_dir, "movement.csv"))
    dy = mv.groupby(["dyad", "condition"]).mean(numeric_only=True).reset_index()
    print("\nMovement (median across dyads; dyads larger in PANV)")
    for v in ("sd_deg", "range_deg", "band_power"):
        x = wide(dy, v).loc[w.index]
        print(f"  {v:11s} PAV {x.PAV.median():.2f}  PANV {x.PANV.median():.2f}  "
              f"PANV larger in {(x.PANV > x.PAV).sum()} of {len(x)}")
    bp = wide(dy, "band_power").loc[w.index]
    d_move = np.log(bp.PAV) - np.log(bp.PANV)
    r, p = stats.pearsonr(gain_real, d_move)
    print(f"Coherence change vs change in log movement power: r = {r:.2f}, p = {p:.2f}")


if __name__ == "__main__":
    main()
