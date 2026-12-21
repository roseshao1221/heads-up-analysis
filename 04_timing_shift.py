"""Step 4: timing-shift sensitivity (Sec. 3.5).

Shifts partner 2 by -500 to +500 ms relative to partner 1 in every intact cell and
recomputes the PAV-PANV contrast. Positive shifts delay partner 2.

Usage:
    python 04_timing_shift.py DATA_DIR OUT_DIR
"""
import argparse
import os
from multiprocessing import Pool

import pandas as pd
from scipy import stats

import common as c

SHIFTS_MS = [-500, -250, -100, 0, 100, 250, 500]


def shift(a, b, ms):
    k = int(round(ms / 1000 * c.FS))
    return (a[: len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[: len(b) + k])


def _coh(args):
    return c.wavelet_coherence(*args)["broad"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cells = c.inventory(a.data_dir)
    keys = sorted(cells)
    aligned = {k: c.clock_align(*cells[k]["frames"]) for k in keys}
    jobs = [(k, ms) for k in keys for ms in SHIFTS_MS]
    with Pool(2) as pool:
        res = pool.map(_coh, [shift(*aligned[k], ms) for k, ms in jobs], chunksize=4)
    df = pd.DataFrame([{"dyad": k[0], "condition": k[1], "shift_ms": ms, "coh_broad": r}
                       for (k, ms), r in zip(jobs, res)])
    df.to_csv(os.path.join(a.out_dir, "timing_shift.csv"), index=False)
    for ms in SHIFTS_MS:
        w = df[df.shift_ms == ms].pivot(index="dyad", columns="condition", values="coh_broad").dropna()
        d = w.PAV - w.PANV
        print(f"shift {ms:+5d} ms: diff {d.mean():+.4f}, d_z {d.mean() / d.std(ddof=1):.2f}, "
              f"p {stats.ttest_rel(w.PAV, w.PANV).pvalue:.3f}")


if __name__ == "__main__":
    main()
