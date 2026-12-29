"""Step 1: coherence, nonpartner coherence and movement for every intact cell.

Usage:
    python 01_coherence.py DATA_DIR OUT_DIR [--fs 20]

Writes to OUT_DIR:
    cells.csv          one row per dyad x condition: real-partner wavelet coherence
                       (broad, focal), Welch coherence, and mean coherence with all
                       matched nonpartners (same condition, language and conversation position)
    movement.csv       one row per participant x condition: pitch SD, range, band power
    profiles.csv       time-averaged coherence at each frequency (for Fig. 4B; 20 Hz only)
Run with --fs 10 and --fs 15 for the interpolation-rate check (Sec. 4.1).
"""
import argparse
import os
from multiprocessing import Pool

import pandas as pd

import common as c


def _coh(args):
    x, y, fs = args
    return c.wavelet_coherence(x, y, fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--fs", type=float, default=c.FS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "" if a.fs == c.FS else f"_{a.fs:g}hz"

    cells = c.inventory(a.data_dir)
    keys = sorted(cells)
    print(f"intact cells: {len(keys)}")
    aligned = {k: c.clock_align(*cells[k]["frames"], fs=a.fs) for k in keys}

    np_jobs, np_tags = c.nonpartner_jobs(aligned)
    jobs = [(*aligned[k], a.fs) for k in keys] + [(x, y, a.fs) for x, y in np_jobs]
    with Pool(a.workers) as pool:
        res = pool.map(_coh, jobs, chunksize=4)
    real, nonp = res[:len(keys)], res[len(keys):]

    rows = []
    for k, r in zip(keys, real):
        mine = [v for (k1, k2), v in zip(np_tags, nonp) if k in (k1, k2)]
        w = c.welch_coherence(*aligned[k], fs=a.fs)
        rows.append({"dyad": k[0], "language": "EN" if k[0].startswith("ENG") else "JP",
                     "condition": k[1], "topic": k[2],
                     "coh_broad": r["broad"], "coh_focal": r["focal"],
                     "welch_broad": w["broad"], "welch_focal": w["focal"],
                     "nonpartner_broad": sum(v["broad"] for v in mine) / len(mine),
                     "nonpartner_focal": sum(v["focal"] for v in mine) / len(mine),
                     "n_nonpartner_pairs": len(mine)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f"cells{tag}.csv"), index=False)

    if tag:
        return
    mv = []
    for k in keys:
        for p, f in zip(cells[k]["participants"], cells[k]["frames"]):
            mv.append({"dyad": k[0], "condition": k[1], "participant": p, **c.movement(c.own_signal(f))})
    pd.DataFrame(mv).to_csv(os.path.join(a.out_dir, "movement.csv"), index=False)

    prof = []
    for k in keys:
        p = c.wavelet_profile(*aligned[k])
        prof.append(p.assign(dyad=k[0], condition=k[1]))
    pd.concat(prof).to_csv(os.path.join(a.out_dir, "profiles.csv"), index=False)
    print("done")


if __name__ == "__main__":
    main()
