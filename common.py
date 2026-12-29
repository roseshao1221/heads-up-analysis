"""Shared functions for the Heads Up head-pitch analyses.

Every script imports this module, so the loading, alignment and coherence steps
are identical across analyses.

Recording files
---------------
One CSV per participant and conversation, named
    {ENG|JPN}{dyad number}_P{participant}_{ftf|btb}_{topic1|topic2}_headnod.csv
for example ENG3_P1_ftf_topic2_headnod.csv. In the file names, "ftf" is the
Partner-Avatar-Visible condition (PAV) and "btb" the Partner-Avatar-Not-Visible
condition (PANV). "topic1"/"topic2" mark the dyad's first and second conversation
(conversation position), not the prompt; the two prompts were counterbalanced. Required columns:
    epoch_ms         headset system time of each sample (ms)
    time_rel_sec     time since the start of the recording (s)
    rot_x_unwrapped  unwrapped head pitch (degrees)
Files whose name contains "RECOVERED" are never used.
"""
from __future__ import annotations

import glob
import os
import re
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pycwt
from scipy import signal

FS = 20.0                      # common interpolation grid (Hz); the paper also checks 10 and 15 Hz
DJ = 1.0 / 16.0                # wavelet scale resolution
BANDS = {"broad": (0.3, 2.0),  # main exploratory range
         "focal": (0.6, 1.2)}  # post hoc range
WELCH_NPERSEG_S = 10.0         # Welch segment length (s) for the alternative estimator
MIN_SPAN_S = 1.0               # a recording must span at least 1 s of timestamps
MIN_OVERLAP_S = 30.0           # partners' recordings must overlap by at least 30 s
CONDITION = {"ftf": "PAV", "btb": "PANV"}
# pycwt divides by zero power at the edges of the spectrum; those values fall outside the
# cone of influence or the analysed bands and are excluded below.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="pycwt")
NAME = re.compile(r"(ENG|JPN)(\d+)_(P\d+)_(ftf|btb)_(topic\d)_headnod\.csv$")


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["epoch_ms", "time_rel_sec", "rot_x_unwrapped"]).dropna()


def inventory(data_dir: str):
    """Return the intact dyad-condition cells.

    A cell is kept only if both partners' regular files exist, each spans at least
    MIN_SPAN_S of timestamps, and the two overlap by at least MIN_OVERLAP_S. The rule
    uses timestamps only and never reads coherence.
    Returns {(dyad, condition, topic): {"participants": [...], "frames": [df, df]}}.
    """
    found = {}
    for path in glob.glob(os.path.join(data_dir, "**", "*_headnod.csv"), recursive=True):
        m = NAME.search(os.path.basename(path))
        if not m or "RECOVERED" in path:
            continue
        key = (m[1] + m[2], CONDITION[m[4]], m[5])
        found.setdefault(key, []).append((m[3], path))
    cells = {}
    for key, files in sorted(found.items()):
        if len(files) != 2:
            continue
        files.sort()
        frames = [load(p) for _, p in files]
        if any(f.time_rel_sec.max() - f.time_rel_sec.min() < MIN_SPAN_S for f in frames):
            continue
        overlap = (min(f.epoch_ms.max() for f in frames) - max(f.epoch_ms.min() for f in frames)) / 1000
        if overlap < MIN_OVERLAP_S:
            continue
        cells[key] = {"participants": [p for p, _ in files], "frames": frames}
    return cells


def clock_align(a: pd.DataFrame, b: pd.DataFrame, fs: float = FS):
    """Interpolate both partners' pitch onto one grid over their shared clock interval."""
    lo = max(a.epoch_ms.min(), b.epoch_ms.min())
    hi = min(a.epoch_ms.max(), b.epoch_ms.max())
    grid = np.arange(lo, hi, 1000.0 / fs)
    return np.interp(grid, a.epoch_ms, a.rot_x_unwrapped), np.interp(grid, b.epoch_ms, b.rot_x_unwrapped)


def own_signal(f: pd.DataFrame, fs: float = FS) -> np.ndarray:
    """One participant's whole recording on a uniform grid (used for movement measures)."""
    grid = np.arange(f.epoch_ms.min(), f.epoch_ms.max(), 1000.0 / fs)
    return np.interp(grid, f.epoch_ms, f.rot_x_unwrapped)


def _prepare(x, y):
    n = min(len(x), len(y))
    x, y = signal.detrend(np.asarray(x[:n], float)), signal.detrend(np.asarray(y[:n], float))
    return (x - x.mean()) / (x.std() + 1e-12), (y - y.mean()) / (y.std() + 1e-12)


def wavelet_coherence(x, y, fs: float = FS) -> dict:
    """Mean Morlet wavelet coherence in each band, cone of influence excluded."""
    x, y = _prepare(x, y)
    w, _, coi, freqs, _ = pycwt.wct(x, y, 1.0 / fs, dj=DJ, sig=False, normalize=True)
    periods = 1.0 / freqs
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs <= hi)
        out[name] = float(np.nanmean(w[m][periods[m, None] < coi[None, :]]))
    return out


def wavelet_profile(x, y, fs: float = FS) -> pd.DataFrame:
    """Time-averaged coherence at each wavelet frequency (for the frequency-profile figure)."""
    x, y = _prepare(x, y)
    w, _, coi, freqs, _ = pycwt.wct(x, y, 1.0 / fs, dj=DJ, sig=False, normalize=True)
    valid = (1.0 / freqs)[:, None] < coi[None, :]
    with warnings.catch_warnings():  # the lowest frequencies lie wholly outside the cone
        warnings.simplefilter("ignore", RuntimeWarning)
        coh = np.nanmean(np.where(valid, w, np.nan), axis=1)
    return pd.DataFrame({"freq": freqs, "coh": coh})


def welch_coherence(x, y, fs: float = FS) -> dict:
    """Alternative estimator: Welch magnitude-squared coherence (10-s segments)."""
    n = min(len(x), len(y))
    x, y = signal.detrend(np.asarray(x[:n], float)), signal.detrend(np.asarray(y[:n], float))
    f, c = signal.coherence(x, y, fs=fs, nperseg=min(n, int(WELCH_NPERSEG_S * fs)))
    return {name: float(c[(f >= lo) & (f <= hi)].mean()) for name, (lo, hi) in BANDS.items()}


def movement(x, fs: float = FS) -> dict:
    """Head-pitch movement of one participant: SD, range, and Welch power in 0.3-2.0 Hz."""
    x = signal.detrend(x)
    f, p = signal.welch(x, fs=fs, nperseg=min(len(x), 512))
    band = (f >= 0.3) & (f <= 2.0)
    return {"sd_deg": float(np.std(x)), "range_deg": float(np.ptp(x)),
            "band_power": float(np.trapezoid(p[band], f[band]))}


def strata(keys):
    """Group cells by condition, interaction language and conversation position (nonpartner matching)."""
    out = {}
    for k in keys:
        out.setdefault((k[1], k[0][:3], k[2]), []).append(k)
    return out


def nonpartner_jobs(aligned: dict):
    """All matched nonpartner pairings: participant 1 of one dyad with participant 2 of
    another in the same stratum, in both directions. Each nonpartner pair is truncated to
    the shorter recording, because the recordings come from different sessions."""
    jobs, tags = [], []
    for ks in strata(aligned).values():
        for k1, k2 in combinations(ks, 2):
            jobs += [(aligned[k1][0], aligned[k2][1]), (aligned[k1][1], aligned[k2][0])]
            tags += [(k1, k2), (k1, k2)]
    return jobs, tags
