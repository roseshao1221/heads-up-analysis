"""Supplementary Fig. S1: head-pitch coherence pipeline for the recording closest to
the median broad-range coherence (current clock-aligned analysis).

Usage: python 08_pipeline_figure.py DATA_DIR CELLS_CSV OUT_PNG
Panels A-B show a 60-s excerpt from the middle of the recording; panel C is the
time-averaged profile of the whole recording, whose 0.3-2.0 Hz mean equals the
cell's broad-range value in cells.csv.
"""
import sys
import numpy as np
import pandas as pd
import pycwt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import common as c

data_dir, cells_csv, out = sys.argv[1:4]
cells = pd.read_csv(cells_csv)
med = cells.coh_broad.median()
row = cells.iloc[(cells.coh_broad - med).abs().argsort().iloc[0]]
key = (row.dyad, row.condition, row.topic)
inv = c.inventory(data_dir)
a, b = inv[key]["frames"]
x, y = c.clock_align(a, b)
fs = c.FS
check = c.wavelet_coherence(x, y)["broad"]
xs, ys = c._prepare(x, y)
w, _, coi, freqs, _ = pycwt.wct(xs, ys, 1.0 / fs, dj=c.DJ, sig=False, normalize=True)
valid = (1.0 / freqs)[:, None] < coi[None, :]
wm = np.where(valid, w, np.nan)
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    prof = np.nanmean(wm, axis=1)
band = (freqs >= 0.3) & (freqs <= 2.0)
broad = float(np.nanmean(w[band][valid[band]]))
print(f"cell {key}: median {med:.4f}, cells.csv {row.coh_broad:.4f}, recomputed {check:.4f} / {broad:.4f}")

n = len(xs); t = np.arange(n) / fs
mid = n // 2; half = int(30 * fs)
sl = slice(max(0, mid - half), min(n, mid + half))
te = t[sl] - t[sl][0]

TEAL, ORANGE = "#00868B", "#D9732B"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(11.05, 3.68), gridspec_kw={"width_ratios": [1, 1.05, 1]})
ax[0].plot(te, xs[sl], color=TEAL, lw=1.1, label="Partner 1")
ax[0].plot(te, ys[sl], color=ORANGE, lw=1.1, label="Partner 2")
ax[0].set(xlabel="Time (s)", ylabel="Pitch (z score)")
ax[0].legend(frameon=False, loc="upper right", fontsize=9)
im = ax[1].pcolormesh(te, freqs, wm[:, sl], cmap="viridis", vmin=0, vmax=1, shading="auto")
ax[1].set_yscale("log"); ax[1].set_ylim(0.2, 3)
ax[1].set_yticks([0.2, 0.3, 0.6, 1.2, 2, 3]); ax[1].set_yticklabels([".2", ".3", ".6", "1.2", "2", "3"])
ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax[1].set(xlabel="Time (s)", ylabel="Frequency (Hz)")
cb = fig.colorbar(im, ax=ax[1], pad=0.02); cb.set_label("Coherence")
ax[2].axvspan(0.3, 2.0, color=TEAL, alpha=0.12, label="Main: 0.3–2.0 Hz")
ax[2].axvspan(0.6, 1.2, color="#A0845C", alpha=0.25, label="Post hoc: 0.6–1.2 Hz")
ax[2].plot(freqs, prof, color="#3C4043", lw=1.5)
ax[2].axhline(broad, color=TEAL, ls="--", lw=1.2, label=f"Broad mean = {broad:.3f}")
ax[2].set_xscale("log"); ax[2].set_xlim(0.2, 3); ax[2].set_ylim(0, 1)
ax[2].set_xticks([0.2, 0.3, 0.6, 1.2, 2, 3]); ax[2].set_xticklabels([".2", ".3", ".6", "1.2", "2", "3"])
ax[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax[2].set(xlabel="Frequency (Hz)", ylabel="Mean coherence")
ax[2].legend(frameon=True, fontsize=8, loc="upper left")
for a_, (L, T) in zip(ax, [("A", "Paired head-pitch signals"), ("B", "Wavelet coherence"), ("C", "Time-averaged profile")]):
    a_.set_title(T, fontweight="bold", fontsize=11)
    a_.text(-0.12, 1.06, L, transform=a_.transAxes, fontweight="bold", fontsize=13)
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved", out)
