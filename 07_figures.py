"""Step 7: results figure (Fig. 4, panels A-C) and the language figure (Supplementary Fig. S2).

Usage:
    python 07_figures.py OUT_DIR
Needs cells.csv and profiles.csv (01_coherence.py) and surrogates.csv (03_surrogates.py).
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#444", "axes.linewidth": 0.8,
                     "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222"})
PAV, PANV, GREY, INK = "#00808a", "#d9762b", "#8a8f98", "#222222"


def ci(x):
    x = np.asarray(x)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def title(ax, letter, text):
    ax.set_title(text, loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)
    ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")


def fmt_p(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    a = ap.parse_args()
    cells = pd.read_csv(os.path.join(a.out_dir, "cells.csv"))
    prof = pd.read_csv(os.path.join(a.out_dir, "profiles.csv"))
    sur = pd.read_csv(os.path.join(a.out_dir, "surrogates.csv")).set_index("condition")
    w = cells.pivot(index="dyad", columns="condition", values="coh_broad").dropna()

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.42))
    for ax in axs:
        ax.set_box_aspect(1)

    ax = axs[0]  # A: paired visibility contrast
    for _, r in w.iterrows():
        ax.plot([0, 1], [r.PAV, r.PANV], color="#c3c7cd", lw=0.8, zorder=1)
    ax.scatter(np.zeros(len(w)), w.PAV, s=16, color=PAV, edgecolor="white", lw=0.6, zorder=2)
    ax.scatter(np.ones(len(w)), w.PANV, s=16, color=PANV, marker="s", edgecolor="white", lw=0.6, zorder=2)
    for x, col in ((0, "PAV"), (1, "PANV")):
        m, lo, hi = ci(w[col])
        ax.errorbar(x + (-.18 if x == 0 else .18), m, yerr=[[m - lo], [hi - m]], fmt="D", color=INK,
                    ms=5, capsize=2.5, lw=1)
    ax.set_xticks([0, 1], ["PAV", "PANV"])
    ax.set_xlim(-.4, 1.4)
    ax.set_ylim(0.165, 0.262)
    ax.set_ylabel("Mean coherence (0.3–2.0 Hz)")
    title(ax, "A", "Partner visibility")

    ax = axs[1]  # B: frequency profile, dyads with both conditions
    for col, colour, ls in (("PAV", PAV, "-"), ("PANV", PANV, "--")):
        s = prof[(prof.condition == col) & prof.dyad.isin(w.index)].pivot_table(
            index="freq", columns="dyad", values="coh").sort_index()
        s = s[(s.index >= 0.25) & (s.index <= 2.1)]
        m = s.mean(axis=1)
        h = stats.t.ppf(.975, s.shape[1] - 1) * s.std(axis=1, ddof=1) / np.sqrt(s.shape[1])
        ax.fill_between(s.index, m - h, m + h, color=colour, alpha=0.13, lw=0)
        ax.plot(s.index, m, color=colour, lw=1.8, ls=ls, label=col)
    ax.axvspan(0.6, 1.2, color="#e9e2d6", zorder=0)
    ax.text(0.85, 0.992, "post hoc\n0.6–1.2 Hz", transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=6.5, color="#6b5d45")
    ax.set_xscale("log")
    ax.set_xticks([.3, .6, 1.2, 2.0], [".3", ".6", "1.2", "2"])
    ax.minorticks_off()
    ax.set_xlim(.3, 2.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Time-averaged coherence")
    ax.legend(frameon=False, loc="lower left", fontsize=7, handlelength=2.2)
    title(ax, "B", "Frequency profile")

    ax = axs[2]  # C: real partners versus matched nonpartners
    for i, (cond, colour) in enumerate((("PAV", PAV), ("PANV", PANV), ("Pooled", GREY))):
        r = sur.loc[cond]
        ax.plot([i, i], [r.nonpartner_95_low, r.nonpartner_95_high], color="#d5d8dd", lw=7,
                solid_capstyle="butt", zorder=1)
        ax.scatter(i, r.nonpartner_mean, s=26, facecolor="white", edgecolor=GREY, lw=1.3, zorder=2)
        ax.scatter(i, r.real_mean, s=34, marker="D", color=colour, edgecolor="white", lw=0.6, zorder=3)
        ax.text(i, max(r.real_mean, r.nonpartner_95_high) + 0.0012, fmt_p(r.p_one_sided), ha="center",
                va="bottom", fontsize=6.8, color="#333")
        ax.text(i, -0.17, f"n = {int(r.n_cells)}", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=6.5, color="#555")
    ax.set_xticks(range(3), ["PAV", "PANV", "Pooled"])
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(0.197, 0.231)
    ax.set_ylabel("Mean coherence (0.3–2.0 Hz)")
    ax.legend(handles=[Line2D([], [], marker="D", ls="", color=INK, ms=5, label="Real partners"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, ms=5,
                              label="Nonpartners (95% int.)")],
              frameon=False, fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, 1.03), handletextpad=0.3)
    title(ax, "C", "Real vs. nonpartners")
    fig.savefig(os.path.join(a.out_dir, "fig4_results.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(a.out_dir, "fig4_results.pdf"), bbox_inches="tight")

    # Supplementary Fig. S2: coherence by interaction language and condition
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    rng = np.random.default_rng(1)
    for gi, (lang, name) in enumerate((("EN", "English-language"), ("JP", "Japanese-language"))):
        for ci_, (cond, colour, mk) in enumerate((("PAV", PAV, "o"), ("PANV", PANV, "s"))):
            x0 = gi * 2.6 + ci_
            v = cells[(cells.language == lang) & (cells.condition == cond)].coh_broad
            ax.scatter(x0 + rng.uniform(-.12, .12, len(v)), v, s=14, color=colour, marker=mk,
                       edgecolor="white", lw=.5, alpha=.9)
            m, lo, hi = ci(v)
            ax.errorbar(x0 + .3, m, yerr=[[m - lo], [hi - m]], fmt="D", color=INK, ms=4.5, capsize=2.5, lw=1)
            ax.text(x0, 0.163, f"n = {len(v)}", ha="center", fontsize=6.5, color="#555")
        ax.text(gi * 2.6 + .5, 0.266, name, ha="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.set_xticks([0, 1, 2.6, 3.6], ["PAV", "PANV", "PAV", "PANV"])
    ax.set_ylim(0.158, 0.27)
    ax.set_xlim(-.5, 4.2)
    ax.set_ylabel("Mean coherence (0.3–2.0 Hz)")
    fig.savefig(os.path.join(a.out_dir, "figS2_language.png"), dpi=300, bbox_inches="tight")
    print("figures written")


if __name__ == "__main__":
    main()
