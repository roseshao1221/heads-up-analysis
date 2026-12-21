"""Step 5: questionnaire scores, Table 1 contrasts, reliability, retained vs excluded dyads.

Usage:
    python 05_questionnaires.py WORKBOOK.xlsx PARTICIPANT_DYADS.csv DYAD_INFO.csv OUT_DIR

WORKBOOK.xlsx      item-level responses, one row per participant (online form export).
                   Column 1: participant number; column 13: language proficiency;
                   column 14: partner familiarity. The items of conversation 1 start at
                   column 15 and those of conversation 2 at column 45 (0-based), in the
                   order given by OFFSETS below.
PARTICIPANT_DYADS  columns: participant, dyad
DYAD_INFO          columns: dyad, language (EN/JP), order (PAV_first/PANV_first)
OUT_DIR            the folder used by 01_coherence.py (cells.csv decides which dyads
                   have usable head-motion recordings in both conditions)

Scoring. Connection Index: the eight CDCS items (Shared Reality and Participant
Interest subscales), 1-7, items 7 and 8 reverse-keyed (8 - x). Co-presence (SubPresence,
3 items) and Liking (4 items) use 0-6 scales; reverse-keyed items are rescored 6 - x.
IPQ items are 1-7; item 9 is reverse-keyed. All contrasts are computed on dyad means
(the average of both partners) and Holm-corrected across the eight measures.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

FIRST, SECOND, WIDTH = 15, 45, 29
IPQ = {i: 18 + i for i in range(1, 11)}                      # IPQ item i -> offset in a block
MEASURES = {                                                  # measure -> item offsets
    "Shared Reality": [0, 1, 2, 3],
    "Connection Index": [0, 1, 2, 3, 4, 5, 6, 7],
    "Participant Interest": [4, 5, 6, 7],
    "General Presence": [IPQ[1]],
    "Spatial Presence": [IPQ[2], IPQ[5], IPQ[6]],
    "Involvement": [IPQ[7], IPQ[8], IPQ[9], IPQ[10]],
    "SubPresence (co-presence)": [11, 12, 13],
    "Liking": [14, 15, 16, 17],
}
REVERSE = {6: 8, 7: 8, 11: 6, 17: 6, IPQ[9]: 8}               # offset -> (max + min) of its scale


def score_block(raw: pd.Series) -> pd.Series:
    x = raw.astype(float).copy()
    for off, s in REVERSE.items():
        x[off] = s - x[off]
    return x


def cronbach_alpha(items: pd.DataFrame) -> float:
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workbook")
    ap.add_argument("participant_dyads")
    ap.add_argument("dyad_info")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    q = pd.read_excel(a.workbook)
    pdy = pd.read_csv(a.participant_dyads).set_index("participant").dyad
    info = pd.read_csv(a.dyad_info).set_index("dyad")

    items, rows = [], []
    for i in range(len(q)):
        p = q.iloc[i, 1]
        if p not in pdy.index:
            continue
        d = pdy[p]
        first = "PAV" if info.order[d] == "PAV_first" else "PANV"
        for start, cond in ((FIRST, first), (SECOND, "PANV" if first == "PAV" else "PAV")):
            x = score_block(pd.Series(q.iloc[i, start:start + WIDTH].values, index=range(WIDTH)))
            items.append(x.rename((p, d, cond)))
            rows.append({"participant": p, "dyad": d, "condition": cond,
                         **{m: x[o].mean() for m, o in MEASURES.items()},
                         "familiarity": q.iloc[i, 14], "proficiency": q.iloc[i, 13]})
    part = pd.DataFrame(rows)
    item = pd.DataFrame(items)
    item.index = pd.MultiIndex.from_tuples(item.index, names=["participant", "dyad", "condition"])
    dyad = part.groupby(["dyad", "condition"]).mean(numeric_only=True).drop(columns="participant")
    dyad.to_csv(os.path.join(a.out_dir, "questionnaire_dyad_means.csv"))

    # Table 1: PAV - PANV on dyad means, Holm across the eight measures
    out = []
    for m in MEASURES:
        w = dyad[m].unstack().dropna()
        diff = w.PAV - w.PANV
        n, se = len(diff), diff.std(ddof=1) / np.sqrt(len(diff))
        t = stats.t.ppf(.975, n - 1)
        out.append({"measure": m, "n_dyads": n, "diff": diff.mean(), "ci_low": diff.mean() - t * se,
                    "ci_high": diff.mean() + t * se, "d_z": diff.mean() / diff.std(ddof=1),
                    "p": stats.ttest_rel(w.PAV, w.PANV).pvalue})
    t1 = pd.DataFrame(out)
    t1["p_holm"] = multipletests(t1.p, method="holm")[1]
    t1.to_csv(os.path.join(a.out_dir, "table1.csv"), index=False)
    print(t1.round(3).to_string(index=False))

    # Reliability: Cronbach's alpha by language group and condition
    rel = []
    lang = item.index.get_level_values("dyad").map(info.language)
    for m, offs in MEASURES.items():
        if len(offs) < 2:
            continue
        for g in ("EN", "JP"):
            for cond in ("PAV", "PANV"):
                sel = (lang == g) & (item.index.get_level_values("condition") == cond)
                rel.append({"measure": m, "language": g, "condition": cond, "n": int(sel.sum()),
                            "alpha": round(cronbach_alpha(item.loc[sel, offs]), 2)})
    rel = pd.DataFrame(rel)
    rel.to_csv(os.path.join(a.out_dir, "reliability.csv"), index=False)
    print("\nCronbach's alpha (range across language x condition)")
    print(rel.groupby("measure").alpha.agg(["min", "max"]).to_string())

    # Dyads with and without usable recordings in both conditions
    cells = pd.read_csv(os.path.join(a.out_dir, "cells.csv"))
    complete = set(cells.groupby("dyad").condition.nunique().loc[lambda s: s == 2].index)
    dm = dyad.reset_index()
    dm["retained"] = dm.dyad.isin(complete)
    print(f"\nRetained {len(complete)} of {dm.dyad.nunique()} dyads; Mann-Whitney p, retained vs excluded")
    for cond in ("PAV", "PANV"):
        for v in ("Connection Index", "SubPresence (co-presence)", "Spatial Presence", "familiarity", "proficiency"):
            s = dm[dm.condition == cond]
            # round so that equal means are recognised as ties (floating-point noise otherwise
            # makes scipy treat tied values as distinct and switch to the exact method)
            x, y = s[s.retained][v].round(6), s[~s.retained][v].round(6)
            p = stats.mannwhitneyu(x, y).pvalue
            print(f"  {cond:5s} {v:26s} p = {p:.2f}")


if __name__ == "__main__":
    main()
