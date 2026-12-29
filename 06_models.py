"""Step 6: coherence and connection (RQ2) and interaction language (RQ3).

Usage:
    python 06_models.py OUT_DIR DYAD_INFO.csv
Needs cells.csv (01_coherence.py) and questionnaire_dyad_means.csv (05_questionnaires.py).

Models are linear mixed models with a random intercept for dyad (statsmodels MixedLM,
REML), fitted to all intact dyad-condition cells. Covariates are condition order
(pav_first) and conversation position (first_conv: the dyad's first or second
conversation; the two prompts were counterbalanced and are not coded in the data).
Cluster-robust OLS (clusters = dyads)
is the sensitivity check.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# The random-effects variance is near zero in some models; statsmodels then warns about
# the covariance estimate (disclosed in the paper). The fixed-effect estimates are unaffected.
warnings.simplefilter("ignore", ConvergenceWarning)


def mixed(formula, d, term):
    m = smf.mixedlm(formula, d, groups=d.dyad).fit(reml=True)
    lo, hi = m.conf_int().loc[term]
    return f"b = {m.params[term]:.4f} [{lo:.4f}, {hi:.4f}], p = {m.pvalues[term]:.3f}"


def robust(formula, d, term):
    m = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.dyad)[0]})
    lo, hi = m.conf_int().loc[term]
    return f"b = {m.params[term]:.4f} [{lo:.4f}, {hi:.4f}], p = {m.pvalues[term]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("dyad_info")
    a = ap.parse_args()
    cells = pd.read_csv(os.path.join(a.out_dir, "cells.csv"))
    q = pd.read_csv(os.path.join(a.out_dir, "questionnaire_dyad_means.csv"))
    info = pd.read_csv(a.dyad_info)
    d = cells.merge(q[["dyad", "condition", "Connection Index"]], on=["dyad", "condition"]).merge(
        info[["dyad", "order"]], on="dyad")
    d["connection"] = d["Connection Index"]
    d["coh_z"] = (d.coh_broad - d.coh_broad.mean()) / d.coh_broad.std(ddof=1)
    d["pav"] = (d.condition == "PAV").astype(int)
    d["english"] = (d.language == "EN").astype(int)
    d["pav_first"] = (d.order == "PAV_first").astype(int)
    d["first_conv"] = (d.topic == "topic1").astype(int)  # "topic1" in file names = first conversation
    print(f"Cells: {len(d)} from {d.dyad.nunique()} dyads")

    print("\nRQ2: coherence -> connection")
    full = "connection ~ coh_z + pav + english + pav_first + first_conv"
    print("  mixed model (paper):        ", mixed(full, d, "coh_z"))
    print("  cluster-robust OLS:          ", robust(full, d, "coh_z"))
    print("  mixed, + visibility, language:", mixed("connection ~ coh_z + pav + english", d, "coh_z"))
    print("  mixed, + visibility only:     ", mixed("connection ~ coh_z + pav", d, "coh_z"))
    w = d.pivot(index="dyad", columns="condition", values=["coh_broad", "connection"]).dropna()
    r, p = stats.pearsonr(w.coh_broad.PAV - w.coh_broad.PANV, w.connection.PAV - w.connection.PANV)
    print(f"  within-dyad change, {len(w)} dyads: r = {r:.2f}, p = {p:.2f}")
    for col, label in (("General Presence", "general presence"), ("SubPresence (co-presence)", "co-presence")):
        qq = q.pivot(index="dyad", columns="condition", values=col).loc[w.index]
        r, p = stats.pearsonr(w.coh_broad.PAV - w.coh_broad.PANV, qq.PAV - qq.PANV)
        print(f"  within-dyad change vs {label}: r = {r:.2f}, p = {p:.2f}")

    print("\nRQ3: interaction language (effect-coded)")
    for c in ("pav", "english", "pav_first", "first_conv"):
        d[c + "_e"] = d[c] - 0.5
    f = "coh_broad ~ pav_e * english_e + pav_first_e + first_conv_e"
    for term in ("english_e", "pav_e:english_e"):
        print(f"  {term:16s} mixed {mixed(f, d, term)}; cluster-robust {robust(f, d, term)}")
    chg = (w.coh_broad.PAV - w.coh_broad.PANV)
    en = chg[[x.startswith("ENG") for x in chg.index]]
    jp = chg[[x.startswith("JPN") for x in chg.index]]
    t = stats.ttest_ind(en, jp)
    print(f"  per-dyad PAV-PANV change: EN {en.mean():.4f} (n={len(en)}), JP {jp.mean():.4f} (n={len(jp)}), "
          f"difference p = {t.pvalue:.3f}")

    print("\nRQ3: questionnaires by interaction language (dyad means, Welch t-tests, uncorrected)")
    q["lang"] = q.dyad.str[:3]
    measures = {"Connection index": "Connection Index", "Presence": "General Presence",
                "Co-presence": "SubPresence (co-presence)", "Liking": "Liking"}
    for label, col in measures.items():
        wq = q.pivot_table(index=["dyad", "lang"], columns="condition", values=col)
        mean = wq.mean(axis=1).reset_index(name="v")
        chg_q = (wq.PAV - wq.PANV).dropna().reset_index(name="v")
        out = []
        for df in (mean, chg_q):
            e, j = df[df.lang == "ENG"].v, df[df.lang == "JPN"].v
            out.append(f"EN {e.mean():.2f} JP {j.mean():.2f} p = {stats.ttest_ind(e, j, equal_var=False).pvalue:.3f}")
        print(f"  {label:17s} mean of conditions: {out[0]}; PAV-PANV change: {out[1]}")


if __name__ == "__main__":
    main()
