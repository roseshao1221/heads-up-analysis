# Heads Up: analysis code

Analysis code for *Heads Up: Avatar Visibility and Head-Pitch Coherence in Social VR Conversation* (IEEE VR 2027).

The scripts compute every statistic reported in Sections 3.4–4.3 of the paper and draw Fig. 4 and Supplementary Fig. S2. The raw head-motion recordings and questionnaire responses are not included. The approved ethics protocol limits access to the project researchers.

## Setup

Requires Python 3.10 or later.

```
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, pycwt 0.4.0b1, statsmodels 0.15 and Matplotlib 3.11.

## Inputs

**Head-motion recordings.** Put them in `DATA_DIR`; sub-folders are fine. There is one CSV per participant and conversation, named `{ENG|JPN}{dyad}_P{participant}_{ftf|btb}_{topic1|topic2}_headnod.csv`. In the file names, `ftf` is the Partner-Avatar-Visible condition (PAV) and `btb` the Partner-Avatar-Not-Visible condition (PANV). `topic1`/`topic2` mark the dyad's first and second conversation (conversation position), not the prompt; the two prompts were counterbalanced. Each file has these columns:

| Column | Content |
|---|---|
| `epoch_ms` | headset system time (ms) |
| `time_rel_sec` | time since recording start (s) |
| `rot_x_unwrapped` | unwrapped head pitch (degrees) |

**Questionnaire workbook.** One row per participant. The column layout is described at the top of `05_questionnaires.py`.

**`participant_dyads.csv`** has two columns: `participant`, `dyad`.

**`dyad_info.csv`** has three columns: `dyad`, `language` (EN/JP), and `order` (PAV_first/PANV_first).

## Running

Run the scripts in order. Each writes its results to `OUT_DIR` and prints the statistics.

| Script | Computes | Paper |
|---|---|---|
| `01_coherence.py DATA_DIR OUT_DIR [--fs 20]` | Wavelet and Welch coherence of every intact dyad × condition cell, coherence with matched nonpartners, head-pitch movement per participant, frequency profiles. Run it again with `--fs 10` and `--fs 15` for the interpolation-rate check. | Sec. 3.5 |
| `02_rq1_stats.py OUT_DIR` | PAV–PANV contrasts (broad and post hoc ranges, Welch, 10/15 Hz), nonpartner sign-flip tests, movement summaries | Sec. 4.1 |
| `03_surrogates.py DATA_DIR OUT_DIR` | Real partners vs. matched nonpartners: 10,000 constrained derangements, seed 20250820 | Sec. 4.1, Fig. 4C |
| `04_timing_shift.py DATA_DIR OUT_DIR` | Visibility contrast with one partner shifted by ±100, 250 and 500 ms | Sec. 3.5 |
| `05_questionnaires.py WORKBOOK PARTICIPANT_DYADS DYAD_INFO OUT_DIR` | Scale scores, Table 1 with Holm correction, Cronbach's alpha, retained vs. excluded dyads | Sec. 3.4, 4.2, Table 1 |
| `06_models.py OUT_DIR DYAD_INFO` | Coherence and connection (mixed and cluster-robust models, within-dyad change), language models | Sec. 4.2, 4.3 |
| `07_figures.py OUT_DIR` | Fig. 4 (panels A–C) and Supplementary Fig. S2 | Fig. 4, Fig. S2 |
| `08_pipeline_figure.py DATA_DIR OUT_DIR/cells.csv OUT.png` | Supplementary Fig. S1 (coherence pipeline for the recording closest to the median) | Fig. S1 |

`common.py` holds the shared steps, so every script uses identical settings:

- loading the files;
- the timestamp-only exclusion rule;
- clock alignment;
- linear interpolation to 20 Hz;
- detrending and standardisation;
- Morlet wavelet coherence (`dj` = 1/16, cone of influence excluded), averaged over 0.3–2.0 Hz and 0.6–1.2 Hz;
- Welch coherence (10-s segments);
- movement measures;
- nonpartner matching on condition, interaction language and conversation position.

On two CPU cores, `01_coherence.py` takes about 2 minutes per run and `03_surrogates.py` about 5 minutes.

## Changes in v1.0.1

- Clarified that `topic1`/`topic2` in the file names mark the dyad's first and second conversation (conversation position), not the prompt; the two prompts were counterbalanced. Nonpartner matching and the model covariate are now described as conversation position. No result changes.
- Added the questionnaire comparisons between interaction-language groups and the within-dyad associations of coherence with general presence and co-presence (`06_models.py`).
- Added `08_pipeline_figure.py` for Supplementary Fig. S1.
