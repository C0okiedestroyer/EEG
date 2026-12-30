# Rock-Paper-Scissors EEG replication (Team Zugvoegel)

The code replicates and extends Moerel et al. (2025) on OpenNeuro dataset `ds006761`.

## Folder layout

Raw BIDS files and computed derivatives sit outside the Git repository. The notebook `M3_Klink_Wohlfarth_Ng.ipynb` imports and runs all eight steps from `pipeline/`.

```text
Projekt/
├── data/ds006761/
├── derivatives/
│   ├── zugvoegel/
│   │   ├── sub-01/                   Split, ICA, decoding, RSA, figures, and HTML report
│   │   ├── validation/               Cached features, muscle-IC removal, and outcome carryover
│   │   ├── group/                    Group plots, BF strips, summary JSON, and CSV comparisons
│   │   └── archive_lda_v1/           Optional earlier Zugvoegel results for paired comparison
│   └── moerel_paper/                 Optional Python paper reconstruction (20x4-trial train/test)
└── EEG/
    ├── M3_Klink_Wohlfarth_Ng.ipynb
    ├── config.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    ├── pipeline/
    │   ├── __init__.py
    │   ├── utils.py                  Shared I/O, trial metadata, cache checks, and plotting helpers
    │   ├── split.py                  Separate the two BioSemi amplifier boxes
    │   ├── preprocess.py             Bad-channel interpolation, CAR, ZapLine, and JAMICA eye ICA
    │   ├── features.py               Phase epochs, baselines, sub-bins, and muscle-IC selection
    │   ├── lda.py                    Separable spatial x temporal regularized LDA
    │   ├── decode.py                 Four-target decoding, dyad plots, ERPs, and topomaps
    │   ├── rsa.py                    Time-resolved 9x9 joint-action RSA
    │   ├── report.py                 Pair summary table and complete MNE HTML reports
    │   ├── group.py                  Group curves, BF strips, paired deltas, and sample records
    │   ├── validation.py             Phase comparisons, LDA ablation, and muscle-IC removal check
    │   └── outcomes.py               Baseline-subtraction check and binary win-vs-loss carryover
```

## Pipeline summary

| Step | Moerel et al. (2025) | Team Zugvoegel (`improved-pipeline`) | Reason |
| :--- | :--- | :--- | :--- |
| Hyperscanning split | Split 128+ channel BDF into two 64-channel recordings (Box 2 for player1, Box 1 for player2). | Pick boxes 2-A/B for player1 and 1-A/B for player2 into separate `.fif` files with `biosemi64` montage and resample to 256 Hz (legacy 2048 Hz splits resampled on read). | Keeps players isolated during CAR and verifies BDF, bad channels, box mapping, and headers on cache reads. |
| Bad channels and CAR | Interpolate bad channels after CAR in the paper text. | Interpolate bad channels from `participants.tsv` before CAR. | Stops noisy electrodes from entering the average reference. |
| Artifact correction | None. | Fit JAMICA on a 1–100 Hz, ZapLine-cleaned copy with `mne.preprocessing.annotate_break`. Remove up to 3 `mne-icalabel` eye-blink ICs (prob ≥ 0.80) from unfiltered EEG; diagnostics use `ica.plot_overlay`. | Removes major blinks while keeping unfiltered data for muscle-IC control analyses and reusing MNE built-ins. |
| Filtering and trials | Unfiltered EEG; keep trials with valid target labels. | Apply 0.1–30 Hz bandpass for LDA and RSA. Build trial history and block folds before adaptive rejection (≤ 15%, threshold `max(250 µV, median + 6 × MAD)` via `scipy.stats.median_abs_deviation`). | Preserves true previous-trial identity across dropped trials and breaks, and prevents single extreme trials from dominating 4-trial averages. |
| Decoding | 20 bins of 250 ms, regularized LDA (shrinkage 0.01), 10-fold CV, 20 four-trial averages per class/fold in train and test. | Keep four 62.5 ms sub-bins per 250 ms bin and fit separable spatial × temporal regularized LDA (spatial ridge 0.05; temporal ridge 1.0 in Decision/Response, 0.1 in Feedback). Train on single trials and test 500 shared four-trial averages per class/fold in both 10-fold shuffled CV and 6-fold whole-block held-out CV. | Preserves sub-bin temporal dynamics within each 250 ms window (with only 64×64 and 4×4 solves) and tests cross-block generalization. |
| Controls and validation | Muscle-IC check on component timecourses. | Matched-trial muscle-IC LDA and feedback decoding after removing those ICs, reported under both the original rule (with below-threshold fallback, 28 pairs) and strict ≥ 0.80 threshold (21 pairs). | Separates genuine scalp decoding from movement/EMG contributions and makes fallback selections transparent. |
| Extended analysis | None. | 9×9 joint-action RSA with `mne-rsa` plus previous-outcome carryover analysis: 3-class baseline-subtraction check (chance 33.33%) and binary win-vs-loss decoding across consecutive same-block transitions (chance 50%, held-out blocks). | Distinguishes true carryover from baseline subtraction artifacts and verifies winning vs. losing information beyond detecting draws. |
| Group analysis | Grand average across 62 players and Winners vs. Losers with Teichmann et al. (2022) Cauchy-prior Bayes factors (`r = 0.707`, lower bound `0.5`). | Same grand average, Winner vs. Loser split, and BF evidence strips (`pipeline/group.py`, `scipy.stats.sem` / `t.interval`), plus atomic writes, `group_samples.json`, and paired `group_lda_change.csv` vs. the earlier Zugvoegel decoder. | Preserves publication-ready BF strip figures while adding exact sample provenance and within-pair method comparisons. |

## Key results (31 pairs, 62 players)

All values are phase-averaged accuracies in percent (chance 33.33% for 3-class moves, 50% for binary win vs. loss):

| Move and phase | Paper reconstruction | First Zugvoegel | Separable LDA (`improved-pipeline`) | Held-out blocks (6-fold) |
| :--- | ---: | ---: | ---: | ---: |
| Own, Response | 35.88 | 35.37 | 35.61 | 33.92 |
| Own, Feedback | 35.41 | 35.51 | **37.03** | 35.23 |
| Opponent, before Feedback | 33.02 | 33.57 | 33.66 | 32.92 |
| Opponent, Feedback | 36.01 | 36.04 | **38.71** | **36.65** |
| Previous own, Decision | 34.53 | 34.70 | 34.78 | 34.14 |
| Previous opponent, Decision | 35.51 | 35.22 | 35.38 | 33.97 |

* **Paired improvement over first Zugvoegel decoder:** Opponent Feedback **+2.67 pp** (29/31 pairs improved, BF₁₀ = 335,733); Own Feedback **+1.51 pp** (26/31 pairs improved, BF₁₀ = 1,384).
* **Muscle-IC removal (Opponent Feedback, shuffled):** Original 28 pairs (fallback labeled) 38.95% before → 38.90% after removal (muscle only 34.57%, BF₁₀ = 20.73); strict 21 pairs (≥ 0.80) 38.93% → 38.89% (muscle only 34.60%, BF₁₀ = 5.18).
* **Previous-outcome carryover (3-class, held-out blocks):** Baseline alone 44.23%, Decision corrected 43.98%, Decision without subtraction 38.70%.
* **Binary win-vs-loss carryover (17,892 matched transitions: 8,984 wins, 8,908 losses, chance 50%):** Feedback 53.65% (BF₁₀ = 74,977), Decision baseline 56.62% (BF₁₀ = 60,782), Decision with subtraction 56.01% (BF₁₀ = 215,176), Decision without subtraction **54.55%** (95% CI 52.73–56.37%, BF₁₀ = 3,986).

## Setup and usage

Create a Python virtual environment and install the required packages from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows, run .venv\Scripts\activate
pip install -r requirements.txt
# Optional GPU support for fitting ICA in Linux/WSL2:
pip install "jamica[gpu]"
```

The codebase reuses standard MNE and SciPy routines wherever possible (`mne.preprocessing.annotate_break`, `ica.plot_overlay`, `scipy.stats.median_abs_deviation`, `scipy.stats.sem`, `scipy.stats.t.interval`, and `scipy.spatial.distance.pdist`).

### Data paths

By default, `config.py` reads the OpenNeuro `ds006761` dataset from `../data/ds006761` and writes outputs to `../derivatives/zugvoegel`. Set `RPS_BIDS_ROOT` and `RPS_DERIV_ROOT` before starting Jupyter to override them.

### Running the pipeline

Open `M3_Klink_Wohlfarth_Ng.ipynb`, select the virtual environment kernel (`jamica-gpu` when fitting ICA), and run all cells.

* Keep `FORCE = False` in Step 0 to reuse valid cached files on disk.
* To adjust excluded eye components manually, edit `<derivatives>/zugvoegel/<pair>/<player>/<pair>_<player>_ica_exclude.json`, set `REAPPLY_ICA_ONLY = True`, and rerun Steps 2 to 8.
* Set `RUN_LDA_ABLATION = True` to repeat the time-resolution and fold-assignment ablation table in Step 7 (kept in memory).
