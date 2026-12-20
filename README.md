# Rock-Paper-Scissors EEG replication (Team Zugvoegel)

The code reconstructs and extends [Moerel et al. (2025)](https://doi.org/10.1093/scan/nsaf101) on [OpenNeuro ds006761](https://doi.org/10.18112/openneuro.ds006761.v1.0.0).

## Folder layout

Raw BIDS files and computed derivatives sit outside the Git repository. The notebook `M3_Klink_Wohlfarth_Ng.ipynb` runs the six original steps and adds a seventh section for validation.

```text
Projekt/
├── data/ds006761/
├── derivatives/zugvoegel/
└── EEG/
    ├── M3_Klink_Wohlfarth_Ng.ipynb
    ├── config.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    └── pipeline/
        ├── __init__.py
        ├── utils.py
        ├── split.py
        ├── preprocess.py
        ├── decode.py
        ├── lda.py
        ├── rsa.py
        ├── report.py
        ├── group.py
        ├── features.py
        ├── muscle_check.py
        ├── validation.py
        └── validation_group.py
```

## Pipeline summary

| Step | Moerel et al. (2025) | Team Zugvoegel | Reason |
| :--- | :--- | :--- | :--- |
| Hyperscanning split | Split 128+ channel BDF into two 64-channel recordings with swapped boxes (box 2 for player1, box 1 for player2). | Pick boxes 2-A/B for player1 and 1-A/B for player2 into separate `.fif` files with the `biosemi64` montage and resample to 256 Hz. | Separate files keep both players isolated during CAR, and early resampling cuts split file sizes by 8x. |
| Bad channels and CAR | Interpolate bad channels after CAR in the paper text. | Load bad channels from `participants.tsv`, interpolate before CAR, and apply CAR. | Early interpolation stops noisy electrodes from entering the average reference. |
| Temporal filtering | None. | Apply 1 to 100 Hz bandpass and `mne-denoise` ZapLine 50 Hz removal on the ICA fitting copy; keep `*_clean_raw.fif` unfiltered, then apply 0.1 to 30 Hz bandpass before scalp LDA and RSA. | Keeping ICA output unfiltered preserves high-frequency EMG for the muscle-IC control, while 0.1 to 30 Hz filtering removes BioSemi DC drift and 50 Hz noise for decoding and RSA. |
| Artifact correction | None. | Fit JAMICA with `BAD_break` annotations. Remove up to three `mne-icalabel` eye components with probability at least 0.80. Reject scalp decoding epochs above the larger of 250 µV and median + 6 scaled MAD, capped at 15%. | Reduce blink and movement contamination. ICA can also remove neural signal. |
| Epoching and baseline | Epoch -0.2 to 5.0 s, split into Decision, Response, and Feedback phases, baseline -0.2 to 0 s. | Same 3-phase epoching and baseline. Build trial metadata before filtering invalid or artifact trials. | Matching epoch bounds keeps results comparable to Moerel et al. (2025), and early metadata prevents shifted prior-trial labels. |
| Decoding | 20 bins of 250 ms, regularized LDA (regularization 0.01), 10-fold CV, 20 pseudotrials per class and fold. | Step 3 uses separable LDA on four 62.5 ms slices per 250 ms bin, stratified 10-fold CV and 500 four-trial averages per class and test fold. The unfiltered muscle control uses the same trials and decoder. | Combining evidence before prediction preserves temporal patterns. Separate spatial and temporal covariance estimates keep the largest solve at 64 × 64. |
| Extended analysis | None. | Bandpass filter cleaned EEG from 0.1 to 30 Hz, then run 9x9 joint-action RSA with `mne-rsa` for Own Move, Opponent Move, and Game Outcome RDMs. | Filtering removes slow drift, 50 Hz noise, and high-frequency EMG before RSA tests representational geometry across all nine move combinations. |
| Group analysis | Grand average across all 62 players and 31 Winners vs. 31 Losers with Teichmann et al. (2022) Cauchy-prior Bayes factors (`r = 0.707`, lower bound `0.5`). | Same grand average, Winner vs. Loser split, and Cauchy-prior Bayes factors (`pipeline/group.py`) for scalp LDA, muscle-IC LDA, and 9x9 RSA. | Matches the group-level inference of Moerel et al. (2025) across all completed pairs. |

## Setup and usage

Create a Python virtual environment and install the required packages from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows, run .venv\Scripts\activate
pip install -r requirements.txt
```

JAMICA runs on CPU by default. To use an NVIDIA GPU on Linux or WSL2, install the GPU extra:

```bash
pip install "jamica[gpu]"
```

Verify the active JAX backend:

```bash
python -c "import jax; print(jax.default_backend(), jax.devices())"
```

### Data paths

By default, `config.py` reads the OpenNeuro `ds006761` dataset from `../data/ds006761` and writes outputs to `../derivatives/zugvoegel`. If your folders live elsewhere, set these environment variables before starting Jupyter:

```bash
export RPS_BIDS_ROOT="/path/to/ds006761"
export RPS_DERIV_ROOT="/path/to/derivatives"
```

### Running the pipeline

Open `M3_Klink_Wohlfarth_Ng.ipynb`, select the virtual environment kernel, and run all cells.

* Keep `FORCE = False` in the setup cell to reuse cached files in the derivatives folder.
* Set `AUTHOR_MODE = True` for the original local approximation (no ICA, no bandpass, CAR before interpolation, 250 ms means, scikit-learn LDA with `shrinkage=0.01`). It trains on individual trials and tests on 500 pseudotrials per class and fold. Outputs go to `derivatives/moerel_author/` using the shared split recordings.
* Set `AUTHOR_MODE = False` for the team pipeline including Step 7. The validation command below works independently of the notebook mode.
* To adjust excluded eye components manually, edit `<derivatives>/zugvoegel/<pair>/<player>/<pair>_<player>_ica_exclude.json`, set `REAPPLY_ICA_ONLY = True` in the setup cell, and rerun Steps 2 to 5.

## Main Zugvoegel LDA

With `AUTHOR_MODE = False`, Step 3 calls `pipeline/lda.py`. The output QC identifies the model as `separable_lda_v2`. Old sub-bin results fail the cache check even with `FORCE = False`. When compatible cached features and ERP figures exist, only the decoder needs to run. Otherwise Step 3 can read the existing clean FIF and saved ICA directly.

The original model fitted four classifiers and averaged their accuracies. The updated model makes one prediction per 250 ms bin. It learns a separate mean pattern for each class at each slice. Training residuals supply one channel covariance and one time covariance. The product of these two factors approximates the full covariance. Each is scaled to mean diagonal one, then regularized before solving along its own axis. No time samples enter from neighboring bins.

* The spatial ridge is 0.05. The temporal ridge is 1.0 in Decision and Response and 0.1 in Feedback. The latter lets the classifier put more weight on rapid visual changes. The schedule applies to all targets and both scalp and muscle signals.
* Both evaluation schemes train on individual trials with equal class priors. Four distinct trials form each test average. Draws are shared across bins within each fold. The primary curves retain stratified 10-fold CV. Arrays ending in `_blocked` use the six held-out block folds from Step 7.
* Step 6 writes the usual group curves. If the original team snapshot exists at `../derivatives/zugvoegel/archive_lda_v1/`, it also generates `group_lda_change.png` and `group_lda_change.csv`. The latter contains paired phase differences for all 31 pairs, the 15 development pairs and the remaining 16 evaluation pairs. See [RESULTS.md](RESULTS.md) for the selection procedure and limitations.

## Step 7 — Generalization and feedback carryover

See [RESULTS.md](RESULTS.md) for the 31-pair findings and interpretation.

With the existing split and clean FIFs, saved ICA models and component labels, run from the repository root in the project environment.

```bash
python -m pipeline.validation
python -m unittest discover -s tests -v
```

The first command reads the recordings and caches compact features. It never fits ICA. Players run in sequential, single-threaded subprocesses. All solves are at most 64 × 64. Use `validation.run_all(force=True)` to regenerate the validation files. Outputs go to `../derivatives/zugvoegel/validation/` separately from the team, author-mode and RSA results.

### Comparisons

| Measure in `phase_summary.csv` | Input and estimator | Evaluation |
|---|---|---|
| `author_mode`, `team_v1` | Local unfiltered mode and archived original team results when available | Original shuffled stratified 10-fold CV |
| `team`, `team_muscle` | Active Step 3 separable LDA on cleaned EEG and unfiltered muscle ICs | Stratified 10-fold CV |
| `team_blocked`, `team_muscle_blocked` | Same active decoder, trials and feature settings | Six folds holding out two adjacent task blocks each |
| `paper` | Unfiltered 250 ms means. Within each fold and class, average four distinct trials 20 times before both training and testing. | Stratified 10-fold CV, all trials valid for the target |
| `stratified` | Spatially pooled comparison model on cleaned EEG | Same trial selection and 10-fold scheme as the team, 500 test draws. The original code drew fresh pseudotrials at each time point. |
| `mixed` | Same pooled LDA and trial pool as `pooled` | One seeded shuffle of fold assignments within each class, preserving the six test-fold sizes and class counts exactly |
| `split`, `direct` | Unfiltered and cleaned 250 ms means, respectively, with the same LDA | Six folds holding out two adjacent task blocks each |
| `pooled`, `muscle` | Four 62.5 ms class patterns per bin on cleaned EEG or unfiltered muscle ICs | Same six held-out folds and draws |

The paper arm uses [CoSMoMVPA's trace-scaled regularization](https://cosmomvpa.org/matlab/cosmo_classify_lda.html). It adds 0.01 times the mean channel variance to each covariance diagonal. MNE interpolation and resampling, the random seed, handling of missed responses and fold assignments can differ from the original MATLAB analysis. Class labels of zero are excluded for each target separately. Block starts have no previous label.

In the matched block comparisons, every arm uses the trials retained by the team artifact screen. The `direct`, `split` and `pooled` comparison models learn class means and a pooled within-class spatial covariance on **training trials only**. They use 0.01 regularization. The active Step 3 model additionally estimates temporal covariance and uses the ridge settings above. Each test fold uses 500 four-trial averages per class with identical draws across models and bins. A trial can recur across draws. The draws do not increase the sample size.

Block boundaries come from the full events table before rejection. Button assignments stayed fixed within each 40-game block. Pairing adjacent blocks gives enough examples for distinct four-trial draws even when one block lacks a class. A mapping may recur across blocks. ICA, filtering and the artifact threshold are recording-wide, so this measures offline generalization of the classifier. Treat the results as exploratory.

### Reading the outputs

* `paper_all.png`, `paper_roles.png` and `paper_bins.csv` repeat the original player-level, bin-by-bin analysis for the paper-style arm. The difference BF tests paired winner minus loser. Keep the 62-player replication separate from the 31-pair validation below.
* `held_out_blocks.png` shows all four targets. Compare **own move during Response** (2–4 s) first. Check opponent decoding before feedback and the muscle control. Near-chance performance on selected ICs cannot rule out every artifact.
* `feedback_carryover.png` asks how much previous-game information the Decision baseline contributes. For previous outcome, both previous moves must be valid. The prior 200 ms overlap the end of the feedback screen. The top row refits LDA with and without subtraction. The bottom row uses the same frozen weights on held-out trials. The class-balanced correct-minus-competitor score for corrected data equals the score contribution from post-onset activity plus that from the negative baseline. Only the score decomposes this way. Filtering and consecutive screens still limit timing and memory claims. See [van Driel et al. (2021)](https://doi.org/10.1016/j.jneumeth.2021.109080).
* `phase_summary.csv` reports pair means, pointwise 95% t intervals, and BF10. Accuracy uses a positive effect vs 1/3. Differences and signed scores use a two-sided test vs zero. Both retain the project's Cauchy prior (scale 0.707, lower magnitude 0.5). `n_above_reference` counts pairs above the corresponding reference. Winner minus loser is computed within each pair. The muscle analysis uses complete pairs only. Intervals and BFs are unadjusted across exploratory comparisons.
* `curves.npz` stores pair × player × time arrays. Per-player results in `players/` include original event row indices, fold assignments and per-class counts. `features/` stores the reusable inputs.
* The notebook calls `muscle_check.run_all(PAIRS)` after Step 7. It repeats current-move Feedback decoding after projecting out the same components used for the muscle control. A saved ICA acts as an affine map. Its constant term cancels under baseline correction, so the linear part can be applied directly to the filtered, binned EEG. Both methods use the same pairs, folds, retained trials and test draws. The original clean FIFs remain untouched. `feedback_muscle_check.csv` contains one row per pair, target and CV scheme.
