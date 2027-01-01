# Rock-Paper-Scissors EEG replication (Team Zugvoegel)

The code replicates and extends Moerel et al. (2025) on OpenNeuro dataset `ds006761`.

## Folder layout

Raw BIDS files and computed derivatives sit outside the Git repository. The notebook `M3_Klink_Wohlfarth_Ng.ipynb` imports and runs all six steps from `pipeline/`.

```text
Projekt/
├── data/ds006761/
├── derivatives/zugvoegel_m4/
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
        ├── rsa.py
        ├── report.py
        └── group.py
```

## Pipeline summary

| Step | Moerel et al. (2025) | Team Zugvoegel | Reason |
| :--- | :--- | :--- | :--- |
| Hyperscanning split | Split 128+ channel BDF into two 64-channel recordings with swapped boxes (box 2 for player1, box 1 for player2). | Pick boxes 2-A/B for player1 and 1-A/B for player2 into separate `.fif` files with the `biosemi64` montage and resample to 256 Hz. | Separate files keep both players isolated during CAR, and early resampling cuts split file sizes by 8x. |
| Bad channels and CAR | Interpolate bad channels after CAR in the paper text. | Load bad channels from `participants.tsv`, interpolate before CAR, and apply CAR. | Early interpolation stops noisy electrodes from entering the average reference. |
| Temporal filtering | None. | Only a 50 Hz notch (and its 100 Hz harmonic) on the analysis data. Apply 1 to 100 Hz bandpass and `mne-denoise` ZapLine only to the ICA fitting copy. | The notch removes mains hum and leaves brain frequencies alone. We skip a bandpass because it could smear signals over time, while bandpass and ZapLine cleaning stabilize ICA fitting. |
| Artifact correction | None. | Fit JAMICA on GPU with `BAD_break` annotations and exact data rank. Remove `mne-icalabel` components labeled `"eye blink"` with probability at least 0.80 (max 3). | Spatial ICA removes major blinks without removing cortical components. |
| Epoching and baseline | Epoch -0.2 to 5.0 s, split into Decision, Response, and Feedback phases, baseline -0.2 to 0 s. | Same 3-phase epoching and baseline. Build trial metadata before filtering invalid trials. | Matching epoch bounds keeps results comparable to Moerel et al. (2025), and early metadata prevents shifted prior-trial labels. |
| Decoding | 20 bins of 250 ms, regularized LDA (shrinkage 0.01), 10-fold CV, 20 pseudotrials per class and fold. | Same binning and `scikit-learn` regularized LDA with the same balanced 10-fold CV. As a control, also test on held-out blocks (6 folds of 2 blocks). Repeat both with four 62.5 ms slices per bin. Add `Oz` ERPs and a control LDA on `"muscle artifact"` ICA component timecourses. | The same folds keep results comparable to the paper. The button mapping changes between blocks, so held-out blocks show whether decoding carries over to a new block. Four slices keep fast responses that a 250 ms average hides. Muscle-IC LDA checks whether muscle activity drives decoding. |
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

By default, `config.py` reads the OpenNeuro `ds006761` dataset from `../data/ds006761` and writes outputs to `../derivatives/zugvoegel_m4`. If your folders live elsewhere, set these environment variables before starting Jupyter:

```bash
export RPS_BIDS_ROOT="/path/to/ds006761"
export RPS_DERIV_ROOT="/path/to/derivatives"
```

### Running the pipeline

Open `M3_Klink_Wohlfarth_Ng.ipynb`, select the virtual environment kernel, and run all cells.

* Keep `FORCE = False` in the setup cell to reuse cached files in the derivatives folder.
* To adjust excluded eye components manually, edit `<derivatives>/zugvoegel_m4/<pair>/<player>/<pair>_<player>_ica_exclude.json`, set `REAPPLY_ICA_ONLY = True` in the setup cell, and rerun Steps 2 to 5.