# Rock-Paper-Scissors EEG replication (Team Zugvoegel)

The code replicates and extends Moerel et al. (2025) on OpenNeuro dataset `ds006761`.

## Folder layout

Raw BIDS files and computed derivatives sit outside the Git repository. The notebook `M3_Klink_Wohlfarth_Ng.ipynb` imports and runs all five steps from `pipeline/`.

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
        ├── rsa.py                   
        └── report.py                
```

## Pipeline summary

| Step | Moerel et al. (2025) | Team Zugvoegel | Reason |
| :--- | :--- | :--- | :--- |
| Hyperscanning split | Split 128+ channel BDF into two 64-channel recordings with swapped boxes (box 2 for player1, box 1 for player2). | Pick boxes 2-A/B for player1 and 1-A/B for player2 into separate `.fif` files with the `biosemi64` montage. | Avoids mixing two players during CAR. |
| Bad channels and CAR | Interpolate bad channels after CAR in the paper text. | Load bad channels from `participants.tsv`, interpolate before CAR, resample to 256 Hz, and apply CAR. | Prevents noisy electrodes from entering the average reference. |
| Temporal filtering | None. | None on the analysis data. Apply 1 to 100 Hz and 50 Hz notch filters only to the ICA fitting copy. | Avoids temporal smearing in decoding while keeping ICA decomposition stable. |
| Artifact correction | None. | Fit JAMICA on GPU with `BAD_break` annotations and exact data rank. Remove `mne-icalabel` eye blink components with probability at least 0.80 (max 3). | Removes major blinks and eye movements spatially without touching cortical components. |
| Epoching and baseline | Epoch -0.2 to 5.0 s, split into Decision, Response, and Feedback phases, baseline -0.2 to 0 s. | Same 3-phase epoching and baseline. Build trial metadata before any drops. | Keeps results comparable to Moerel et al. (2025) and prevents shifted prior-trial labels. |
| Decoding | 20 bins of 250 ms, regularized LDA (shrinkage 0.01), 10-fold CV, 20 pseudotrials per class and fold. | Same binning and `scikit-learn` regularized LDA with chronological 10-fold CV, 100-permutation null band, and `Oz` ERPs. | Prevents adjacent-trial leakage across folds and adds a single-subject null reference. |
| Extended analysis | None. | 9x9 joint-action RSA with `mne-rsa` for Own Move, Opponent Move, and Game Outcome RDMs. | Tests representational geometry across all nine move combinations. |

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
* To adjust excluded eye components manually, edit `<derivatives>/zugvoegel/<pair>/<player>/<pair>_<player>_ica_exclude.json`, set `REAPPLY_ICA_ONLY = True` in the setup cell, and rerun Steps 2 to 5.