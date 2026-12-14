# Rock-Paper-Scissors EEG Replication — Team Zugvoegel

**Course:** Signal Processing & Analysis of Human Brain Potentials (EEG), University of Stuttgart  
**Team:** Maximilian Wohlfarth, Jost Klink, Patrick Ng  
**Original Paper:** Moerel, D., Grootswagers, T., Chin, J. L. L., Ciardo, F., Nijhuis, P., Quek, G. L., Smit, S., & Varlet, M. (2025). *Neural decoding of competitive decision-making in Rock-Paper-Scissors*. OpenNeuro `ds006761`.

---

## 1. Repository & Folder Layout

Raw BIDS data and heavy derivatives live **outside** the Git repository. The notebook `M3_Klink_Wohlfarth_Ng.ipynb` imports and runs the `pipeline` package directly, while every module also supports standalone CLI execution via `python -m pipeline.<module>`.

```text
Projekt/
├── data/ds006761/                   # Read-only OpenNeuro BIDS dataset (outside Git)
├── derivatives/zugvoegel/           # Cached .fif / .npz / JSON QC logs / figures / HTML reports
└── EEG/                             # This Git repository
    ├── M3_Klink_Wohlfarth_Ng.ipynb  # Main entry point: run pipeline & inspect outputs inline
    ├── config.py                    # Central paths & parameters (DRY, immutable constants)
    ├── requirements.txt             # Dependencies
    ├── README.md
    ├── .gitignore
    └── pipeline/                    # Importable modular processing package
        ├── __init__.py
        ├── utils.py                 # Shared BIDS, metadata, match-summary, plotting & logging helpers
        ├── split.py                 # Step 01: Hyperscanning split (Box 2->P1, Box 1->P2), biosemi64, QC
        ├── preprocess.py            # Step 02: Pre-CAR repair, 256 Hz, CAR, JAMICA + ICLabel (major eye ICs)
        ├── decode.py                # Step 03: 3-phase epochs, Oz ERPs, topomaps, chronological 10-fold LDA
        ├── rsa.py                   # Step 04: Extended analysis — 9x9 Joint-Action RSA via mne-rsa
        └── report.py                # Step 05: Interactive MNE HTML Report & consolidated dyad summary
```

---

## 2. Pipeline Summary & Milestone 2 Feedback Addressed

| Step | Authors (Moerel et al., 2025) | Team Zugvoegel | Why |
| :--- | :--- | :--- | :--- |
| **Hyperscanning Split** | Split 128+ ch BDF into 2×64 ch; box swap (`2-A/B` → P1, `1-A/B` → P2) | Strict regex split (`[12]-[AB]1..32`) into separate `raw_p1`/`raw_p2` `.fif` files + `biosemi64` montage | Prevents mixing two brains during CAR; safe for 256+-ch pairs. |
| **Bad Channels & CAR** | Paper: CAR → epoch → repair; OSF code: epoch → repair → 256 Hz → CAR | Load bads from `participants.tsv` → **interpolate BEFORE CAR** → downsample 256 Hz → CAR | Prevents noisy channels (e.g. `T8` in `sub-01` Player 2) from contaminating all 64 channels in CAR. |
| **Temporal Filtering** | None (avoids temporal smearing) | **None on analysis copy** (`1–100 Hz + 50 Hz notch` on temporary ICA-fit copy only) | Zero temporal smearing for decoding; ICA is applied strictly as a spatial filter. |
| **Artifact Correction** | None (`EOGChannelCount = 0`) | **JAMICA** (GPU via JAX/WSL2, exact rank, breaks annotated `BAD_break`) + **`mne-icalabel`**, removing **only major eye components** (`prob >= 0.80`) | Removes blinks/saccades conservatively without distorting cortical patterns. |
| **Epoching & Baseline** | `-0.2` to `5.0 s`; 3 phases (Decision/Response/Feedback), `-0.2–0 s` baseline | Identical 3-phase epoching + trial metadata created before any drops | Ensures direct comparability with Moerel et al. (2025). |
| **Primary Analysis** | 20×250 ms bins, regularized LDA ($\lambda=0.01$), 10-fold CV, 20 pseudotrials | Identical 20×250 ms bins + `scikit-learn` regularized LDA ($\lambda=0.01$), chronological 10-fold CV + permutation null band + `Oz` ERPs | Prevents adjacent-trial leakage and grounds $N=1$ interpretation. |
| **Extended Analysis** | None (3 moves alone are too small for 3×3 RSA) | **9×9 Joint-Action RSA** (`Own × Opponent`) via **`mne-rsa`** testing Own Move, Opponent Move & Game Outcome model RDMs | Compares representational geometry across game states (M2 feedback). |

---

## 3. Quick Start (VS Code connected to WSL2 GPU)

```bash
# 1. Activate your WSL2 JAX GPU environment
source ~/.venvs/jamica-gpu/bin/activate
cd /mnt/d/Uni/EEG/Projekt/EEG

# 2. Install dependencies (first time only)
pip install -r requirements.txt
pip install "jamica[gpu]"

# Verify GPU & paths
python -c "import jax; print(jax.default_backend(), jax.devices())"
python config.py
```

Open **`M3_Klink_Wohlfarth_Ng.ipynb`** in VS Code (connected to your WSL2 Ubuntu distro with the `jamica-gpu` kernel selected) and click **Run All**:

* Leave `FORCE = False` in Cell 1 to reuse cached outputs in `../derivatives/zugvoegel/`.
* To manually adjust excluded eye ICs, edit `../derivatives/zugvoegel/sub-01/<player>/sub-01_<player>_ica_exclude.json`, set `REAPPLY_ICA_ONLY = True` in Cell 1, and re-run Steps 02–05.
* Every module can also be run standalone from the terminal, e.g.:
  ```bash
  python -m pipeline.preprocess --pair sub-01 --player player1 --reapply-only
  python -m pipeline.decode --pair sub-01 --player player1 --force
  python -m pipeline.report --pair sub-01 --player player1 --force
  ```
