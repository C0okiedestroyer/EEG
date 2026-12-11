# Rock-Paper-Scissors Replication Team Zugvoegel

**Course:** Signal Processing & Analysis of Human Brain Potentials (EEG), University of Stuttgart  
**Team:** Maximilian Wohlfarth, Jost Klink, Patrick Ng  
**Original Paper:** Moerel, D., Grootswagers, T., Chin, J. L. L., Ciardo, F., Nijhuis, P., Quek, G. L., Smit, S., & Varlet, M. (2025). *Neural decoding of competitive decision-making in Rock-Paper-Scissors*. OpenNeuro `ds006761`.

---

## 1. Repository & Folder Layout


```text
Projekt/
├── data/ds006761/            
├── derivatives/zugvoegel/    
└── EEG/                      
    ├── config.py             
    ├── run_pipeline.py       
    ├── requirements.txt      
    ├── pipeline/
    │   ├── utils.py          
    │   ├── 01_load_and_split.py    
    │   ├── 02_preprocess_ica.py   
    │   ├── 03_epoch_and_decode.py  
    │   ├── 04_rsa_analysis.py      
    │   └── 05_build_report.py      
    └── notebooks/
        └── M3_Klink_Wohlfarth_Ng.ipynb  
```

---

## 2. Pipeline Table & Milestone 2 Feedback Addressed

| Step | Authors (Moerel et al., 2025) | Team Zugvoegel | Why |
| :--- | :--- | :--- | :--- |
| **Hyperscanning Split** | Split 128+ ch BDF into 2×64 ch; box swap (`2-A/B` → P1, `1-A/B` → P2) | Strict regex split (`[12]-[AB]1..32`) into separate `raw_p1`/`raw_p2` `.fif` files + `biosemi64` montage | |
| **Bad Channels & CAR** | Paper: CAR → epoch → repair; OSF code: epoch → repair → 256 Hz → CAR | Load bads from `participants.tsv` → **interpolate BEFORE CAR** → downsample 256 Hz → CAR | Prevents noisy channels (e.g. `T8` in `sub-01` Player 2) from contaminating all 64 channels in CAR. |
| **Filtering** | None (avoids temporal smearing) | **None on analysis copy** (`1–100 Hz + 50 Hz notch` on temporary ICA-fit copy only) | |
| **Artifact Correction** | None (`EOGChannelCount = 0`) | **JAMICA** (GPU via JAX/WSL2, rank-aware `n_components`, breaks annotated `BAD_break`) + **`mne-icalabel`**, removing **only major eye components** (`prob >= 0.80`) | Removes blinks/saccades conservatively. |
| **Epoching & Baseline** | `-0.2` to `5.0 s`; 3 phases (Decision/Response/Feedback), `-0.2–0 s` baseline | Identical 3-phase epoching + trial metadata created before any drops | Ensures direct comparability with Moerel et al. (2025). |
| **Primary Analysis** | 20×250 ms bins, regularized LDA ($\lambda=0.01$), 10-fold CV, 20 pseudotrials | Identical 20×250 ms bins + `scikit-learn` regularized LDA ($\lambda=0.01$), chronological 10-fold CV + permutation null band + `Oz` ERPs | |
| **Extended Analysis** | None (noted 3 moves alone are too small for 3×3 RSA) | **9×9 Joint-Action RSA** (`Own × Opponent`) via **`mne-rsa`** testing Own Move, Opponent Move & Game Outcome model RDMs |  |

---

## 3. Quick Start (WSL2 with NVIDIA GPU)

```bash
# 1. Activate WSL2 JAX GPU environment inside
pip install -r requirements.txt
pip install "jamica[gpu]"

# Verify JAX sees your GPU
python -c "import jax; print(jax.default_backend(), jax.devices())"

# 2. Verify paths in config.py
python config.py

# 3. Run the full single-subject pipeline on sub-01
python run_pipeline.py

# run both players of sub-01
python run_pipeline.py --pairs sub-01 --players player1 player2
```

### Manual ICA Verification & Re-Apply
After Step 02 finishes, open `../derivatives/zugvoegel/sub-01/player2/figures/02_ica_components_top20.png` (or the HTML report). If you want to adjust which eye components are removed, edit `sub-01_player2_ica_exclude.json` and run:
```bash
python pipeline/02_preprocess_ica.py --pair sub-01 --player player2 --reapply-only
python pipeline/03_epoch_and_decode.py --pair sub-01 --player player2
python pipeline/04_rsa_analysis.py --pair sub-01 --player player2
python pipeline/05_build_report.py --pair sub-01 --player player2
```
