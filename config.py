from __future__ import annotations

import os
import platform
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. Paths (read-only BIDS root + sibling derivatives directory)
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
BIDS_ROOT = Path(os.environ.get("RPS_BIDS_ROOT", PROJECT_ROOT.parent / "data" / "ds006761"))
DERIV_ROOT = Path(os.environ.get("RPS_DERIV_ROOT", PROJECT_ROOT.parent / "derivatives"))
PIPELINE_NAME = "zugvoegel"

# -----------------------------------------------------------------------------
# 2. Dataset & Subject Scope (Moerel et al., 2025 — OpenNeuro ds006761)
# -----------------------------------------------------------------------------
TASK_NAME = "RPS"
PILOT_PAIRS = ["sub-01"]
DEFAULT_PLAYERS = ["player1", "player2"]
# All 31 valid pairs analyzed by Moerel et al. (2025) (excludes sub-10, sub-23, sub-24)
ALL_VALID_PAIRS = [f"sub-{i:02d}" for i in [*range(1, 10), *range(11, 23), *range(25, 35)]]

# Confirmed in authors' OSF script (step1_preprocessing.m):
# BioSemi amplifier box labels are swapped relative to events.tsv & participants.tsv:
#   - player1 -> Box 2 (2-A1..2-B32)
#   - player2 -> Box 1 (1-A1..1-B32)
SWAP_BOX_TO_PLAYER = True
BOX_NUM_FOR_PLAYER = {
    "player1": 2 if SWAP_BOX_TO_PLAYER else 1,
    "player2": 1 if SWAP_BOX_TO_PLAYER else 2,
}

# -----------------------------------------------------------------------------
# 3. Preprocessing & Spatial Artifact Correction (JAMICA + ICLabel)
# -----------------------------------------------------------------------------
RAW_SFREQ = 2048.0
RESAMPLE_SFREQ = 256.0
LINE_FREQ = 50.0  # Western Sydney University, Australia (sub-XX_task-RPS_eeg.json)

# Temporary copy used ONLY to fit JAMICA & score ICLabel (1-100 Hz + 50 Hz notch + CAR).
# Exclusion is applied back to the UNFILTERED CAR data so ICA acts purely as a
# spatial filter with zero temporal smearing (per M2 lecture feedback).
ICA_FIT_L_FREQ = 1.0
ICA_FIT_H_FREQ = 100.0
ICA_METHOD = "jamica"
ICA_MAX_ITER = 2000
ICA_RANDOM_STATE = 42

# Only remove major ocular (eye blink / eye movement) components ("when in doubt, keep it")
ICLABEL_EYE_PROB_THRESHOLD = 0.80
ICA_MAX_EYE_COMPONENTS = 3

# Fallback virtual-EOG proxy correlation threshold (used only if mne-icalabel is unavailable)
FALLBACK_EOG_CHANNELS = ["Fp1", "Fp2"]
FALLBACK_EOG_Z_THRESHOLD = 3.0

# Inter-block break detection threshold (seconds between consecutive trials)
BLOCK_BREAK_MIN_SEC = 10.0

# -----------------------------------------------------------------------------
# 4. Epoching, ERPs & Time Binning (Moerel et al., 2025)
# -----------------------------------------------------------------------------
EPOCH_TMIN = -0.2
EPOCH_TMAX = 5.02  # Slight buffer so 5.00 s bin is complete after 256 Hz resampling
BASELINE = (None, 0.0)  # Equivalent to (-0.2, 0.0) without floating-point boundary warnings
BIN_WIDTH_SEC = 0.25
N_BINS_DECISION = 8   # 0.0 - 2.0 s
N_BINS_RESPONSE = 8   # 2.0 - 4.0 s
N_BINS_FEEDBACK = 4   # 4.0 - 5.0 s
ERP_PLOT_CHANNEL = "Oz"
TOPOMAP_TIMES = [0.00, 0.12, 0.20, 0.35, 0.50]

# -----------------------------------------------------------------------------
# 5. Primary Analysis: Time-Resolved 3-Class Regularized LDA Decoding
# -----------------------------------------------------------------------------
LDA_SHRINKAGE = 0.01
N_CV_FOLDS = 10
N_PSEUDOTRIALS_PER_CLASS_FOLD = 20
TRIALS_PER_PSEUDOTRIAL = 4
N_DECODE_REPEATS = 10          # Repeat pseudotrial sampling to reduce random split noise
N_PERMUTATIONS_SINGLE_SUBJ = 100  # Empirical permutation null band for N=1 inference
RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# 6. Extended Analysis: Representational Similarity Analysis (mne-rsa)
# -----------------------------------------------------------------------------
RSA_N_FOLDS = 5
RSA_DATA_METRIC = "correlation"   # Neural RDM distance across 64 EEG channels
RSA_COMPARE_METRIC = "spearman"   # Neural RDM vs. Model RDM comparison
RSA_N_PERMUTATIONS = 200          # Permutation null (state-label shuffling)


def get_pair_paths(pair_id: str) -> dict[str, Path]:
    """Return read-only BIDS input file paths for a hyperscanning pair."""
    eeg_dir = BIDS_ROOT / pair_id / "eeg"
    return {
        "participants_tsv": BIDS_ROOT / "participants.tsv",
        "bdf": eeg_dir / f"{pair_id}_task-{TASK_NAME}_eeg.bdf",
        "eeg_json": eeg_dir / f"{pair_id}_task-{TASK_NAME}_eeg.json",
        "events_tsv": eeg_dir / f"{pair_id}_task-{TASK_NAME}_events.tsv",
    }


def get_player_deriv_dir(pair_id: str, player: str) -> Path:
    """Return (and create) the cached derivative directory for one player."""
    out_dir = DERIV_ROOT / PIPELINE_NAME / pair_id / player
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_pair_deriv_dir(pair_id: str) -> Path:
    """Return (and create) the pair-level derivative directory (e.g. split QC)."""
    out_dir = DERIV_ROOT / PIPELINE_NAME / pair_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_fig_dir(pair_id: str, player: str) -> Path:
    """Return (and create) the figures subfolder for one player."""
    fig_dir = get_player_deriv_dir(pair_id, player) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


if __name__ == "__main__":
    print(f"OS: {platform.system()} | Project root: {PROJECT_ROOT}")
    print(f"BIDS root:  {BIDS_ROOT} (exists={BIDS_ROOT.exists()})")
    print(f"Deriv root: {DERIV_ROOT} (exists={DERIV_ROOT.exists()})")
    if BIDS_ROOT.exists():
        subs = sorted(p.name for p in BIDS_ROOT.glob("sub-*") if p.is_dir())
        print(f"Found {len(subs)} BIDS subject folders: {subs[:5]} ... {subs[-3:]}")
