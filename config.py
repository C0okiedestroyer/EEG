import os
from pathlib import Path

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

PROJECT_ROOT = Path(__file__).resolve().parent
BIDS_ROOT = Path(os.environ.get("RPS_BIDS_ROOT", PROJECT_ROOT.parent / "data" / "ds006761"))
DERIV_ROOT = Path(os.environ.get("RPS_DERIV_ROOT", PROJECT_ROOT.parent / "derivatives"))

PILOT_PAIRS = ("sub-01",)
PLAYERS = ("player1", "player2")
ALL_VALID_PAIRS = tuple(
    f"sub-{i:02d}" for i in (*range(1, 10), *range(11, 23), *range(25, 35))
)

RESAMPLE_SFREQ = 256.0
LINE_FREQ = 50.0

ICA_FIT_L_FREQ = 1.0
ICA_FIT_H_FREQ = 100.0
ICLABEL_EYE_PROB = 0.80
ICA_MAX_EYE = 3
BLOCK_BREAK_MIN_SEC = 6.0

BIN_WIDTH_SEC = 0.25
N_BINS_DECISION = 8
N_BINS_RESPONSE = 8
N_BINS_FEEDBACK = 4
N_TOTAL_BINS = N_BINS_DECISION + N_BINS_RESPONSE + N_BINS_FEEDBACK

LDA_SHRINKAGE = 0.01
N_CV_FOLDS = 10
N_PSEUDOTRIALS = 20
TRIALS_PER_PSEUDOTRIAL = 4
N_DECODE_REPEATS = 5
N_PERMUTATIONS = 100
RANDOM_SEED = 42

RSA_N_FOLDS = 5
RSA_DATA_METRIC = "correlation"
RSA_N_PERMUTATIONS = 200


def get_bin_centers():
    """Return center times in seconds for all binned trial windows."""
    return np.arange(N_TOTAL_BINS, dtype=float) * BIN_WIDTH_SEC + BIN_WIDTH_SEC / 2.0


def get_pair_paths(pair_id):
    """Return BIDS input file paths for a participant pair."""
    eeg_dir = BIDS_ROOT / pair_id / "eeg"
    return {
        "participants_tsv": BIDS_ROOT / "participants.tsv",
        "bdf": eeg_dir / f"{pair_id}_task-RPS_eeg.bdf",
        "eeg_json": eeg_dir / f"{pair_id}_task-RPS_eeg.json",
        "events_tsv": eeg_dir / f"{pair_id}_task-RPS_events.tsv",
    }


def get_pair_deriv_dir(pair_id, create=False):
    """Return the derivatives directory for a pair, creating it if requested."""
    out_dir = DERIV_ROOT / "zugvoegel" / pair_id
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_player_deriv_dir(pair_id, player, create=False):
    """Return the derivatives directory for one player, creating it if requested."""
    out_dir = get_pair_deriv_dir(pair_id) / player
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_fig_dir(pair_id, player, create=False):
    """Return the figures directory for one player, creating it if requested."""
    fig_dir = get_player_deriv_dir(pair_id, player) / "figures"
    if create:
        fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir
