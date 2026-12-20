import os
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
for _var in THREAD_ENV_VARS:
    os.environ.setdefault(_var, "1")

import numpy as np

_WORKSPACE = Path(__file__).resolve().parents[1]
BIDS_ROOT = Path(os.environ.get("RPS_BIDS_ROOT", _WORKSPACE / "data" / "ds006761"))
DERIV_ROOT = Path(os.environ.get("RPS_DERIV_ROOT", _WORKSPACE / "derivatives"))
AUTHOR_MODE = os.environ.get("RPS_AUTHOR_MODE", "0") == "1"

PLAYERS = ("player1", "player2")
ALL_VALID_PAIRS = tuple(
    f"sub-{i:02d}" for i in (*range(1, 10), *range(11, 23), *range(25, 35))
)

RESAMPLE_SFREQ = 256.0
LINE_FREQ = 50.0

ICA_FIT_L_FREQ = 1.0
ICA_FIT_H_FREQ = 100.0
ICLABEL_EYE_PROB = 0.80
ICLABEL_MUSCLE_PROB = 0.80
ICA_MAX_EYE = 3
BLOCK_BREAK_MIN_SEC = 6.0

BIN_WIDTH_SEC = 0.25
N_BINS_DECISION = 8
N_BINS_RESPONSE = 8
N_BINS_FEEDBACK = 4

FILTER_L_FREQ = 0.1
FILTER_H_FREQ = 30.0
DECODE_SUB_BINS = 4
DECODE_REJECT_UV = 250.0
# Dimensionless ridge penalties relative to mean variance. The feedback
# screen has faster visual transients than Decision and Response.
LDA_SPATIAL_RIDGE = 0.05
LDA_TEMPORAL_RIDGE = (1.0, 1.0, 0.1)
N_CV_FOLDS = 10
N_TEST_PSEUDOTRIALS = 500
TRIALS_PER_PSEUDOTRIAL = 4
RANDOM_SEED = 42

RSA_N_FOLDS = 5
RSA_DATA_METRIC = "correlation"
RSA_N_PERMUTATIONS = 200


def get_bin_centers():
    """Return center times in seconds for all binned trial windows."""
    n_bins = N_BINS_DECISION + N_BINS_RESPONSE + N_BINS_FEEDBACK
    return np.arange(n_bins, dtype=float) * BIN_WIDTH_SEC + BIN_WIDTH_SEC / 2.0


def get_pair_paths(pair_id):
    """Return BIDS input file paths for a participant pair."""
    eeg_dir = BIDS_ROOT / pair_id / "eeg"
    return {
        "participants_tsv": BIDS_ROOT / "participants.tsv",
        "bdf": eeg_dir / f"{pair_id}_task-RPS_eeg.bdf",
        "events_tsv": eeg_dir / f"{pair_id}_task-RPS_events.tsv",
    }


def _deriv_root():
    """Return the active derivatives root directory for Team Zugvoegel or author-replication mode."""
    return DERIV_ROOT / ("moerel_author" if AUTHOR_MODE else "zugvoegel")


def get_split_pair_dir(pair_id, create=False):
    """Return the shared split derivatives directory for a pair."""
    out_dir = DERIV_ROOT / "zugvoegel" / pair_id
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_split_player_dir(pair_id, player, create=False):
    """Return the shared split derivatives directory for one player."""
    out_dir = get_split_pair_dir(pair_id) / player
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_pair_deriv_dir(pair_id, create=False):
    """Return the derivatives directory for a pair, creating it if requested."""
    out_dir = _deriv_root() / pair_id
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


def get_group_deriv_dir(create=False):
    """Return the group-level derivatives directory, creating it if requested."""
    out_dir = _deriv_root() / "group"
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir
