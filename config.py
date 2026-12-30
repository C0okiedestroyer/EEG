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
    os.environ[_var] = "1"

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

ICA_SEED = 42  # Changing the decoder seed should not require fitting another ICA.
ICA_FIT_L_FREQ = 1.0
ICA_FIT_H_FREQ = 100.0
ICLABEL_EYE_PROB = 0.80
ICLABEL_MUSCLE_PROB = 0.80
ICA_MAX_EYE = 3
BLOCK_BREAK_MIN_SEC = 6.0

BIN_WIDTH_SEC = 0.25
PHASES = {"Decision": (0, 2), "Response": (2, 4), "Feedback": (4, 5)}

FILTER_L_FREQ = 0.1
FILTER_H_FREQ = 30.0
DECODE_SUB_BINS = 4
DECODE_REJECT_UV = 250.0
# Dimensionless ridge penalties relative to mean variance. The feedback
# screen has faster visual transients than Decision and Response.
LDA_SPATIAL_RIDGE = 0.05
LDA_TEMPORAL_RIDGE = (1.0, 1.0, 0.1)
N_CV_FOLDS = 10
PAPER_DRAWS = 20
N_TEST_PSEUDOTRIALS = 500
TRIALS_PER_PSEUDOTRIAL = 4
RANDOM_SEED = 42

RSA_N_FOLDS = 5
RSA_DATA_METRIC = "correlation"
RSA_N_PERMUTATIONS = 200


def samples_per_bin(sfreq, sub_bins):
    samples = float(BIN_WIDTH_SEC * sfreq)
    if samples <= 0 or not samples.is_integer() or sub_bins not in (1, 2, 3, 4) or samples % sub_bins:
        raise ValueError("A bin must contain an integer number of samples divisible by 1 to 4 slices.")
    return int(samples)


def phase_bins():
    """Convert each screen's start and end times to whole bin boundaries."""
    samples_per_bin(RESAMPLE_SFREQ, DECODE_SUB_BINS)
    windows = {}
    for name, (start, end) in PHASES.items():
        first, stop = start / BIN_WIDTH_SEC, end / BIN_WIDTH_SEC
        if not first.is_integer() or not stop.is_integer():
            raise ValueError(f"{name} must contain a whole number of bins.")
        windows[name] = slice(int(first), int(stop))
    return windows


def bin_counts():
    return [window.stop - window.start for window in phase_bins().values()]


def get_bin_centers():
    return (np.arange(sum(bin_counts())) + 0.5) * BIN_WIDTH_SEC


def get_pair_paths(pair_id):
    """Return BIDS input file paths for a participant pair."""
    eeg_dir = BIDS_ROOT / pair_id / "eeg"
    return {
        "participants_tsv": BIDS_ROOT / "participants.tsv",
        "bdf": eeg_dir / f"{pair_id}_task-RPS_eeg.bdf",
        "events_tsv": eeg_dir / f"{pair_id}_task-RPS_events.tsv",
    }


def _deriv_root(author_mode=None):
    """Allow reading both pipelines without switching the notebook's active mode."""
    if author_mode is None:
        author_mode = AUTHOR_MODE
    # moerel_author contains the older local decoder trained on single trials.
    return DERIV_ROOT / ("moerel_paper" if author_mode else "zugvoegel")


def get_pair_deriv_dir(pair_id, create=False):
    """Return the active pipeline's derivatives directory for a pair, creating it if requested."""
    out_dir = _deriv_root() / pair_id
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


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


def get_player_deriv_dir(pair_id, player, create=False, *, author_mode=None):
    """Return the derivatives directory for one player, creating it if requested."""
    out_dir = _deriv_root(author_mode) / pair_id / player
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
