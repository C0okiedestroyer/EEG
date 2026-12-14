"""Central configuration (DRY) for Team Zugvoegel's RPS EEG hyperscanning pipeline."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

# Prevent JAX from preallocating 75% of GPU VRAM at startup (must be set before importing jax)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

PlayerId = Literal["player1", "player2"]

# -----------------------------------------------------------------------------
# 1. Paths (read-only BIDS root + sibling derivatives directory)
# -----------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
BIDS_ROOT: Final[Path] = Path(
    os.environ.get("RPS_BIDS_ROOT", PROJECT_ROOT.parent / "data" / "ds006761")
)
DERIV_ROOT: Final[Path] = Path(
    os.environ.get("RPS_DERIV_ROOT", PROJECT_ROOT.parent / "derivatives")
)
PIPELINE_NAME: Final[str] = "zugvoegel"

# -----------------------------------------------------------------------------
# 2. Dataset & Subject Scope (Moerel et al., 2025 — OpenNeuro ds006761)
# -----------------------------------------------------------------------------
TASK_NAME: Final[str] = "RPS"
PILOT_PAIRS: Final[tuple[str, ...]] = ("sub-01",)
PLAYERS: Final[tuple[PlayerId, ...]] = ("player1", "player2")
ALL_VALID_PAIRS: Final[tuple[str, ...]] = tuple(
    f"sub-{i:02d}" for i in (*range(1, 10), *range(11, 23), *range(25, 35))
)

# BioSemi amplifier box labels are swapped relative to events.tsv & participants.tsv:
#   - player1 -> Box 2 (2-A1..2-B32)
#   - player2 -> Box 1 (1-A1..1-B32)
SWAP_BOX_TO_PLAYER: Final[bool] = True
BOX_NUM_FOR_PLAYER: Final[MappingProxyType[PlayerId, int]] = MappingProxyType(
    {
        "player1": 2 if SWAP_BOX_TO_PLAYER else 1,
        "player2": 1 if SWAP_BOX_TO_PLAYER else 2,
    }
)

# Split QC snippet windows (seconds)
QC_SNIPPET_START_SEC: Final[float] = 35.0
QC_STD_DURATION_SEC: Final[float] = 30.0
QC_PSD_DURATION_SEC: Final[float] = 60.0

# -----------------------------------------------------------------------------
# 3. Preprocessing & Spatial Artifact Correction (JAMICA + ICLabel)
# -----------------------------------------------------------------------------
RAW_SFREQ: Final[float] = 2048.0
RESAMPLE_SFREQ: Final[float] = 256.0
LINE_FREQ: Final[float] = 50.0

# Temporary copy used ONLY to fit JAMICA & score ICLabel (1-100 Hz + 50 Hz notch + CAR)
ICA_FIT_L_FREQ: Final[float] = 1.0
ICA_FIT_H_FREQ: Final[float] = 100.0
ICA_METHOD: Final[str] = "jamica"
ICA_MAX_ITER: Final[int] = 2000
ICA_RANDOM_STATE: Final[int] = 42

ICLABEL_EYE_PROB_THRESHOLD: Final[float] = 0.80
ICA_MAX_EYE_COMPONENTS: Final[int] = 3

# Fallback virtual-EOG proxy correlation threshold (used only if mne-icalabel is unavailable)
FALLBACK_EOG_CHANNELS: Final[tuple[str, ...]] = ("Fp1", "Fp2")
FALLBACK_EOG_Z_THRESHOLD: Final[float] = 3.0

# Inter-block break detection threshold (seconds between consecutive trials)
BLOCK_BREAK_MIN_SEC: Final[float] = 10.0

# Stacked before-vs-after channel overlay plot (EEGLAB eegplot style)
OVERLAY_WINDOW_SEC: Final[float] = 5.0
OVERLAY_CHANNELS: Final[tuple[str, ...]] = (
    "Fp1", "AF7", "AF3", "F1", "F3", "F7",
    "Fpz", "Fp2", "AF8", "AF4", "F2", "F4", "F8",
    "Cz", "Oz",
)

# -----------------------------------------------------------------------------
# 4. Epoching, ERPs & Time Binning (Moerel et al., 2025)
# -----------------------------------------------------------------------------
EPOCH_TMIN: Final[float] = -0.2
EPOCH_TMAX: Final[float] = 5.02  # Slight buffer so 5.00 s bin is complete after 256 Hz resampling
BASELINE: Final[tuple[float | None, float]] = (None, 0.0)
BIN_WIDTH_SEC: Final[float] = 0.25
N_BINS_DECISION: Final[int] = 8   # 0.0 - 2.0 s
N_BINS_RESPONSE: Final[int] = 8   # 2.0 - 4.0 s
N_BINS_FEEDBACK: Final[int] = 4   # 4.0 - 5.0 s
N_TOTAL_BINS: Final[int] = N_BINS_DECISION + N_BINS_RESPONSE + N_BINS_FEEDBACK

ERP_PLOT_CHANNEL: Final[str] = "Oz"
TOPOMAP_TIMES: Final[tuple[float, ...]] = (0.00, 0.12, 0.20, 0.35, 0.50)

# Trial phase shading specs: (start_s, end_s, facecolor, label, text_color)
PHASE_SPECS: Final[tuple[tuple[float, float, str, str, str], ...]] = (
    (0.0, 2.0, "#fff3e0", "Decision", "#e65100"),
    (2.0, 4.0, "#ffebee", "Response", "#b71c1c"),
    (4.0, 5.0, "#f3e5f5", "Feedback", "#4a148c"),
)

# -----------------------------------------------------------------------------
# 5. Primary Analysis: Time-Resolved 3-Class Regularized LDA Decoding
# -----------------------------------------------------------------------------
LDA_SHRINKAGE: Final[float] = 0.01
N_CV_FOLDS: Final[int] = 10
N_PSEUDOTRIALS_PER_CLASS_FOLD: Final[int] = 20
TRIALS_PER_PSEUDOTRIAL: Final[int] = 4
N_DECODE_REPEATS: Final[int] = 10           # Repeat pseudotrial sampling to reduce split noise
N_PERMUTATIONS_SINGLE_SUBJ: Final[int] = 100  # Empirical permutation null band for N=1 inference
RANDOM_SEED: Final[int] = 42

# -----------------------------------------------------------------------------
# 6. Extended Analysis: Representational Similarity Analysis (mne-rsa)
# -----------------------------------------------------------------------------
RSA_N_FOLDS: Final[int] = 5
RSA_DATA_METRIC: Final[str] = "correlation"   # Neural RDM distance across 64 EEG channels
RSA_COMPARE_METRIC: Final[str] = "spearman"   # Neural RDM vs. Model RDM comparison
RSA_N_PERMUTATIONS: Final[int] = 200          # Permutation null (state-label shuffling)


@dataclass(frozen=True)
class PairBIDSPaths:
    """Read-only BIDS input file paths for a single hyperscanning pair."""

    participants_tsv: Path
    bdf: Path
    eeg_json: Path
    events_tsv: Path


def validate_player(player: str) -> PlayerId:
    """Validate that player is one of the configured hyperscanning player IDs."""
    if player not in PLAYERS:
        raise ValueError(f"Invalid player {player!r}; expected one of {PLAYERS}.")
    return player  # type: ignore[return-value]


def get_bin_centers() -> np.ndarray:
    """Return the center timestamp (seconds) of each 250 ms decoding/RSA time bin."""
    return np.arange(N_TOTAL_BINS, dtype=np.float64) * BIN_WIDTH_SEC + BIN_WIDTH_SEC / 2.0


def get_pair_paths(pair_id: str) -> PairBIDSPaths:
    """Return read-only BIDS input file paths for a hyperscanning pair."""
    eeg_dir = BIDS_ROOT / pair_id / "eeg"
    return PairBIDSPaths(
        participants_tsv=BIDS_ROOT / "participants.tsv",
        bdf=eeg_dir / f"{pair_id}_task-{TASK_NAME}_eeg.bdf",
        eeg_json=eeg_dir / f"{pair_id}_task-{TASK_NAME}_eeg.json",
        events_tsv=eeg_dir / f"{pair_id}_task-{TASK_NAME}_events.tsv",
    )


def get_pair_deriv_dir(pair_id: str, *, create: bool = False) -> Path:
    """Return the pair-level derivative directory (e.g., split QC & dyad comparisons)."""
    out_dir = DERIV_ROOT / PIPELINE_NAME / pair_id
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_player_deriv_dir(pair_id: str, player: str, *, create: bool = False) -> Path:
    """Return the cached derivative directory for one player."""
    valid_player = validate_player(player)
    out_dir = DERIV_ROOT / PIPELINE_NAME / pair_id / valid_player
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_fig_dir(pair_id: str, player: str, *, create: bool = False) -> Path:
    """Return the figures subfolder for one player."""
    fig_dir = get_player_deriv_dir(pair_id, player, create=create) / "figures"
    if create:
        fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


if __name__ == "__main__":
    print(f"OS: {platform.system()} | Project root: {PROJECT_ROOT}")
    print(f"BIDS root:  {BIDS_ROOT} (exists={BIDS_ROOT.exists()})")
    print(f"Deriv root: {DERIV_ROOT} (exists={DERIV_ROOT.exists()})")
    if BIDS_ROOT.exists():
        subs = sorted(p.name for p in BIDS_ROOT.glob("sub-*") if p.is_dir())
        print(f"Found {len(subs)} BIDS subject folders: {subs[:5]} ... {subs[-3:]}")
