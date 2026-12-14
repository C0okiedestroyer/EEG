"""Shared BIDS I/O, metadata, signal-health, plotting, and logging helpers."""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd

import config

RESP_NAMES: Final[MappingProxyType[int, str]] = MappingProxyType(
    {0: "NoResponse", 1: "Rock", 2: "Paper", 3: "Scissors"}
)
RESP_SHORT: Final[MappingProxyType[int, str]] = MappingProxyType({1: "R", 2: "P", 3: "S"})

_MISSING_TOKENS: Final[frozenset[str]] = frozenset({"", "n/a", "na", "none", "nan"})


@dataclass(frozen=True)
class PairMetadata:
    """Validated BIDS metadata loaded for one hyperscanning pair."""

    pair_id: str
    paths: config.PairBIDSPaths
    participant_row: dict[str, Any]
    bads_by_player: dict[config.PlayerId, list[str]]
    eeg_sidecar: dict[str, Any]
    events_df: pd.DataFrame


@dataclass(frozen=True)
class MatchSummary:
    """Overall Rock-Paper-Scissors match outcome summary for a dyad."""

    p1_wins: int
    p2_wins: int
    draws: int
    n_trials: int

    def wins(self, player: config.PlayerId) -> int:
        return self.p1_wins if player == "player1" else self.p2_wins

    def role(self, player: config.PlayerId) -> str:
        if self.p1_wins == self.p2_wins:
            return "Tie"
        p1_is_winner = self.p1_wins > self.p2_wins
        if (player == "player1" and p1_is_winner) or (player == "player2" and not p1_is_winner):
            return "Winner"
        return "Loser"


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure clean stdout logging for the `pipeline` package (safe to call repeatedly)."""
    pkg_logger = logging.getLogger("pipeline")
    pkg_logger.setLevel(level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False
    return pkg_logger


def parse_bad_channels(val: Any) -> list[str]:
    """Parse a comma-separated bad-channel cell from participants.tsv."""
    if pd.isna(val):
        return []
    text = str(val).strip()
    if text.lower() in _MISSING_TOKENS:
        return []
    return [ch.strip() for ch in text.split(",") if ch.strip()]


def load_pair_metadata(pair_id: str) -> PairMetadata:
    """Load participants.tsv row, bad channels, eeg.json sidecar, and events.tsv."""
    paths = config.get_pair_paths(pair_id)
    for field_name, path in (
        ("participants_tsv", paths.participants_tsv),
        ("bdf", paths.bdf),
        ("eeg_json", paths.eeg_json),
        ("events_tsv", paths.events_tsv),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing required BIDS file ({field_name}): {path}")

    participants_df = pd.read_csv(paths.participants_tsv, sep="\t")
    row_df = participants_df.loc[participants_df["participant_id"] == pair_id]
    if len(row_df) != 1:
        raise ValueError(f"Expected 1 row for {pair_id} in participants.tsv, found {len(row_df)}.")
    row = row_df.iloc[0]

    bads_by_player: dict[config.PlayerId, list[str]] = {
        "player1": parse_bad_channels(row["player1_pre_processing_channels_fixed"]),
        "player2": parse_bad_channels(row["player2_pre_processing_channels_fixed"]),
    }

    eeg_sidecar = json.loads(paths.eeg_json.read_text(encoding="utf-8"))
    events_df = pd.read_csv(paths.events_tsv, sep="\t")

    return PairMetadata(
        pair_id=pair_id,
        paths=paths,
        participant_row=row.to_dict(),
        bads_by_player=bads_by_player,
        eeg_sidecar=eeg_sidecar,
        events_df=events_df,
    )


def summarize_match(events_df: pd.DataFrame) -> MatchSummary:
    """Compute overall Player 1 wins, Player 2 wins, and draws from events.tsv."""
    outcomes = events_df["outcome"].fillna(0).astype(int)
    return MatchSummary(
        p1_wins=int((outcomes == 2).sum()),
        p2_wins=int((outcomes == 3).sum()),
        draws=int((outcomes == 1).sum()),
        n_trials=len(events_df),
    )


def get_box_eeg_channels(ch_names: Sequence[str], box_num: int) -> list[str]:
    """Return the exact 64 BioSemi scalp EEG channels for one amplifier box in A1..B32 order.

    Explicitly ignores peripheral sensors (GSR/Erg/Resp/Plet/Temp/Status) and any extra
    unplugged C/D banks or extra boxes present in pairs like sub-11, sub-13, sub-16.
    """
    pattern = re.compile(rf"^{box_num}-([AB])([1-9]|[12]\d|3[0-2])$")
    matched: list[tuple[str, int, str]] = []
    for ch in ch_names:
        match = pattern.match(ch)
        if match:
            matched.append((match.group(1), int(match.group(2)), ch))

    matched.sort(key=lambda item: (item[0], item[1]))
    selected = [item[2] for item in matched]
    if len(selected) != 64:
        raise ValueError(
            f"Expected 64 scalp channels for box {box_num} ({box_num}-A1..{box_num}-B32), "
            f"found {len(selected)}."
        )
    return selected


def build_trial_metadata(events_df: pd.DataFrame, player: config.PlayerId) -> pd.DataFrame:
    """Build complete 480-trial metadata BEFORE any trial dropping.

    Prevents prior-trial labels (own_prev_resp, opp_prev_resp) from shifting if
    any epochs are dropped later.
    """
    valid_player = config.validate_player(player)
    meta = events_df.copy().reset_index(drop=True)
    own_col = "player1_resp" if valid_player == "player1" else "player2_resp"
    opp_col = "player2_resp" if valid_player == "player1" else "player1_resp"
    rt_col = "player1_rt" if valid_player == "player1" else "player2_rt"

    meta["own_resp"] = meta[own_col].fillna(0).astype(int)
    meta["opp_resp"] = meta[opp_col].fillna(0).astype(int)
    meta["own_rt"] = meta[rt_col].astype(float)

    # Outcome relative to this player: 1=Draw, 2=Win, 3=Loss
    raw_outcome = meta["outcome"].fillna(0).astype(int)
    if valid_player == "player1":
        meta["outcome_rel"] = raw_outcome
    else:
        meta["outcome_rel"] = raw_outcome.map({0: 0, 1: 1, 2: 3, 3: 2}).fillna(0).astype(int)

    # Block starts (ITI > 10 s; trials 1, 41, 81, ..., 441)
    itis = meta["onset"].diff().fillna(999.0)
    meta["is_block_start"] = itis > config.BLOCK_BREAK_MIN_SEC
    meta["block_num"] = meta["is_block_start"].cumsum().astype(int)

    # Prior-trial labels (zeroed at block starts so labels never cross inter-block breaks)
    meta["own_prev_resp"] = meta["own_resp"].shift(1).fillna(0).astype(int)
    meta["opp_prev_resp"] = meta["opp_resp"].shift(1).fillna(0).astype(int)
    meta["prev_outcome_rel"] = meta["outcome_rel"].shift(1).fillna(0).astype(int)
    meta.loc[meta["is_block_start"], ["own_prev_resp", "opp_prev_resp", "prev_outcome_rel"]] = 0

    # 9-state joint action labels for extended RSA: e.g. "R-P" (Own=Rock, Opp=Paper)
    meta["joint_state"] = [
        f"{RESP_SHORT[o]}-{RESP_SHORT[p]}" if (o in RESP_SHORT and p in RESP_SHORT) else "invalid"
        for o, p in zip(meta["own_resp"], meta["opp_resp"])
    ]
    meta["prev_joint_state"] = [
        f"{RESP_SHORT[o]}-{RESP_SHORT[p]}" if (o in RESP_SHORT and p in RESP_SHORT) else "invalid"
        for o, p in zip(meta["own_prev_resp"], meta["opp_prev_resp"])
    ]
    return meta


def make_break_annotations(events_df: pd.DataFrame, raw_duration: float) -> Any:
    """Create BAD_break annotations covering pre-task, inter-block breaks, and post-task.

    Passing raw_ica with these annotations to JAMICA restricts fitting to active gameplay
    segments without messy inter-block break movements.
    """
    import mne

    onsets_s = events_df["onset"].to_numpy(dtype=float)
    bad_onsets: list[float] = []
    bad_durations: list[float] = []

    first_start = max(0.0, float(onsets_s[0]) - 2.0)
    if first_start > 1.0:
        bad_onsets.append(0.0)
        bad_durations.append(first_start)

    for idx in range(len(onsets_s) - 1):
        if onsets_s[idx + 1] - onsets_s[idx] > config.BLOCK_BREAK_MIN_SEC:
            break_start = float(onsets_s[idx]) + 5.5
            break_end = float(onsets_s[idx + 1]) - 1.5
            if break_end > break_start:
                bad_onsets.append(break_start)
                bad_durations.append(break_end - break_start)

    last_end = float(onsets_s[-1]) + 6.0
    if raw_duration - last_end > 1.0:
        bad_onsets.append(last_end)
        bad_durations.append(raw_duration - last_end)

    return mne.Annotations(
        onset=bad_onsets,
        duration=bad_durations,
        description=["BAD_break"] * len(bad_onsets),
    )


def power_to_db_uv(psd_v2_hz: np.ndarray) -> np.ndarray:
    """Convert power spectral density from V^2/Hz to dB relative to 1 uV^2/Hz."""
    return 10.0 * np.log10(np.asarray(psd_v2_hz, dtype=np.float64) * 1e12 + 1e-20)


def add_phase_shading(ax: Any, *, label_y: float | None = None) -> None:
    """Shade Decision/Response/Feedback phases and draw vertical phase boundary lines."""
    for start_s, end_s, facecolor, label, text_color in config.PHASE_SPECS:
        ax.axvspan(start_s, end_s, color=facecolor, alpha=0.55)
        if label_y is not None:
            ax.text(
                0.5 * (start_s + end_s),
                label_y,
                label,
                ha="center",
                fontsize=8,
                color=text_color,
            )
    ax.axvline(2.0, color="gray", ls="--", lw=0.9)
    ax.axvline(4.0, color="gray", ls="--", lw=0.9)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Serialize a dictionary to a UTF-8 JSON file, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default),
        encoding="utf-8",
    )


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file into a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))
