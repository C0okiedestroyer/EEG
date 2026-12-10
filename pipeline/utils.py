"""Shared helper utilities (DRY) imported across pipeline scripts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

import config

RESP_NAMES = {0: "NoResponse", 1: "Rock", 2: "Paper", 3: "Scissors"}
RESP_SHORT = {1: "R", 2: "P", 3: "S"}


def parse_bad_channels(val: Any) -> list[str]:
    """Parse a comma-separated bad-channel cell from participants.tsv."""
    if pd.isna(val) or str(val).strip().lower() in ("", "n/a", "none", "nan"):
        return []
    return [ch.strip() for ch in str(val).split(",") if ch.strip()]


def load_pair_metadata(pair_id: str) -> dict[str, Any]:
    """Load participants.tsv row, bad channels, eeg.json sidecar, and events.tsv."""
    paths = config.get_pair_paths(pair_id)
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required BIDS file ({key}): {p}")

    participants_df = pd.read_csv(paths["participants_tsv"], sep="\t")
    row_df = participants_df.loc[participants_df["participant_id"] == pair_id]
    if len(row_df) != 1:
        raise ValueError(f"Expected 1 row for {pair_id} in participants.tsv, found {len(row_df)}")
    row = row_df.iloc[0]

    bads_by_player = {
        "player1": parse_bad_channels(row["player1_pre_processing_channels_fixed"]),
        "player2": parse_bad_channels(row["player2_pre_processing_channels_fixed"]),
    }

    with open(paths["eeg_json"], "r", encoding="utf-8") as f:
        eeg_sidecar = json.load(f)

    events_df = pd.read_csv(paths["events_tsv"], sep="\t")

    return {
        "paths": paths,
        "participant_row": row.to_dict(),
        "bads_by_player": bads_by_player,
        "eeg_sidecar": eeg_sidecar,
        "events_df": events_df,
    }


def get_box_eeg_channels(ch_names: list[str], box_num: int) -> list[str]:
    """Return the exact 64 BioSemi scalp EEG channels for one amplifier box in A1..B32 order.

    Explicitly ignores peripheral sensors (GSR/Erg/Resp/Plet/Temp/Status) and any extra
    unplugged C/D banks or extra boxes present in pairs like sub-11, sub-13, sub-16.
    """
    pattern = re.compile(rf"^{box_num}-([AB])([1-9]|[12]\d|3[0-2])$")
    matched = []
    for ch in ch_names:
        m = pattern.match(ch)
        if m:
            bank, pin = m.group(1), int(m.group(2))
            matched.append((bank, pin, ch))

    matched.sort(key=lambda item: (item[0], item[1]))
    selected = [item[2] for item in matched]
    if len(selected) != 64:
        raise ValueError(
            f"Expected 64 scalp channels for box {box_num} ({box_num}-A1..{box_num}-B32), "
            f"found {len(selected)}."
        )
    return selected


def build_trial_metadata(events_df: pd.DataFrame, player: str) -> pd.DataFrame:
    """Build complete 480-trial metadata BEFORE any trial dropping.

    Prevents prior-trial labels (own_prev_resp, opp_prev_resp) from shifting if
    any epochs are dropped later.
    """
    meta = events_df.copy().reset_index(drop=True)
    own_col = "player1_resp" if player == "player1" else "player2_resp"
    opp_col = "player2_resp" if player == "player1" else "player1_resp"
    rt_col = "player1_rt" if player == "player1" else "player2_rt"

    meta["own_resp"] = meta[own_col].fillna(0).astype(int)
    meta["opp_resp"] = meta[opp_col].fillna(0).astype(int)
    meta["own_rt"] = meta[rt_col].astype(float)

    # Outcome relative to this player: 1=Draw, 2=Win, 3=Loss
    raw_out = meta["outcome"].fillna(0).astype(int)
    if player == "player1":
        meta["outcome_rel"] = raw_out
    else:
        meta["outcome_rel"] = raw_out.map({0: 0, 1: 1, 2: 3, 3: 2}).fillna(0).astype(int)

    # Block starts (ITI > 10 s; trial 1, 41, 81, ..., 441)
    itis = meta["onset"].diff().fillna(999.0)
    meta["is_block_start"] = itis > config.BLOCK_BREAK_MIN_SEC
    meta["block_num"] = meta["is_block_start"].cumsum().astype(int)

    # Prior-trial labels (set to 0 at block starts so labels never cross breaks)
    meta["own_prev_resp"] = meta["own_resp"].shift(1).fillna(0).astype(int)
    meta["opp_prev_resp"] = meta["opp_resp"].shift(1).fillna(0).astype(int)
    meta["prev_outcome_rel"] = meta["outcome_rel"].shift(1).fillna(0).astype(int)
    meta.loc[meta["is_block_start"], ["own_prev_resp", "opp_prev_resp", "prev_outcome_rel"]] = 0

    # 9-state joint action labels for extended RSA: e.g. "R-P" (Own=Rock, Opp=Paper)
    def _joint_label(o: int, p: int) -> str:
        if o in RESP_SHORT and p in RESP_SHORT:
            return f"{RESP_SHORT[o]}-{RESP_SHORT[p]}"
        return "invalid"

    meta["joint_state"] = [
        _joint_label(o, p) for o, p in zip(meta["own_resp"], meta["opp_resp"])
    ]
    meta["prev_joint_state"] = [
        _joint_label(o, p) for o, p in zip(meta["own_prev_resp"], meta["opp_prev_resp"])
    ]
    return meta


def make_break_annotations(events_df: pd.DataFrame, raw_duration: float) -> mne.Annotations:
    """Create BAD_break annotations covering pre-task, inter-block breaks, and post-task.

    Passing raw_ica with these annotations to ica.fit(..., reject_by_annotation=True)
    restricts JAMICA fitting to active gameplay segments without messy break movements.
    """
    onsets_s = events_df["onset"].to_numpy(dtype=float)
    bad_onsets: list[float] = []
    bad_durations: list[float] = []

    # Pre-task buffer
    first_start = max(0.0, float(onsets_s[0]) - 2.0)
    if first_start > 1.0:
        bad_onsets.append(0.0)
        bad_durations.append(first_start)

    # Inter-block breaks (leave 1.5 s margin around block end/start)
    for i in range(len(onsets_s) - 1):
        gap = onsets_s[i + 1] - onsets_s[i]
        if gap > config.BLOCK_BREAK_MIN_SEC:
            b_start = float(onsets_s[i]) + 5.5
            b_end = float(onsets_s[i + 1]) - 1.5
            if b_end > b_start:
                bad_onsets.append(b_start)
                bad_durations.append(b_end - b_start)

    # Post-task buffer
    last_end = float(onsets_s[-1]) + 6.0
    if raw_duration - last_end > 1.0:
        bad_onsets.append(last_end)
        bad_durations.append(raw_duration - last_end)

    return mne.Annotations(
        onset=bad_onsets,
        duration=bad_durations,
        description=["BAD_break"] * len(bad_onsets),
    )


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Save a JSON log with clean formatting and NumPy-safe serialization."""
    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return str(obj)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_default)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
