import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

import config

RESP_NAMES = {0: "NoResponse", 1: "Rock", 2: "Paper", 3: "Scissors"}
RESP_SHORT = {1: "R", 2: "P", 3: "S"}
PHASES = (
    (0.0, 2.0, "#fff3e0", "Decision", "#e65100"),
    (2.0, 4.0, "#ffebee", "Response", "#b71c1c"),
    (4.0, 5.0, "#f3e5f5", "Feedback", "#4a148c"),
)


def parse_bad_channels(val):
    if pd.isna(val):
        return []
    text = str(val).strip()
    if text.lower() in {"", "n/a", "na", "none", "nan"}:
        return []
    return [ch.strip() for ch in text.split(",") if ch.strip()]


def load_pair_metadata(pair_id):
    paths = config.get_pair_paths(pair_id)
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing BIDS file: {path}")

    participants = pd.read_csv(paths["participants_tsv"], sep="\t")
    rows = participants.loc[participants["participant_id"] == pair_id]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 row for {pair_id} in participants.tsv, found {len(rows)}.")
    row = rows.iloc[0]

    return {
        "pair_id": pair_id,
        "paths": paths,
        "bads_by_player": {
            "player1": parse_bad_channels(row["player1_pre_processing_channels_fixed"]),
            "player2": parse_bad_channels(row["player2_pre_processing_channels_fixed"]),
        },
        "eeg_sidecar": json.loads(paths["eeg_json"].read_text(encoding="utf-8")),
        "events_df": pd.read_csv(paths["events_tsv"], sep="\t"),
    }


def summarize_match(events_df):
    outcomes = events_df["outcome"].fillna(0).astype(int)
    p1_wins = int((outcomes == 2).sum())
    p2_wins = int((outcomes == 3).sum())
    draws = int((outcomes == 1).sum())

    if p1_wins == p2_wins:
        roles = {"player1": "Tie", "player2": "Tie"}
    elif p1_wins > p2_wins:
        roles = {"player1": "Winner", "player2": "Loser"}
    else:
        roles = {"player1": "Loser", "player2": "Winner"}

    return {
        "p1_wins": p1_wins,
        "p2_wins": p2_wins,
        "draws": draws,
        "wins": {"player1": p1_wins, "player2": p2_wins},
        "roles": roles,
    }


def get_box_eeg_channels(ch_names, box_num):
    # Picking A and B banks skips peripheral sensors and unplugged C and D banks in sub-11, sub-13, and sub-16.
    ch_set = set(ch_names)
    expected = [f"{box_num}-{bank}{i}" for bank in ("A", "B") for i in range(1, 33)]
    missing = [ch for ch in expected if ch not in ch_set]
    if missing:
        raise ValueError(f"Box {box_num} missing {len(missing)} scalp channels: {missing[:5]}")
    return expected


def build_trial_metadata(events_df, player):
    # Compute prior-trial labels before epoch rejection so indices do not shift.
    meta = events_df.copy().reset_index(drop=True)
    own_col = "player1_resp" if player == "player1" else "player2_resp"
    opp_col = "player2_resp" if player == "player1" else "player1_resp"
    rt_col = "player1_rt" if player == "player1" else "player2_rt"

    meta["own_resp"] = meta[own_col].fillna(0).astype(int)
    meta["opp_resp"] = meta[opp_col].fillna(0).astype(int)
    meta["own_rt"] = meta[rt_col].astype(float)

    raw_outcome = meta["outcome"].fillna(0).astype(int)
    if player == "player1":
        meta["outcome_rel"] = raw_outcome
    else:
        meta["outcome_rel"] = raw_outcome.map({0: 0, 1: 1, 2: 3, 3: 2}).fillna(0).astype(int)

    meta["is_block_start"] = meta["onset"].diff().fillna(999.0) > config.BLOCK_BREAK_MIN_SEC
    meta["block_num"] = meta["is_block_start"].cumsum().astype(int)

    meta["own_prev_resp"] = meta["own_resp"].shift(1).fillna(0).astype(int)
    meta["opp_prev_resp"] = meta["opp_resp"].shift(1).fillna(0).astype(int)
    meta["prev_outcome_rel"] = meta["outcome_rel"].shift(1).fillna(0).astype(int)
    meta.loc[meta["is_block_start"], ["own_prev_resp", "opp_prev_resp", "prev_outcome_rel"]] = 0

    meta["joint_state"] = [
        f"{RESP_SHORT[o]}-{RESP_SHORT[p]}" if (o in RESP_SHORT and p in RESP_SHORT) else "invalid"
        for o, p in zip(meta["own_resp"], meta["opp_resp"])
    ]
    meta["prev_joint_state"] = [
        f"{RESP_SHORT[o]}-{RESP_SHORT[p]}" if (o in RESP_SHORT and p in RESP_SHORT) else "invalid"
        for o, p in zip(meta["own_prev_resp"], meta["opp_prev_resp"])
    ]
    return meta


def make_break_annotations(events_df, raw_duration):
    onsets = events_df["onset"].to_numpy(dtype=float)
    bad_onsets = []
    bad_durations = []

    first_start = max(0.0, float(onsets[0]) - 2.0)
    if first_start > 1.0:
        bad_onsets.append(0.0)
        bad_durations.append(first_start)

    for i in range(len(onsets) - 1):
        if onsets[i + 1] - onsets[i] > config.BLOCK_BREAK_MIN_SEC:
            start = float(onsets[i]) + 5.5
            end = float(onsets[i + 1]) - 1.5
            if end > start:
                bad_onsets.append(start)
                bad_durations.append(end - start)

    last_end = float(onsets[-1]) + 6.0
    if raw_duration - last_end > 1.0:
        bad_onsets.append(last_end)
        bad_durations.append(raw_duration - last_end)

    return mne.Annotations(bad_onsets, bad_durations, ["BAD_break"] * len(bad_onsets))


def power_to_db_uv(psd_v2_hz):
    return 10.0 * np.log10(np.asarray(psd_v2_hz, dtype=float) * 1e12 + 1e-20)


def add_phase_shading(ax, label_y=None):
    for start_s, end_s, facecolor, label, text_color in PHASES:
        ax.axvspan(start_s, end_s, color=facecolor, alpha=0.55)
        if label_y is not None:
            ax.text(0.5 * (start_s + end_s), label_y, label, ha="center", fontsize=8, color=text_color)
    ax.axvline(2.0, color="gray", ls="--", lw=0.9)
    ax.axvline(4.0, color="gray", ls="--", lw=0.9)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def save_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
