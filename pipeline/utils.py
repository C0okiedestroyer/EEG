import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import mne
import numpy as np
import pandas as pd

import config

RESP_NAMES = {0: "NoResponse", 1: "Rock", 2: "Paper", 3: "Scissors"}
RESP_SHORT = {1: "R", 2: "P", 3: "S"}
PHASE_LABELS = "Decision 0 to 2 s      Response 2 to 4 s (shaded)      Feedback 4 to 5 s"
PHASE_STYLE = (
    ("Decision", "#fff3e0", "#e65100"),
    ("Response", "#ffebee", "#b71c1c"),
    ("Feedback", "#f3e5f5", "#4a148c"),
)

SMALL_ARCHIVE_BYTES = 2_000_000
METADATA_KEYS = ("rows", "author_rows", "components", "recipe", "copied_ns", "bin_centers")


def parse_bad_channels(val):
    """Parse a comma-separated bad-channel string from participants.tsv into a list."""
    if pd.isna(val):
        return []
    text = str(val).strip()
    if text.lower() in {"", "n/a", "na", "none", "nan"}:
        return []
    return [ch.strip() for ch in text.split(",") if ch.strip()]


def load_events(pair_id):
    """Load the BIDS events table for a participant pair."""
    return pd.read_csv(config.get_pair_paths(pair_id)["events_tsv"], sep="\t")


def player_bads(pair_id):
    """Read only this pair's bad channels. Edits to other pairs are unrelated."""
    participants = pd.read_csv(config.get_pair_paths(pair_id)["participants_tsv"], sep="\t")
    rows = participants.loc[participants["participant_id"] == pair_id]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 row for {pair_id} in participants.tsv, found {len(rows)}.")
    return {
        p: parse_bad_channels(rows.iloc[0][f"{p}_pre_processing_channels_fixed"])
        for p in config.PLAYERS
    }


def load_pair_metadata(pair_id):
    """Load BIDS file paths, bad channels, and events for a pair."""
    paths = config.get_pair_paths(pair_id)
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing BIDS file: {path}")

    return {
        "paths": paths,
        "bads_by_player": player_bads(pair_id),
        "events_df": pd.read_csv(paths["events_tsv"], sep="\t"),
    }


def summarize_match(events_df):
    """Count wins, draws, and Winner/Loser roles from a pair's events table."""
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
        "roles": roles,
    }


def get_box_eeg_channels(ch_names, box_num):
    """Return the 64 scalp channel names (banks A and B) for one BioSemi amplifier box."""
    ch_set = set(ch_names)
    expected = [f"{box_num}-{bank}{i}" for bank in ("A", "B") for i in range(1, 33)]
    missing = [ch for ch in expected if ch not in ch_set]
    if missing:
        raise ValueError(f"Box {box_num} missing {len(missing)} scalp channels: {missing[:5]}")
    return expected


def build_trial_metadata(events_df, player):
    """Build per-trial response, previous-response, and joint-state labels before filtering invalid trials."""
    meta = events_df.copy().reset_index(drop=True)
    own_col, opp_col = ("player1_resp", "player2_resp") if player == "player1" else ("player2_resp", "player1_resp")

    meta["own_resp"] = meta[own_col].fillna(0).astype(int)
    meta["opp_resp"] = meta[opp_col].fillna(0).astype(int)
    meta["is_block_start"] = meta["onset"].diff().fillna(999.0) > config.BLOCK_BREAK_MIN_SEC
    # Keep two adjacent blocks together, even if a trial is rejected later.
    meta["block_fold"] = (meta["is_block_start"].cumsum() - 1) // 2

    meta["own_prev_resp"] = meta["own_resp"].shift(1).fillna(0).astype(int)
    meta["opp_prev_resp"] = meta["opp_resp"].shift(1).fillna(0).astype(int)
    meta.loc[meta["is_block_start"], ["own_prev_resp", "opp_prev_resp"]] = 0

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
    """Mark pre-task, post-task, and inter-block breaks as BAD_break annotations."""
    onsets = events_df["onset"].to_numpy(dtype=float)
    bad_onsets = []
    bad_durations = []

    if onsets[0] > 3.0:
        bad_onsets.append(0.0)
        bad_durations.append(onsets[0] - 2.0)

    for i in range(len(onsets) - 1):
        if onsets[i + 1] - onsets[i] > config.BLOCK_BREAK_MIN_SEC:
            start = onsets[i] + 5.5
            end = onsets[i + 1] - 1.5
            if end > start:
                bad_onsets.append(start)
                bad_durations.append(end - start)

    last_end = onsets[-1] + 6.0
    if raw_duration - last_end > 1.0:
        bad_onsets.append(last_end)
        bad_durations.append(raw_duration - last_end)

    return mne.Annotations(bad_onsets, bad_durations, ["BAD_break"] * len(bad_onsets))


def power_to_db_uv(psd_v2_hz):
    """Convert power spectral density from V^2/Hz to dB relative to 1 uV^2/Hz."""
    return 10.0 * np.log10(np.asarray(psd_v2_hz, dtype=float) * 1e12 + 1e-20)


def format_bf(value):
    if pd.isna(value):
        return "—"
    if value >= 100:
        return f"{value:,.0f}"
    return f"{value:.2f}" if value >= 1 else f"{value:.3g}"


def add_phase_shading(ax, label_y=None):
    """Shade the Decision, Response, and Feedback intervals on a time-series axis."""
    for label, facecolor, text_color in PHASE_STYLE:
        start_s, end_s = config.PHASES[label]
        ax.axvspan(start_s, end_s, color=facecolor, alpha=0.55)
        if label_y is not None:
            ax.text(0.5 * (start_s + end_s), label_y, label, ha="center", fontsize=8, color=text_color)
    for boundary in (config.PHASES["Response"][0], config.PHASES["Feedback"][0]):
        ax.axvline(boundary, color="gray", ls="--", lw=0.9)


def style_time_axis(ax, title, chance):
    """Use the same phase shading and reference line on every five-second curve."""
    ax.axvspan(*config.PHASES["Response"], color="#edf1f5", zorder=-1)
    ax.axhline(chance, ls=":", lw=1, color="0.35")
    ax.set(title=title, xlim=(0, 5), xticks=range(6))
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)


# Only these settings were implicit in the original saved analyses.
ORIGINAL_WINDOWS = dict(
    bins_per_phase=[8, 8, 4],
    bin_width_sec=0.25,
    resample_sfreq=256,
    break_sec=6,
    history="before_rejection_within_block",
)


def window_settings():
    return dict(
        bins_per_phase=config.bin_counts(),
        bin_width_sec=config.BIN_WIDTH_SEC,
        resample_sfreq=config.RESAMPLE_SFREQ,
        break_sec=config.BLOCK_BREAK_MIN_SEC,
        history="before_rejection_within_block",
    )


def cache_reason(inputs, outputs, *, qc=None, settings=None, legacy=None):
    """Return the first reason to rerun, or None when the saved step is current."""
    for path in [*inputs, *outputs]:
        if not path.is_file() or not path.stat().st_size:
            return f"Missing or empty {path.name}"
    for source in inputs:
        if any(source.stat().st_mtime_ns > out.stat().st_mtime_ns for out in outputs):
            return f"Updated {source.name}"
    if qc is not None:
        try:
            saved = load_json(qc)
        except (OSError, ValueError):
            return f"Cannot read {qc.name}"
        if not isinstance(saved, dict):
            return f"Invalid {qc.name}"
        for key, value in settings.items():
            if saved.get(key, (legacy or {}).get(key)) != value:
                return f"Changed {key}"
    return None


ARCHIVE_ERRORS = (OSError, ValueError, EOFError, BadZipFile, ZlibError, KeyError, TypeError)


@lru_cache(maxsize=512)
def _check_arrays(path, modified, size, keys):
    """Validate ZIP structure and requested keys; fully decompress small archives."""
    try:
        with ZipFile(path) as zf:
            names = set(zf.namelist())
            for key in keys:
                entry = f"{key}.npy"
                if entry not in names:
                    return f"Missing {key} in {path.name}"
                if zf.getinfo(entry).file_size == 0:
                    return f"Empty {key} in {path.name}"
        with np.load(path) as arrays:
            if size <= SMALL_ARCHIVE_BYTES:
                for key in arrays.files:
                    arrays[key]  # Force decompression and checksum verification.
            else:
                for key in METADATA_KEYS:
                    if key in arrays:
                        arrays[key]
    except ARCHIVE_ERRORS:
        return f"Cannot read {path.name}"
    return None


def archive_reason(path, keys):
    if not path.is_file():
        return f"Missing {path.name}"
    stat = path.stat()
    return _check_arrays(path, stat.st_mtime_ns, stat.st_size, tuple(keys))


def save_npz(path, *, compressed=True, **arrays):
    """Keep the previous archive until the entire new one is on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    save = np.savez_compressed if compressed else np.savez
    try:
        with tmp.open("wb") as stream:
            save(stream, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(payload, path):
    """Write a Python dictionary or list atomically to a formatted JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_json(path):
    """Read and parse a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def run_step_isolated(module_name, pair_id, player, **kwargs):
    """Run one pipeline step in a fresh Python subprocess so all CPU and GPU memory is freed afterward."""
    # The kernel may have changed a setting since config.py was imported.
    settings = {
        key: value
        for key, value in vars(config).items()
        if key.isupper() and isinstance(value, (float, int, str, tuple, dict))
    }
    code = (
        f"import config\nvars(config).update({settings!r})\n"
        f"from pipeline import {module_name}\n"
        f"{module_name}.run({pair_id!r}, {player!r}, **{kwargs!r})"
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["RPS_BIDS_ROOT"] = str(config.BIDS_ROOT.resolve())
    env["RPS_DERIV_ROOT"] = str(config.DERIV_ROOT.resolve())
    env["RPS_AUTHOR_MODE"] = "1" if config.AUTHOR_MODE else "0"
    for var in config.THREAD_ENV_VARS:
        env[var] = "1"
    result = subprocess.run(
        [sys.executable, "-u", "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.returncode:
        detail = result.stderr or result.stdout or f"Exit code {result.returncode}"
        raise RuntimeError(f"{module_name} failed for {pair_id}/{player}.\n{detail[-3000:]}")
