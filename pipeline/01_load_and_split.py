"""Step 01: Load one hyperscanning BDF pair and strictly split into Player 1 & Player 2.

Addresses Prof. Ehinger's Milestone 2 feedback:
- Splits the combined 128+ channel BioSemi BDF into two strictly separate 64-ch
  MNE Raw objects BEFORE any referencing, interpolation, or ICA.
- Applies the box-to-player mapping verified in the authors' step1_preprocessing.m
  (Box 2-A/B -> player1, Box 1-A/B -> player2).
- Maps each player to the canonical 'biosemi64' montage (64/64 verified coordinates).
- Marks bad channels from participants.tsv and generates a raw vs. detrended/CAR QC
  figure explaining why one player looked visually flatter on a shared raw scale.

Usage:
    python pipeline/01_load_and_split.py --pair sub-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

# Allow running directly as `python pipeline/01_load_and_split.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.utils import (
    get_box_eeg_channels,
    load_pair_metadata,
    save_json,
)

mne.set_log_level("WARNING")


def load_data(pair_id: str) -> tuple[mne.io.BaseRaw, dict]:
    """Open the raw BDF header lazily (preload=False) and load BIDS metadata."""
    meta = load_pair_metadata(pair_id)
    bdf_path = meta["paths"]["bdf"]
    raw_hdr = mne.io.read_raw_bdf(bdf_path, preload=False, verbose="ERROR")
    return raw_hdr, meta


def split_single_player(
    raw_hdr: mne.io.BaseRaw,
    player: str,
    bad_channels: list[str],
    line_freq: float,
) -> tuple[mne.io.BaseRaw, dict]:
    """Isolate one player's 64 scalp channels, rename to biosemi64, and attach montage."""
    box_num = config.BOX_NUM_FOR_PLAYER[player]
    box_chs = get_box_eeg_channels(raw_hdr.ch_names, box_num)

    # Load ONLY this player's 64 channels into RAM
    raw_p = raw_hdr.copy().pick(box_chs)
    raw_p.load_data()

    # Map BioSemi pin labels (A1..A32, B1..B32) to standard 10-20 biosemi64 names
    montage = mne.channels.make_standard_montage("biosemi64")
    rename_map = dict(zip(box_chs, montage.ch_names))
    raw_p.rename_channels(rename_map)
    raw_p.set_channel_types({ch: "eeg" for ch in raw_p.ch_names})
    raw_p.set_montage(montage, on_missing="raise")
    raw_p.info["line_freq"] = float(line_freq)

    # Verify 64/64 EEG digitization points exist
    eeg_dig_count = sum(
        1 for d in (raw_p.info["dig"] or []) if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_EEG
    )
    if eeg_dig_count != 64:
        raise RuntimeError(f"{player}: expected 64 EEG dig points, found {eeg_dig_count}")

    # Mark bad channels from participants.tsv (interpolated in Step 02 before CAR)
    valid_bads = [ch for ch in bad_channels if ch in raw_p.ch_names]
    raw_p.info["bads"] = valid_bads

    # Quick RMS check (raw vs. detrended/CAR on a 30 s active snippet) to verify signal health
    snippet = raw_p.get_data(tmin=35.0, tmax=min(65.0, float(raw_p.times[-1]))) * 1e6  # uV
    raw_std_med = float(np.median(np.std(snippet, axis=1)))
    detrended = snippet - snippet.mean(axis=1, keepdims=True)
    car_snippet = detrended - detrended.mean(axis=0, keepdims=True)
    car_std_med = float(np.median(np.std(car_snippet, axis=1)))

    stats = {
        "player": player,
        "biosemi_box": box_num,
        "source_channels_range": f"{box_chs[0]}..{box_chs[-1]}",
        "n_channels": len(raw_p.ch_names),
        "sfreq": float(raw_p.info["sfreq"]),
        "duration_min": round(float(raw_p.n_times / raw_p.info["sfreq"] / 60.0), 2),
        "n_dig_eeg": eeg_dig_count,
        "bads_from_participants_tsv": valid_bads,
        "median_raw_std_uv_30s": round(raw_std_med, 2),
        "median_car_std_uv_30s": round(car_std_med, 2),
    }
    return raw_p, stats


def plot_split_diagnostics(
    pair_id: str,
    raw_by_player: dict[str, mne.io.BaseRaw],
    stats_by_player: dict[str, dict],
) -> Path:
    """Plot side-by-side sensor montages and PSDs for both players (checks M2 'flat' question)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for col_idx, player in enumerate(["player1", "player2"]):
        raw_p = raw_by_player[player]
        st = stats_by_player[player]

        # Top row: 2D sensor layout (bad channels highlighted in red)
        raw_p.plot_sensors(show_names=True, axes=axes[0, col_idx], show=False)
        axes[0, col_idx].set_title(
            f"{pair_id} {player} (Box {st['biosemi_box']}) — Bads: {st['bads_from_participants_tsv'] or 'None'}"
        )

        # Bottom row: Welch PSD on a 60 s active snippet (shows healthy 1/f + alpha in BOTH players)
        seg = raw_p.copy().crop(tmin=35.0, tmax=min(95.0, float(raw_p.times[-1])))
        seg.set_eeg_reference("average", projection=False, verbose=False)
        psd = seg.compute_psd(method="welch", fmin=0.5, fmax=80.0, n_fft=2048, verbose=False)
        psd_data, freqs = psd.get_data(return_freqs=True)
        psd_db = 10.0 * np.log10(psd_data * 1e12 + 1e-20)
        axes[1, col_idx].plot(freqs, psd_db.T, color="steelblue", alpha=0.25, lw=0.7)
        axes[1, col_idx].plot(freqs, psd_db.mean(axis=0), color="navy", lw=2.0, label="Mean across 64 ch")
        axes[1, col_idx].axvline(50.0, color="crimson", ls="--", lw=1.0, alpha=0.7, label="50 Hz mains")
        axes[1, col_idx].set_xlabel("Frequency (Hz)")
        axes[1, col_idx].set_ylabel("Power (dB re 1 uV^2/Hz)")
        axes[1, col_idx].set_title(
            f"{player} Active PSD (after CAR) | Median CAR SD = {st['median_car_std_uv_30s']} uV"
        )
        axes[1, col_idx].legend(loc="upper right", fontsize=8)
        axes[1, col_idx].grid(True, alpha=0.3)

    fig.suptitle(f"{pair_id}: Strict Hyperscanning Split & Signal Health Check", fontsize=13, y=0.98)
    fig.tight_layout()
    out_fig = config.get_pair_deriv_dir(pair_id) / f"{pair_id}_01_split_qc.png"
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    return out_fig


def save_data(
    pair_id: str,
    raw_by_player: dict[str, mne.io.BaseRaw],
    stats_by_player: dict[str, dict],
    meta: dict,
    qc_fig_path: Path,
) -> None:
    """Save separated per-player raw FIF files and JSON QC log."""
    for player, raw_p in raw_by_player.items():
        p_dir = config.get_player_deriv_dir(pair_id, player)
        fif_path = p_dir / f"{pair_id}_{player}_split_raw.fif"
        raw_p.save(fif_path, overwrite=True, verbose=False)
        save_json(stats_by_player[player], p_dir / "01_split_qc.json")
        print(f"  Saved {fif_path} ({stats_by_player[player]['n_channels']} ch, bads={raw_p.info['bads']})")

    # Also save pair-level summary
    pair_qc = {
        "pair_id": pair_id,
        "bdf_file": str(meta["paths"]["bdf"]),
        "swap_box_to_player": config.SWAP_BOX_TO_PLAYER,
        "players": stats_by_player,
        "qc_figure": str(qc_fig_path),
    }
    save_json(pair_qc, config.get_pair_deriv_dir(pair_id) / "01_pair_split_qc.json")


def run(pair_id: str) -> None:
    print(f"[Step 01] Loading & splitting hyperscanning pair {pair_id} ...")
    raw_hdr, meta = load_data(pair_id)
    line_freq = float(meta["eeg_sidecar"].get("PowerLineFrequency", config.LINE_FREQ))

    raw_by_player: dict[str, mne.io.BaseRaw] = {}
    stats_by_player: dict[str, dict] = {}
    for player in ["player1", "player2"]:
        raw_p, st = split_single_player(
            raw_hdr=raw_hdr,
            player=player,
            bad_channels=meta["bads_by_player"][player],
            line_freq=line_freq,
        )
        raw_by_player[player] = raw_p
        stats_by_player[player] = st

    qc_fig = plot_split_diagnostics(pair_id, raw_by_player, stats_by_player)
    save_data(pair_id, raw_by_player, stats_by_player, meta, qc_fig)
    print(f"[Step 01] Done for {pair_id}. QC plot: {qc_fig}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 01: Split hyperscanning BDF into player1 & player2.")
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0], help="BIDS pair ID (e.g. sub-01)")
    args = parser.parse_args()
    run(args.pair)
