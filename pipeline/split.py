"""Step 01: Load one hyperscanning BDF pair and strictly split into Player 1 & Player 2.

Usage (notebook):
    from pipeline import split
    split.run("sub-01")

Usage (CLI):
    python -m pipeline.split --pair sub-01
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mne
import numpy as np

import config
from pipeline.utils import (
    PairMetadata,
    configure_logging,
    get_box_eeg_channels,
    load_json,
    load_pair_metadata,
    power_to_db_uv,
    save_json,
)

logger = logging.getLogger(__name__)


def _snippet_bounds(raw: mne.io.BaseRaw, duration_sec: float) -> tuple[float, float]:
    """Return safe (tmin, tmax) bounds inside the recording for quick QC snippets."""
    total_dur = float(raw.times[-1])
    tmin = min(config.QC_SNIPPET_START_SEC, max(0.0, total_dur - duration_sec))
    tmax = min(tmin + duration_sec, total_dur)
    return tmin, tmax


def load_data(pair_id: str) -> tuple[mne.io.BaseRaw, PairMetadata]:
    """Load BIDS metadata and raw BDF header without preloading all channels into RAM."""
    meta = load_pair_metadata(pair_id)
    raw_hdr = mne.io.read_raw_bdf(meta.paths.bdf, preload=False, verbose="ERROR")
    return raw_hdr, meta


def split_single_player(
    raw_hdr: mne.io.BaseRaw,
    player: config.PlayerId,
    bad_channels: list[str],
    line_freq: float,
) -> tuple[mne.io.BaseRaw, dict[str, Any]]:
    """Isolate one player's 64 scalp channels, rename to biosemi64, and attach montage."""
    box_num = config.BOX_NUM_FOR_PLAYER[player]
    box_chs = get_box_eeg_channels(raw_hdr.ch_names, box_num)

    # Load ONLY this player's 64 channels into RAM
    raw_p = raw_hdr.copy().pick(box_chs)
    raw_p.load_data()

    # Map BioSemi pin labels (A1..A32, B1..B32) to standard 10-20 biosemi64 names
    montage = mne.channels.make_standard_montage("biosemi64")
    raw_p.rename_channels(dict(zip(box_chs, montage.ch_names)))
    raw_p.set_channel_types({ch: "eeg" for ch in raw_p.ch_names})
    raw_p.set_montage(montage, on_missing="raise")
    raw_p.info["line_freq"] = float(line_freq)

    # Verify 64/64 EEG digitization points exist
    eeg_dig_count = sum(
        1 for d in (raw_p.info["dig"] or []) if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_EEG
    )
    if eeg_dig_count != 64:
        raise RuntimeError(f"{player}: expected 64 EEG dig points, found {eeg_dig_count}.")

    # Mark bad channels from participants.tsv (interpolated in Step 02 before CAR)
    valid_bads = [ch for ch in bad_channels if ch in raw_p.ch_names]
    raw_p.info["bads"] = valid_bads

    # Quick RMS check (raw vs. detrended/CAR on an active snippet) to verify signal health
    tmin, tmax = _snippet_bounds(raw_p, config.QC_STD_DURATION_SEC)
    snippet_uv = raw_p.get_data(tmin=tmin, tmax=tmax) * 1e6
    raw_std_med = float(np.median(np.std(snippet_uv, axis=1)))
    detrended = snippet_uv - snippet_uv.mean(axis=1, keepdims=True)
    car_snippet = detrended - detrended.mean(axis=0, keepdims=True)
    car_std_med = float(np.median(np.std(car_snippet, axis=1)))

    stats: dict[str, Any] = {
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
    raw_by_player: dict[config.PlayerId, mne.io.BaseRaw],
    stats_by_player: dict[config.PlayerId, dict[str, Any]],
) -> Path:
    """Plot side-by-side sensor montages and PSDs for both players."""
    out_fig = config.get_pair_deriv_dir(pair_id, create=True) / f"{pair_id}_01_split_qc.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    try:
        for col_idx, player in enumerate(config.PLAYERS):
            raw_p = raw_by_player[player]
            st = stats_by_player[player]

            # Top row: 2D sensor layout (bad channels highlighted in red)
            raw_p.plot_sensors(show_names=True, axes=axes[0, col_idx], show=False)
            bads_label = st["bads_from_participants_tsv"] or "None"
            axes[0, col_idx].set_title(
                f"{pair_id} {player} (Box {st['biosemi_box']}) — Bads: {bads_label}"
            )

            # Bottom row: Welch PSD on a 60 s active snippet (shows healthy 1/f + alpha)
            tmin, tmax = _snippet_bounds(raw_p, config.QC_PSD_DURATION_SEC)
            seg = raw_p.copy().crop(tmin=tmin, tmax=tmax)
            seg.set_eeg_reference("average", projection=False, verbose=False)
            psd = seg.compute_psd(method="welch", fmin=0.5, fmax=80.0, n_fft=2048, verbose=False)
            psd_data, freqs = psd.get_data(return_freqs=True)
            psd_db = power_to_db_uv(psd_data)

            axes[1, col_idx].plot(freqs, psd_db.T, color="steelblue", alpha=0.25, lw=0.7)
            axes[1, col_idx].plot(
                freqs, psd_db.mean(axis=0), color="navy", lw=2.0, label="Mean across 64 ch"
            )
            axes[1, col_idx].axvline(
                config.LINE_FREQ,
                color="crimson",
                ls="--",
                lw=1.0,
                alpha=0.7,
                label=f"{config.LINE_FREQ:.0f} Hz mains",
            )
            axes[1, col_idx].set_xlabel("Frequency (Hz)")
            axes[1, col_idx].set_ylabel("Power (dB re 1 uV^2/Hz)")
            axes[1, col_idx].set_title(
                f"{player} Active PSD (after CAR) | Median CAR SD = {st['median_car_std_uv_30s']} uV"
            )
            axes[1, col_idx].legend(loc="upper right", fontsize=8)
            axes[1, col_idx].grid(True, alpha=0.3)

        fig.suptitle(f"{pair_id}: Strict Hyperscanning Split & Signal Health Check", fontsize=13, y=0.98)
        fig.tight_layout()
        fig.savefig(out_fig, dpi=150)
    finally:
        plt.close(fig)
    return out_fig


def save_data(
    pair_id: str,
    raw_by_player: dict[config.PlayerId, mne.io.BaseRaw],
    stats_by_player: dict[config.PlayerId, dict[str, Any]],
    meta: PairMetadata,
    qc_fig_path: Path,
) -> dict[str, Any]:
    """Save separated per-player raw FIF files and JSON QC logs."""
    for player, raw_p in raw_by_player.items():
        p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
        fif_path = p_dir / f"{pair_id}_{player}_split_raw.fif"
        raw_p.save(fif_path, overwrite=True, verbose=False)
        save_json(stats_by_player[player], p_dir / "01_split_qc.json")
        logger.info(
            "Saved %s (%d ch, bads=%s)",
            fif_path.name,
            stats_by_player[player]["n_channels"],
            raw_p.info["bads"],
        )

    pair_qc: dict[str, Any] = {
        "pair_id": pair_id,
        "bdf_file": str(meta.paths.bdf),
        "swap_box_to_player": config.SWAP_BOX_TO_PLAYER,
        "players": stats_by_player,
        "qc_figure": str(qc_fig_path),
    }
    save_json(pair_qc, config.get_pair_deriv_dir(pair_id, create=True) / "01_pair_split_qc.json")
    return pair_qc


def run(pair_id: str, *, force: bool = False) -> dict[str, Any]:
    """Split a hyperscanning BDF pair into independent player1 & player2 FIF files."""
    pair_qc_path = config.get_pair_deriv_dir(pair_id) / "01_pair_split_qc.json"
    split_cached = pair_qc_path.exists() and all(
        (config.get_player_deriv_dir(pair_id, p) / f"{pair_id}_{p}_split_raw.fif").exists()
        for p in config.PLAYERS
    )
    if not force and split_cached:
        logger.info("[Skip] Step 01 already cached for %s.", pair_id)
        return load_json(pair_qc_path)

    logger.info("Loading & splitting hyperscanning pair %s ...", pair_id)
    with mne.use_log_level("WARNING"):
        raw_hdr, meta = load_data(pair_id)
        line_freq = float(meta.eeg_sidecar.get("PowerLineFrequency", config.LINE_FREQ))

        raw_by_player: dict[config.PlayerId, mne.io.BaseRaw] = {}
        stats_by_player: dict[config.PlayerId, dict[str, Any]] = {}
        for player in config.PLAYERS:
            raw_p, st = split_single_player(
                raw_hdr=raw_hdr,
                player=player,
                bad_channels=meta.bads_by_player[player],
                line_freq=line_freq,
            )
            raw_by_player[player] = raw_p
            stats_by_player[player] = st

        qc_fig = plot_split_diagnostics(pair_id, raw_by_player, stats_by_player)
        pair_qc = save_data(pair_id, raw_by_player, stats_by_player, meta, qc_fig)

    logger.info("Step 01 complete for %s. QC plot: %s", pair_id, qc_fig)
    return pair_qc


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Step 01: Split hyperscanning BDF into player1 & player2."
    )
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0], help="BIDS pair ID (e.g. sub-01)")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached outputs exist")
    args = parser.parse_args()
    run(args.pair, force=args.force)


if __name__ == "__main__":
    main()
