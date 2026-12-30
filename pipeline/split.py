from functools import lru_cache

import matplotlib.pyplot as plt
import mne
import numpy as np

import config
from pipeline.utils import (
    cache_reason,
    get_box_eeg_channels,
    load_json,
    load_pair_metadata,
    player_bads,
    power_to_db_uv,
    save_json,
)


BOX = {"player1": 2, "player2": 1}


def split_single_player(raw_hdr, player, bad_channels):
    """Extract one player's 64 scalp channels (Box 2 for player1, Box 1 for player2), attach biosemi64, and resample."""
    box_num = BOX[player]
    box_chs = get_box_eeg_channels(raw_hdr.ch_names, box_num)

    raw_p = raw_hdr.copy().pick(box_chs).load_data()
    montage = mne.channels.make_standard_montage("biosemi64")
    raw_p.rename_channels(dict(zip(box_chs, montage.ch_names)))
    raw_p.set_channel_types({ch: "eeg" for ch in raw_p.ch_names})
    raw_p.set_montage(montage, on_missing="raise")
    raw_p.info["line_freq"] = config.LINE_FREQ

    valid_bads = [ch for ch in bad_channels if ch in raw_p.ch_names]
    raw_p.info["bads"] = valid_bads
    raw_p.resample(config.RESAMPLE_SFREQ, npad="auto", verbose=False)

    stats = {
        "player": player,
        "biosemi_box": box_num,
        "source_channels_range": f"{box_chs[0]}..{box_chs[-1]}",
        "n_channels": len(raw_p.ch_names),
        "sfreq": float(raw_p.info["sfreq"]),
        "duration_min": round(float(raw_p.n_times / raw_p.info["sfreq"] / 60.0), 2),
        "bads_from_participants_tsv": valid_bads,
    }
    return raw_p, stats


def plot_split_diagnostics(pair_id, raw_by_player, stats_by_player, tmin=0.0):
    """Save a figure with both players' sensor layouts and CAR Welch PSDs."""
    out_fig = config.get_split_pair_dir(pair_id, create=True) / f"{pair_id}_01_split_qc.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for col, player in enumerate(config.PLAYERS):
        raw_p = raw_by_player[player]
        st = stats_by_player[player]

        raw_p.plot_sensors(show_names=True, axes=axes[0, col], show=False)
        bads = st["bads_from_participants_tsv"] or "None"
        axes[0, col].set_title(f"{pair_id} {player} (Box {st['biosemi_box']}), bads {bads}")

        tmax = min(tmin + 60.0, float(raw_p.times[-1]))
        seg = mne.io.RawArray(
            raw_p.get_data(tmin=tmin, tmax=tmax), raw_p.info.copy(), verbose=False
        )
        seg.set_eeg_reference("average", projection=False, verbose=False)
        car_sd = float(np.median(np.std(seg.get_data() * 1e6, axis=1)))
        psd = seg.compute_psd(method="welch", fmin=0.5, fmax=80.0, n_fft=2048, verbose=False)
        psd_data, freqs = psd.get_data(return_freqs=True)
        psd_db = power_to_db_uv(psd_data)

        axes[1, col].plot(freqs, psd_db.T, color="steelblue", alpha=0.25, lw=0.7)
        axes[1, col].plot(freqs, psd_db.mean(axis=0), color="navy", lw=2.0, label="Mean (64 ch)")
        axes[1, col].axvline(config.LINE_FREQ, color="crimson", ls="--", lw=1.0, alpha=0.7, label=f"{int(config.LINE_FREQ)} Hz")
        axes[1, col].set_xlabel("Frequency (Hz)")
        axes[1, col].set_ylabel("Power (dB re 1 uV^2/Hz)")
        axes[1, col].set_title(f"{player} PSD after CAR (median SD {car_sd:.2f} uV)")
        axes[1, col].legend(loc="upper right", fontsize=8)
        axes[1, col].grid(True, alpha=0.3)

    fig.suptitle(f"{pair_id} hyperscanning split and signal check", fontsize=13, y=0.98)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)


@lru_cache(maxsize=256)
def _read_header(path, modified, size):
    info = mne.io.read_info(path, verbose=False)
    return info["sfreq"], info["nchan"], set(info["bads"])


def header_matches(path, rate, bads):
    try:
        stat = path.stat()
        return _read_header(path, stat.st_mtime_ns, stat.st_size) == (rate, 64, set(bads))
    except (OSError, ValueError, RuntimeError, EOFError):
        return False


def cache_issue(pair, player):
    folder = config.get_split_player_dir(pair, player)
    fif = folder / f"{pair}_{player}_split_raw.fif"
    qc = folder / "01_split_qc.json"
    try:
        bads = player_bads(pair)[player]
    except (OSError, KeyError, ValueError):
        return f"Check participants.tsv for {pair}"
    expected = dict(
        player=player,
        biosemi_box=BOX[player],
        n_channels=64,
        bads_from_participants_tsv=bads,
    )
    reason = cache_reason([config.get_pair_paths(pair)["bdf"]], [fif, qc], qc=qc, settings=expected)
    if reason:
        return reason
    rate = load_json(qc).get("sfreq")
    # The original full-rate splits are resampled when loaded by both pipelines.
    if rate != config.RESAMPLE_SFREQ and (rate, config.RESAMPLE_SFREQ) != (2048, 256):
        return f"Changed sampling rate for {fif.name}"
    if not header_matches(fif, rate, bads):
        return f"Check channel count, bads and sampling rate in {fif.name}"
    return cache_reason([fif], [qc])


def is_cached(pair_id):
    return all(not cache_issue(pair_id, p) for p in config.PLAYERS)


def run(pair_id, force=False):
    """Split the pair's BDF recording into two FIF files."""
    if not force and is_cached(pair_id):
        print(f"[split] Skipping {pair_id} (cached).")
        return {
            p: load_json(config.get_split_player_dir(pair_id, p) / "01_split_qc.json")
            for p in config.PLAYERS
        }

    print(f"[split] Loading {pair_id} ...")
    with mne.use_log_level("WARNING"):
        meta = load_pair_metadata(pair_id)
        raw_hdr = mne.io.read_raw_bdf(meta["paths"]["bdf"], preload=False, verbose="ERROR")

        raw_by_player = {}
        stats_by_player = {}
        for player in config.PLAYERS:
            raw_p, st = split_single_player(raw_hdr, player, meta["bads_by_player"][player])
            raw_by_player[player] = raw_p
            stats_by_player[player] = st

            p_dir = config.get_split_player_dir(pair_id, player, create=True)
            raw_p.save(p_dir / f"{pair_id}_{player}_split_raw.fif", overwrite=True, verbose=False)

        plot_split_diagnostics(pair_id, raw_by_player, stats_by_player, tmin=float(meta["events_df"]["onset"].iloc[0]))

    for player, stats in stats_by_player.items():
        save_json(stats, config.get_split_player_dir(pair_id, player) / "01_split_qc.json")
    print(f"[split] Done {pair_id}.")
    return stats_by_player
