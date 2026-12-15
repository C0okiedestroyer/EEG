import matplotlib.pyplot as plt
import mne
import numpy as np

import config
from pipeline.utils import (
    get_box_eeg_channels,
    load_json,
    load_pair_metadata,
    power_to_db_uv,
    save_json,
)


def _snippet_bounds(raw, duration_sec):
    total_dur = float(raw.times[-1])
    tmin = min(35.0, max(0.0, total_dur - duration_sec))
    return tmin, min(tmin + duration_sec, total_dur)


def split_single_player(raw_hdr, player, bad_channels, line_freq):
    # Amplifier box labels in ds006761 BDF files are swapped relative to events.tsv.
    box_num = 2 if player == "player1" else 1
    box_chs = get_box_eeg_channels(raw_hdr.ch_names, box_num)

    raw_p = raw_hdr.copy().pick(box_chs).load_data()
    montage = mne.channels.make_standard_montage("biosemi64")
    raw_p.rename_channels(dict(zip(box_chs, montage.ch_names)))
    raw_p.set_channel_types({ch: "eeg" for ch in raw_p.ch_names})
    raw_p.set_montage(montage, on_missing="raise")
    raw_p.info["line_freq"] = float(line_freq)

    eeg_dig = sum(1 for d in raw_p.info["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_EEG)
    assert eeg_dig == 64, f"{player}: expected 64 EEG digitization points, found {eeg_dig}"

    valid_bads = [ch for ch in bad_channels if ch in raw_p.ch_names]
    raw_p.info["bads"] = valid_bads

    tmin, tmax = _snippet_bounds(raw_p, 30.0)
    snippet_uv = raw_p.get_data(tmin=tmin, tmax=tmax) * 1e6
    raw_std_med = float(np.median(np.std(snippet_uv, axis=1)))
    detrended = snippet_uv - snippet_uv.mean(axis=1, keepdims=True)
    car_std_med = float(np.median(np.std(detrended - detrended.mean(axis=0, keepdims=True), axis=1)))

    stats = {
        "player": player,
        "biosemi_box": box_num,
        "source_channels_range": f"{box_chs[0]}..{box_chs[-1]}",
        "n_channels": len(raw_p.ch_names),
        "sfreq": float(raw_p.info["sfreq"]),
        "duration_min": round(float(raw_p.n_times / raw_p.info["sfreq"] / 60.0), 2),
        "n_dig_eeg": eeg_dig,
        "bads_from_participants_tsv": valid_bads,
        "median_raw_std_uv_30s": round(raw_std_med, 2),
        "median_car_std_uv_30s": round(car_std_med, 2),
    }
    return raw_p, stats


def plot_split_diagnostics(pair_id, raw_by_player, stats_by_player):
    out_fig = config.get_pair_deriv_dir(pair_id, create=True) / f"{pair_id}_01_split_qc.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for col, player in enumerate(config.PLAYERS):
        raw_p = raw_by_player[player]
        st = stats_by_player[player]

        raw_p.plot_sensors(show_names=True, axes=axes[0, col], show=False)
        bads = st["bads_from_participants_tsv"] or "None"
        axes[0, col].set_title(f"{pair_id} {player} (Box {st['biosemi_box']}), bads {bads}")

        tmin, tmax = _snippet_bounds(raw_p, 60.0)
        seg = raw_p.copy().crop(tmin=tmin, tmax=tmax)
        seg.set_eeg_reference("average", projection=False, verbose=False)
        psd = seg.compute_psd(method="welch", fmin=0.5, fmax=80.0, n_fft=2048, verbose=False)
        psd_data, freqs = psd.get_data(return_freqs=True)
        psd_db = power_to_db_uv(psd_data)

        axes[1, col].plot(freqs, psd_db.T, color="steelblue", alpha=0.25, lw=0.7)
        axes[1, col].plot(freqs, psd_db.mean(axis=0), color="navy", lw=2.0, label="Mean (64 ch)")
        axes[1, col].axvline(config.LINE_FREQ, color="crimson", ls="--", lw=1.0, alpha=0.7, label="50 Hz")
        axes[1, col].set_xlabel("Frequency (Hz)")
        axes[1, col].set_ylabel("Power (dB re 1 uV^2/Hz)")
        axes[1, col].set_title(f"{player} PSD after CAR (median SD {st['median_car_std_uv_30s']} uV)")
        axes[1, col].legend(loc="upper right", fontsize=8)
        axes[1, col].grid(True, alpha=0.3)

    fig.suptitle(f"{pair_id} hyperscanning split and signal check", fontsize=13, y=0.98)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    return out_fig


def run(pair_id, force=False):
    """Split a hyperscanning BDF pair into separate player1 and player2 FIF files."""
    pair_qc_path = config.get_pair_deriv_dir(pair_id) / "01_pair_split_qc.json"
    cached = pair_qc_path.exists() and all(
        (config.get_player_deriv_dir(pair_id, p) / f"{pair_id}_{p}_split_raw.fif").exists()
        for p in config.PLAYERS
    )
    if not force and cached:
        print(f"[split] Skipping {pair_id} (cached).")
        return load_json(pair_qc_path)

    print(f"[split] Loading {pair_id} ...")
    with mne.use_log_level("WARNING"):
        meta = load_pair_metadata(pair_id)
        raw_hdr = mne.io.read_raw_bdf(meta["paths"]["bdf"], preload=False, verbose="ERROR")
        line_freq = float(meta["eeg_sidecar"].get("PowerLineFrequency", config.LINE_FREQ))

        raw_by_player = {}
        stats_by_player = {}
        for player in config.PLAYERS:
            raw_p, st = split_single_player(raw_hdr, player, meta["bads_by_player"][player], line_freq)
            raw_by_player[player] = raw_p
            stats_by_player[player] = st

            p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
            raw_p.save(p_dir / f"{pair_id}_{player}_split_raw.fif", overwrite=True, verbose=False)
            save_json(st, p_dir / "01_split_qc.json")

        qc_fig = plot_split_diagnostics(pair_id, raw_by_player, stats_by_player)

    pair_qc = {
        "pair_id": pair_id,
        "bdf_file": str(meta["paths"]["bdf"]),
        "players": stats_by_player,
        "qc_figure": str(qc_fig),
    }
    save_json(pair_qc, config.get_pair_deriv_dir(pair_id, create=True) / "01_pair_split_qc.json")
    print(f"[split] Done {pair_id}.")
    return pair_qc
