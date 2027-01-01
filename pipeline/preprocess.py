import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config
from pipeline.utils import (
    load_events,
    load_json,
    power_to_db_uv,
    save_json,
)


def fit_ica(raw_ica, n_components):
    """Fit an extended Infomax ICA, the method ICLabel was trained with, and stop if the result is unusable.

    Every fourth sample is enough. That still leaves about 150,000 samples for at most 63 components.
    Infomax regularly checks which components are peaked and which are flat. By default it does so after every
    block of data, which took forever in one player. Checking every 50 blocks is enough.
    """
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method="infomax",
        fit_params={"extended": True, "ext_blocks": config.ICA_EXT_BLOCKS},
        max_iter="auto",
        random_state=config.RANDOM_SEED,
        verbose=False,
    )
    ica.fit(raw_ica, decim=config.ICA_DECIM, verbose=False)
    if not is_valid_ica(ica):
        raise RuntimeError("The ICA broke down. Applying it would damage the signal.")
    return ica


def is_valid_ica(ica):
    """Return whether the unmixing matrix can be inverted, so that applying the ICA keeps the signal intact."""
    matrix = ica.unmixing_matrix_
    return bool(np.isfinite(matrix).all() and np.linalg.cond(matrix) < 1e8)


def preprocess_base(raw):
    """Interpolate bad channels, ensure target sampling rate, and apply common average reference."""
    bads = list(raw.info["bads"])
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose=False)
    if not np.isclose(raw.info["sfreq"], config.RESAMPLE_SFREQ):
        raw.resample(config.RESAMPLE_SFREQ, npad="auto", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw, bads


def remove_line_noise(raw):
    """Remove 50 Hz mains hum and its 100 Hz harmonic with a notch filter.

    A notch only touches the frequencies right around the hum. We also tried ZapLine, but on our unfiltered data
    it changed brain frequencies in about a third of the players.
    """
    return raw.copy().notch_filter([config.LINE_FREQ, 2 * config.LINE_FREQ], verbose=False)


def make_ica_copy(raw, events_df):
    """Create a 1 to 100 Hz copy that contains only the 480 rounds, for fitting the ICA.

    ICA works better without slow drift, and ICLabel expects this frequency range. We leave out the breaks and the
    time before and after the game, because loose electrodes there reached up to half a volt. In 23 of our
    62 players, this noise made up more than 99% of the recording's power, and the ICA learned little else.
    """
    filtered = raw.copy().filter(config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ, fir_design="firwin", verbose=False)
    sfreq = filtered.info["sfreq"]
    in_round = np.zeros(filtered.n_times, dtype=bool)
    for onset in events_df["onset"]:
        in_round[int(round(onset * sfreq)) : int(round((onset + config.ROUND_SEC) * sfreq))] = True
    return mne.io.RawArray(filtered.get_data()[:, in_round], filtered.info, verbose=False)


def check_ica_input(raw_ica, events_df):
    """Stop if the ICA would see anything besides the 480 rounds, such as a break or the time after the game."""
    seconds = raw_ica.n_times / raw_ica.info["sfreq"]
    expected = 480 * config.ROUND_SEC
    if len(events_df) != 480 or not 0.99 * expected <= seconds <= expected + 1:
        raise RuntimeError(f"The ICA needs exactly 480 rounds ({expected:.0f} s), but got {len(events_df)} ({seconds:.0f} s).")


def select_eye_components(raw_ica, ica):
    """Classify ICA components with mne-icalabel and flag high-probability eye blinks."""
    from mne_icalabel import label_components

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The provided")
        res = label_components(raw_ica, ica, method="iclabel")

    probs = np.asarray(res["y_pred_proba"], dtype=float)
    candidates = sorted(
        ((float(prob), idx) for idx, (lbl, prob) in enumerate(zip(res["labels"], probs)) if lbl == "eye blink" and prob >= config.ICLABEL_EYE_PROB),
        reverse=True,
    )
    excluded = [idx for _, idx in candidates[: config.ICA_MAX_EYE]]

    labels_df = pd.DataFrame(
        {
            "component": [f"ICA{i:03d}" for i in range(len(probs))],
            "predicted_label": res["labels"],
            "probability": np.round(probs, 4),
            "excluded": [i in excluded for i in range(len(probs))],
        }
    )
    method = f"mne-icalabel (eye blink >= {config.ICLABEL_EYE_PROB:.2f})"
    return excluded, labels_df, method


def find_blink_window(raw_before, raw_after, events_df):
    """Pick the 5 s trial window where eye-ICA removed the strongest frontal blink."""
    sfreq = float(raw_before.info["sfreq"])
    n_win = int(round(5.0 * sfreq))
    frontal = [ch for ch in ("Fp1", "Fp2", "AF7", "AF8", "Fpz") if ch in raw_before.ch_names]
    data_b = raw_before.get_data(picks=frontal) * 1e6
    data_a = raw_after.get_data(picks=frontal) * 1e6

    best_score, best_onset, best_trial = -1.0, float(events_df["onset"].iloc[5]), 6
    for idx, row in enumerate(events_df.itertuples(index=False)):
        s0 = int(round(float(row.onset) * sfreq))
        s1 = s0 + n_win
        if s0 < 0 or s1 > raw_before.n_times:
            continue
        seg_b = data_b[:, s0:s1] - np.median(data_b[:, s0:s1], axis=1, keepdims=True)
        seg_a = data_a[:, s0:s1] - np.median(data_a[:, s0:s1], axis=1, keepdims=True)
        if np.percentile(np.abs(seg_a), 99) >= 180.0:
            continue
        score = float(np.abs(seg_b - seg_a).mean())
        if score > best_score:
            best_score = score
            best_onset = float(row.onset)
            best_trial = int(getattr(row, "trial_num", idx + 1))
    return best_onset, best_trial


def plot_channel_overlay(pair_id, player, raw_before, raw_after, excluded, events_df, out_path):
    """Plot stacked frontal, Cz, and Oz traces before and after ICA in one 5 s window."""
    overlay_channels = (
        "Fp1", "AF7", "AF3", "F1", "F3", "F7",
        "Fpz", "Fp2", "AF8", "AF4", "F2", "F4", "F8",
        "Cz", "Oz",
    )
    picks = [ch for ch in overlay_channels if ch in raw_before.ch_names]
    sfreq = float(raw_before.info["sfreq"])

    if excluded:
        tmin_s, trial_num = find_blink_window(raw_before, raw_after, events_df)
    else:
        tmin_s = float(events_df["onset"].iloc[5])
        trial_num = int(events_df["trial_num"].iloc[5]) if "trial_num" in events_df else 6

    s0 = int(round(tmin_s * sfreq))
    s1 = min(s0 + int(round(5.0 * sfreq)), raw_before.n_times)
    times = np.arange(s1 - s0) / sfreq

    before_uv = raw_before.get_data(picks=picks, start=s0, stop=s1) * 1e6
    after_uv = raw_after.get_data(picks=picks, start=s0, stop=s1) * 1e6
    before_uv -= np.median(before_uv, axis=1, keepdims=True)
    after_uv -= np.median(after_uv, axis=1, keepdims=True)

    y_offsets = np.arange(len(picks) - 1, -1, -1) * 100.0

    fig, ax = plt.subplots(figsize=(12, 7.5))
    for i, y0 in enumerate(y_offsets):
        ax.plot(times, before_uv[i] + y0, color="#141b4d", lw=0.95, label="Before ICA (CAR)" if i == 0 else None)
        ax.plot(times, after_uv[i] + y0, color="#e53935", lw=0.95, alpha=0.9, label=f"After ICA (excluded {excluded})" if i == 0 else None)

    ax.set_yticks(y_offsets)
    ax.set_yticklabels(picks, fontsize=9)
    ax.set_xlim(0.0, times[-1])
    ax.set_xlabel("Time in window (s)")
    ax.set_ylabel("EEG channel (100 uV spacing)")
    ax.grid(axis="x", color="gray", ls=":", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    fig.suptitle(f"{pair_id} {player} before vs. after ICA (trial {trial_num}, {tmin_s:.1f} to {tmin_s + 5.0:.1f} s)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_ica_diagnostics(pair_id, player, raw_before, raw_after, raw_ica, ica, excluded, events_df):
    """Save PSD, component topographies, excluded-IC properties, and channel overlay plots."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)

    tmin = max(0.0, float(events_df["onset"].min()) - 2.0)
    tmax = min(float(raw_before.times[-1]), float(events_df["onset"].max()) + 6.0)
    psd_b = raw_before.compute_psd(fmin=0.5, fmax=60.0, tmin=tmin, tmax=tmax, verbose=False)
    psd_a = raw_after.compute_psd(fmin=0.5, fmax=60.0, tmin=tmin, tmax=tmax, verbose=False)
    pb_data, freqs = psd_b.get_data(return_freqs=True)
    pa_data, _ = psd_a.get_data(return_freqs=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(freqs, power_to_db_uv(pb_data.mean(axis=0)), label="Before (CAR)", lw=1.8)
    ax.plot(freqs, power_to_db_uv(pa_data.mean(axis=0)), label=f"After notch and ICA (excluded {excluded})", lw=1.8)
    ax.axvline(config.LINE_FREQ, color="gray", ls="--", lw=1.0, alpha=0.6, label=f"{int(config.LINE_FREQ)} Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean power (dB re 1 uV^2/Hz)")
    ax.set_title(f"{pair_id} {player} PSD before vs. after 50 Hz notch and eye ICA")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_psd_before_after_ica.png", dpi=150)
    plt.close(fig)

    figs_comp = ica.plot_components(picks=list(range(min(20, ica.n_components_))), show=False)
    fig_comp = figs_comp[0] if isinstance(figs_comp, list) else figs_comp
    fig_comp.savefig(fig_dir / "02_ica_components_top20.png", dpi=150)
    plt.close(fig_comp)

    for old_fig in fig_dir.glob("02_ica_properties_IC*.png"):
        old_fig.unlink()

    if excluded:
        for ic_idx, pfig in zip(excluded, ica.plot_properties(raw_ica, picks=excluded, show=False)):
            pfig.savefig(fig_dir / f"02_ica_properties_IC{ic_idx:03d}.png", dpi=150)
            plt.close(pfig)

    plot_channel_overlay(pair_id, player, raw_before, raw_after, excluded, events_df, fig_dir / "02_ica_channels_before_after.png")


def run(pair_id, player, force=False, reapply_only=False):
    """Preprocess one player and remove eye components with ICA."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    split_fif = p_dir / f"{pair_id}_{player}_split_raw.fif"
    ica_path = p_dir / f"{pair_id}_{player}-ica.fif"
    excl_json = p_dir / f"{pair_id}_{player}_ica_exclude.json"
    labels_csv = p_dir / f"{pair_id}_{player}_ica_labels.csv"
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    qc_path = p_dir / "02_ica_qc.json"

    if not force and not reapply_only and clean_fif.exists() and qc_path.exists():
        print(f"[preprocess] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    print(f"[preprocess] Running {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(split_fif, preload=True, verbose=False)
        events_df = load_events(pair_id)
        raw, bads = preprocess_base(raw)
        raw_notched = remove_line_noise(raw)
        raw_ica = make_ica_copy(raw_notched, events_df)
        check_ica_input(raw_ica, events_df)

        computed_rank = int(mne.compute_rank(raw_ica, tol="auto", tol_kind="relative", verbose=False)["eeg"])
        rank = min(computed_rank, len(raw_ica.ch_names) - 1 - len(bads))

        if reapply_only:
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            excl_data = load_json(excl_json)
            method = str(excl_data.get("selection_method", "reloaded_json"))
            excluded = [int(i) for i in excl_data["exclude"]]
        else:
            ica = fit_ica(raw_ica, n_components=rank)
            ica.save(ica_path, overwrite=True, verbose=False)
            excluded, labels_df, method = select_eye_components(raw_ica, ica)
            labels_df.to_csv(labels_csv, index=False)
            save_json(
                {
                    "pair_id": pair_id,
                    "player": player,
                    "selection_method": method,
                    "exclude": excluded,
                },
                excl_json,
            )

        ica.exclude = excluded
        raw_clean = ica.apply(raw_notched, verbose=False)
        raw_clean.save(clean_fif, overwrite=True, verbose=False)

        save_ica_diagnostics(pair_id, player, raw, raw_clean, raw_ica, ica, excluded, events_df)

    qc = {
        "pair_id": pair_id,
        "player": player,
        "bads_interpolated_before_car": bads,
        "resample_sfreq": config.RESAMPLE_SFREQ,
        "reference": "average",
        "ica_fit_filter_hz": [config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ],
        "ica_method": "extended infomax on the rounds only",
        "line_noise_notch_hz": [config.LINE_FREQ, 2 * config.LINE_FREQ],
        "data_rank": rank,
        "n_components_fitted": int(ica.n_components_),
        "ica_iterations": int(ica.n_iter_),
        "selection_method": method,
        "excluded_eye_components": excluded,
    }
    save_json(qc, qc_path)
    print(f"[preprocess] Done {pair_id}/{player}, excluded ICs: {excluded}")
    return qc
