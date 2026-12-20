import gc
import inspect
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config
from pipeline.utils import (
    load_events,
    load_json,
    make_break_annotations,
    power_to_db_uv,
    run_step_isolated,
    save_json,
)


def fit_jamica(raw_ica, n_components):
    """Fit AMICA on a filtered EEG copy with jamica, passing only supported arguments."""
    import jamica

    params = inspect.signature(jamica.fit_ica).parameters
    opts = {
        "n_components": n_components,
        "max_iter": 2000,
        "random_state": config.RANDOM_SEED,
        "seed": config.RANDOM_SEED,
        "reject_by_annotation": True,
        "verbose": False,
    }
    kwargs = {k: v for k, v in opts.items() if k in params}
    if "random_state" in kwargs and "seed" in kwargs:
        kwargs.pop("seed")
    return jamica.fit_ica(raw_ica, **kwargs)


def preprocess_base(raw):
    """Interpolate bad channels, ensure target sampling rate, and apply common average reference."""
    bads = list(raw.info["bads"])
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose=False)
    if not np.isclose(raw.info["sfreq"], config.RESAMPLE_SFREQ):
        raw.resample(config.RESAMPLE_SFREQ, npad="auto", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw, bads


def preprocess_author(raw):
    """Apply Moerel et al. (2025) preprocessing: 256 Hz resample, CAR, then bad-channel interpolation."""
    bads = list(raw.info["bads"])
    if not np.isclose(raw.info["sfreq"], config.RESAMPLE_SFREQ):
        raw.resample(config.RESAMPLE_SFREQ, npad="auto", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose=False)
    return raw, bads


def make_ica_copy(raw, events_df):
    """Create a bandpass-filtered, ZapLine-cleaned copy with break annotations for ICA fitting."""
    from mne_denoise.zapline import ZapLine

    raw_ica = raw.copy()
    raw_ica.filter(config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ, fir_design="firwin", verbose=False)
    zapline = ZapLine(sfreq=raw_ica.info["sfreq"], line_freq=config.LINE_FREQ)
    raw_ica = zapline.fit_transform(raw_ica)
    raw_ica.set_annotations(make_break_annotations(events_df, float(raw_ica.times[-1])))
    return raw_ica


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
    for row in events_df.itertuples(index=False):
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
            best_trial = int(row.trial_num)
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
        trial_num = int(events_df["trial_num"].iloc[5])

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
        ax.plot(times, after_uv[i] + y0, color="#e53935", lw=0.95, alpha=0.9, label=f"After JAMICA (excluded {excluded})" if i == 0 else None)

    ax.set_yticks(y_offsets)
    ax.set_yticklabels(picks, fontsize=9)
    ax.set_xlim(0.0, times[-1])
    ax.set_xlabel("Time in window (s)")
    ax.set_ylabel("EEG channel (100 uV spacing)")
    ax.grid(axis="x", color="gray", ls=":", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    fig.suptitle(f"{pair_id} {player} before vs. after JAMICA (trial {trial_num}, {tmin_s:.1f} to {tmin_s + 5.0:.1f} s)", fontsize=12)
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
    ax.plot(freqs, power_to_db_uv(pb_data.mean(axis=0)), label="Before ICA (CAR)", lw=1.8)
    ax.plot(freqs, power_to_db_uv(pa_data.mean(axis=0)), label=f"After JAMICA (excluded {excluded})", lw=1.8)
    ax.axvline(config.LINE_FREQ, color="gray", ls="--", lw=1.0, alpha=0.6, label=f"{int(config.LINE_FREQ)} Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean power (dB re 1 uV^2/Hz)")
    ax.set_title(f"{pair_id} {player} PSD before vs. after eye ICA")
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


def _has_valid_fif(path):
    """Return True if a FIF file exists and does not end in crash-zeroed bytes."""
    if not path.exists() or path.stat().st_size < 100_000:
        return False
    with path.open("rb") as fh:
        fh.seek(-100_000, 2)
        return fh.read(100_000).count(b"\x00") < 50_000


def _resolve_cache_action(p_dir, pair_id, player, force, reapply_only):
    """Decide whether to skip, reapply saved ICA, or refit preprocessing for one player."""
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    ica_path = p_dir / f"{pair_id}_{player}-ica.fif"
    excl_json = p_dir / f"{pair_id}_{player}_ica_exclude.json"
    qc_path = p_dir / "02_ica_qc.json"

    clean_valid = _has_valid_fif(clean_fif)
    if not force and not reapply_only and clean_valid and qc_path.exists():
        return "skip"
    if not force and not reapply_only and not clean_valid and ica_path.exists() and excl_json.exists():
        return "reapply"
    return "reapply" if reapply_only else "fit"


def run(pair_id, player, force=False, reapply_only=False):
    """Preprocess one player and remove eye components with JAMICA."""
    if config.AUTHOR_MODE:
        print(f"[preprocess] Skipping {pair_id}/{player} (AUTHOR_MODE uses no ICA).")
        return {}
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    split_fif = config.get_split_player_dir(pair_id, player) / f"{pair_id}_{player}_split_raw.fif"
    ica_path = p_dir / f"{pair_id}_{player}-ica.fif"
    excl_json = p_dir / f"{pair_id}_{player}_ica_exclude.json"
    labels_csv = p_dir / f"{pair_id}_{player}_ica_labels.csv"
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    qc_path = p_dir / "02_ica_qc.json"

    action = _resolve_cache_action(p_dir, pair_id, player, force, reapply_only)
    if action == "skip":
        print(f"[preprocess] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    reapply_only = action == "reapply"

    print(f"[preprocess] Running {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(split_fif, preload=True, verbose=False)
        events_df = load_events(pair_id)
        raw, bads = preprocess_base(raw)
        raw_ica = make_ica_copy(raw, events_df)

        computed_rank = int(mne.compute_rank(raw_ica, tol="auto", tol_kind="relative", verbose=False)["eeg"])
        rank = min(computed_rank, len(raw_ica.ch_names) - 1 - len(bads))

        if reapply_only:
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            excl_data = load_json(excl_json)
            method = str(excl_data.get("selection_method", "reloaded_json"))
            excluded = [int(i) for i in excl_data["exclude"]]
        else:
            ica = fit_jamica(raw_ica, n_components=rank)
            try:
                import jax
                jax.clear_caches()
            except Exception:
                pass
            gc.collect()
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
        raw_clean = ica.apply(raw.copy(), verbose=False)
        raw_clean.save(clean_fif, overwrite=True, verbose=False)

        save_ica_diagnostics(pair_id, player, raw, raw_clean, raw_ica, ica, excluded, events_df)

    qc = {
        "pair_id": pair_id,
        "player": player,
        "bads_interpolated_before_car": bads,
        "resample_sfreq": config.RESAMPLE_SFREQ,
        "reference": "average",
        "ica_fit_filter_hz": [config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ],
        "ica_line_noise_method": "zapline",
        "data_rank": rank,
        "n_components_fitted": int(ica.n_components_),
        "selection_method": method,
        "excluded_eye_components": excluded,
    }
    save_json(qc, qc_path)
    print(f"[preprocess] Done {pair_id}/{player}, excluded ICs: {excluded}")
    return qc


def run_isolated(pair_id, player, force=False, reapply_only=False):
    """Run preprocessing in a fresh subprocess unless cached outputs already exist."""
    if config.AUTHOR_MODE:
        print(f"[preprocess] Skipping {pair_id}/{player} (AUTHOR_MODE uses no ICA).")
        return {}
    p_dir = config.get_player_deriv_dir(pair_id, player)
    qc_path = p_dir / "02_ica_qc.json"
    action = _resolve_cache_action(p_dir, pair_id, player, force, reapply_only)
    if action == "skip":
        print(f"[preprocess] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    run_step_isolated("preprocess", pair_id, player, force=bool(force), reapply_only=(action == "reapply"))
    return load_json(qc_path)
