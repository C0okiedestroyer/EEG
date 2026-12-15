import gc
import inspect
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config
from pipeline.utils import (
    load_json,
    load_pair_metadata,
    make_break_annotations,
    power_to_db_uv,
    save_json,
)


def fit_jamica(raw_ica, n_components):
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
    bads = list(raw.info["bads"])
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose=False)
    raw.resample(config.RESAMPLE_SFREQ, npad="auto", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw, bads


def make_ica_copy(raw, events_df):
    # Fit ICA on a filtered copy so the analysis data stays unfiltered.
    raw_ica = raw.copy()
    raw_ica.filter(config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ, fir_design="firwin", verbose=False)
    raw_ica.notch_filter([config.LINE_FREQ], fir_design="firwin", verbose=False)
    raw_ica.set_annotations(make_break_annotations(events_df, float(raw_ica.times[-1])))
    return raw_ica


def select_eye_components(raw_ica, ica):
    from mne_icalabel import label_components

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The provided Raw")
        res = label_components(raw_ica, ica, method="iclabel")

    labels = res["labels"]
    probs = np.asarray(res["y_pred_proba"], dtype=float)

    rows = []
    candidates = []
    for idx, (lbl, prob) in enumerate(zip(labels, probs)):
        is_eye = (lbl == "eye blink") and (prob >= config.ICLABEL_EYE_PROB)
        rows.append(
            {
                "component": f"ICA{idx:03d}",
                "ic_index": idx,
                "predicted_label": lbl,
                "probability": round(float(prob), 4),
                "candidate_major_eye": bool(is_eye),
            }
        )
        if is_eye:
            candidates.append((float(prob), idx))

    candidates.sort(reverse=True)
    excluded = [idx for _, idx in candidates[: config.ICA_MAX_EYE]]

    labels_df = pd.DataFrame(rows)
    labels_df["excluded"] = labels_df["ic_index"].isin(excluded)
    method = f"mne-icalabel (eye blink >= {config.ICLABEL_EYE_PROB:.2f})"
    return excluded, labels_df, method


def find_blink_window(raw_before, raw_after, events_df, window_sec=5.0):
    sfreq = float(raw_before.info["sfreq"])
    n_win = int(round(window_sec * sfreq))
    frontal = [ch for ch in ("Fp1", "Fp2", "AF7", "AF8", "Fpz") if ch in raw_before.ch_names]
    data_b = raw_before.get_data(picks=frontal) * 1e6
    data_a = raw_after.get_data(picks=frontal) * 1e6

    candidates = []
    for idx, row in enumerate(events_df.itertuples(index=False)):
        onset_s = float(row.onset)
        s0 = int(round(onset_s * sfreq))
        s1 = s0 + n_win
        if s0 < 0 or s1 > raw_before.n_times:
            continue

        seg_b = data_b[:, s0:s1] - np.median(data_b[:, s0:s1], axis=1, keepdims=True)
        seg_a = data_a[:, s0:s1] - np.median(data_a[:, s0:s1], axis=1, keepdims=True)
        blink_score = float(np.mean(np.maximum(np.abs(seg_b - seg_a) - 25.0, 0.0)))
        clean_amp = float(np.percentile(np.abs(seg_a), 99))
        trial_num = int(getattr(row, "trial_num", idx + 1))
        candidates.append((blink_score, clean_amp, onset_s, trial_num))

    clean = [c for c in candidates if c[1] < 180.0 and c[0] > 0.0]
    best = max(clean or candidates, key=lambda item: item[0])
    return best[2], best[3]


def plot_channel_overlay(pair_id, player, raw_before, raw_after, excluded, events_df, out_path):
    overlay_channels = (
        "Fp1", "AF7", "AF3", "F1", "F3", "F7",
        "Fpz", "Fp2", "AF8", "AF4", "F2", "F4", "F8",
        "Cz", "Oz",
    )
    picks = [ch for ch in overlay_channels if ch in raw_before.ch_names]
    sfreq = float(raw_before.info["sfreq"])
    win_sec = 5.0
    n_win = int(round(win_sec * sfreq))

    if excluded:
        tmin_s, trial_num = find_blink_window(raw_before, raw_after, events_df, win_sec)
    else:
        tmin_s = float(events_df["onset"].iloc[5])
        trial_num = int(events_df["trial_num"].iloc[5]) if "trial_num" in events_df else 6

    s0 = int(round(tmin_s * sfreq))
    s1 = min(s0 + n_win, raw_before.n_times)
    times = np.arange(s1 - s0) / sfreq

    before_uv = raw_before.get_data(picks=picks, start=s0, stop=s1) * 1e6
    after_uv = raw_after.get_data(picks=picks, start=s0, stop=s1) * 1e6

    # Align each trace on non-blink samples so background EEG overlaps cleanly.
    diff_uv = np.abs(before_uv - after_uv)
    before_plot = np.empty_like(before_uv)
    after_plot = np.empty_like(after_uv)
    for i in range(len(picks)):
        quiet = diff_uv[i] <= np.percentile(diff_uv[i], 50)
        before_plot[i] = before_uv[i] - np.median(before_uv[i, quiet])
        after_plot[i] = after_uv[i] - np.median(after_uv[i, quiet])

    amp_ref = float(np.percentile(np.abs(before_plot), 99))
    step_uv = max(75.0, min(200.0, float(np.ceil(amp_ref * 0.75 / 25.0) * 25.0)))
    y_offsets = np.arange(len(picks) - 1, -1, -1) * step_uv

    fig, ax = plt.subplots(figsize=(12, 7.5))
    for i, y0 in enumerate(y_offsets):
        ax.plot(
            times, before_plot[i] + y0, color="#141b4d", lw=0.95,
            label="Before ICA (CAR)" if i == 0 else None, zorder=2,
        )
        ax.plot(
            times, after_plot[i] + y0, color="#e53935", lw=0.95, alpha=0.92,
            label=f"After JAMICA (excluded {excluded})" if i == 0 else None, zorder=3,
        )

    top_pad = max(step_uv * 1.45, float(np.max(before_plot[0])) * 1.15)
    bot_pad = max(step_uv * 1.15, float(np.max(np.abs(before_plot[-1]))) * 1.15)
    ax.set_yticks(y_offsets)
    ax.set_yticklabels(picks, fontsize=9)
    ax.set_xlim(0.0, times[-1])
    ax.set_ylim(-bot_pad, y_offsets[0] + top_pad)
    ax.set_xlabel("Time in window (s)")
    ax.set_ylabel("EEG channel")
    ax.grid(axis="x", color="gray", ls=":", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False)

    bar_x = times[-1] + win_sec * 0.025
    bar_y0 = y_offsets[-1] - step_uv * 0.45
    ax.plot([bar_x, bar_x], [bar_y0, bar_y0 + step_uv], color="black", lw=1.8, clip_on=False)
    ax.text(bar_x + win_sec * 0.015, bar_y0 + step_uv / 2.0, f"{int(step_uv)} uV", va="center", fontsize=9)

    fig.suptitle(
        f"{pair_id} {player} before vs. after JAMICA (trial {trial_num}, {tmin_s:.1f} to {tmin_s + win_sec:.1f} s)",
        fontsize=12, y=0.98,
    )
    fig.subplots_adjust(top=0.90, right=0.89, bottom=0.08, left=0.08)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_ica_diagnostics(pair_id, player, raw_before, raw_after, raw_ica, ica, excluded, events_df):
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    saved = {}

    tmin = max(0.0, float(events_df["onset"].min()) - 2.0)
    tmax = min(float(raw_before.times[-1]), float(events_df["onset"].max()) + 6.0)
    psd_b = raw_before.copy().crop(tmin, tmax).compute_psd(fmin=0.5, fmax=60.0, verbose=False)
    psd_a = raw_after.copy().crop(tmin, tmax).compute_psd(fmin=0.5, fmax=60.0, verbose=False)
    pb_data, freqs = psd_b.get_data(return_freqs=True)
    pa_data, _ = psd_a.get_data(return_freqs=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(freqs, power_to_db_uv(pb_data.mean(axis=0)), label="Before ICA (CAR)", lw=1.8)
    ax.plot(freqs, power_to_db_uv(pa_data.mean(axis=0)), label=f"After JAMICA (excluded {excluded})", lw=1.8)
    ax.axvline(config.LINE_FREQ, color="gray", ls="--", lw=1.0, alpha=0.6, label="50 Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean power (dB re 1 uV^2/Hz)")
    ax.set_title(f"{pair_id} {player} PSD before vs. after eye ICA")
    ax.legend()
    ax.grid(True, alpha=0.3)
    psd_path = fig_dir / "02_psd_before_after_ica.png"
    fig.tight_layout()
    fig.savefig(psd_path, dpi=150)
    plt.close(fig)
    saved["psd"] = str(psd_path)

    n_show = min(20, ica.n_components_)
    figs_comp = ica.plot_components(picks=list(range(n_show)), show=False)
    fig_comp = figs_comp[0] if isinstance(figs_comp, list) else figs_comp
    comp_path = fig_dir / "02_ica_components_top20.png"
    fig_comp.savefig(comp_path, dpi=150)
    plt.close(fig_comp)
    saved["components_top20"] = str(comp_path)

    if excluded:
        for ic_idx, pfig in zip(excluded, ica.plot_properties(raw_ica, picks=excluded, show=False)):
            ppath = fig_dir / f"02_ica_properties_IC{ic_idx:03d}.png"
            pfig.savefig(ppath, dpi=150)
            plt.close(pfig)
            saved[f"ic_{ic_idx:03d}_properties"] = str(ppath)

        start = int(round(float(events_df["onset"].iloc[5]) * raw_before.info["sfreq"]))
        stop = int(round((float(events_df["onset"].iloc[5]) + 15.0) * raw_before.info["sfreq"]))
        ov_fig = ica.plot_overlay(raw_before, exclude=excluded, picks="eeg", start=start, stop=stop, show=False)
        ov_path = fig_dir / "02_ica_overlay.png"
        ov_fig.savefig(ov_path, dpi=150)
        plt.close(ov_fig)
        saved["overlay"] = str(ov_path)

    ch_ov_path = fig_dir / "02_ica_channels_before_after.png"
    plot_channel_overlay(pair_id, player, raw_before, raw_after, excluded, events_df, ch_ov_path)
    saved["channels_before_after"] = str(ch_ov_path)
    return saved


def run(pair_id, player, force=False, reapply_only=False):
    """Preprocess one player and remove eye components with JAMICA."""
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
        events_df = load_pair_metadata(pair_id)["events_df"]
        raw, bads = preprocess_base(raw)
        raw_ica = make_ica_copy(raw, events_df)

        # CAR and bad-channel interpolation reduce the effective rank.
        computed_rank = int(mne.compute_rank(raw_ica, tol="auto", tol_kind="relative", verbose=False)["eeg"])
        rank = min(computed_rank, len(raw_ica.ch_names) - 1 - len(bads))

        if reapply_only:
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            method = str(load_json(excl_json).get("selection_method", "reloaded_json"))
        else:
            try:
                ica = fit_jamica(raw_ica, n_components=rank)
            finally:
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

        saved_excl = [int(i) for i in load_json(excl_json)["exclude"]]
        ica.exclude = saved_excl
        raw_clean = ica.apply(raw.copy(), verbose=False)
        raw_clean.save(clean_fif, overwrite=True, verbose=False)

        figs = save_ica_diagnostics(pair_id, player, raw, raw_clean, raw_ica, ica, saved_excl, events_df)

    qc = {
        "pair_id": pair_id,
        "player": player,
        "bads_interpolated_before_car": bads,
        "resample_sfreq": config.RESAMPLE_SFREQ,
        "reference": "average",
        "ica_fit_filter_hz": [config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ],
        "data_rank": rank,
        "n_components_fitted": int(ica.n_components_),
        "selection_method": method,
        "excluded_eye_components": saved_excl,
        "figures": figs,
    }
    save_json(qc, qc_path)
    print(f"[preprocess] Done {pair_id}/{player}, excluded ICs: {saved_excl}")
    return qc
