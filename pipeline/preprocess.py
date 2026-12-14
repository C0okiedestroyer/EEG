"""Step 02: Single-player preprocessing & spatial ocular artifact correction (JAMICA + ICLabel).

Usage (notebook):
    from pipeline import preprocess
    preprocess.run("sub-01", "player2")

Usage (CLI):
    python -m pipeline.preprocess --pair sub-01 --player player2
    python -m pipeline.preprocess --pair sub-01 --player player2 --reapply-only
"""

from __future__ import annotations

import argparse
import gc
import inspect
import logging
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config
from pipeline.utils import (
    configure_logging,
    load_json,
    load_pair_metadata,
    make_break_annotations,
    power_to_db_uv,
    save_json,
)

logger = logging.getLogger(__name__)


def get_jax_backend_info() -> str:
    """Inspect active JAX backend (GPU vs. CPU) so WSL2 GPU usage is recorded in QC logs."""
    try:
        import jax

        backend = jax.default_backend()
        devices = [str(d) for d in jax.devices()]
        logger.info("JAX backend: %s | devices: %s", backend, devices)
        return f"{backend} ({', '.join(devices)})"
    except Exception as exc:
        logger.warning("JAX backend check skipped: %s", exc)
        return "unknown"


def _clear_jax_memory() -> None:
    """Release JAX compilation caches and collect Python garbage after ICA fitting."""
    try:
        import jax

        jax.clear_caches()
    except Exception:
        pass
    gc.collect()


def fit_jamica_mne(
    raw_ica: mne.io.BaseRaw,
    n_components: int,
    max_iter: int,
    random_state: int,
) -> mne.preprocessing.ICA:
    """Fit JAMICA via jamica's MNE wrapper and return a standard mne.preprocessing.ICA."""
    import jamica

    if not hasattr(jamica, "fit_ica"):
        raise RuntimeError(
            "Installed `jamica` package does not expose `jamica.fit_ica`. "
            "Upgrade with `pip install -U 'jamica[gpu]'`."
        )

    sig = inspect.signature(jamica.fit_ica)
    kwargs: dict[str, Any] = {}
    if "n_components" in sig.parameters:
        kwargs["n_components"] = n_components
    if "max_iter" in sig.parameters:
        kwargs["max_iter"] = max_iter
    if "random_state" in sig.parameters:
        kwargs["random_state"] = random_state
    elif "seed" in sig.parameters:
        kwargs["seed"] = random_state
    if "reject_by_annotation" in sig.parameters:
        kwargs["reject_by_annotation"] = True
    if "verbose" in sig.parameters:
        kwargs["verbose"] = False

    return jamica.fit_ica(raw_ica, **kwargs)


def load_data(pair_id: str, player: config.PlayerId) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    """Load the separated single-player raw FIF from Step 01 and BIDS events.tsv."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    split_fif = p_dir / f"{pair_id}_{player}_split_raw.fif"
    if not split_fif.exists():
        raise FileNotFoundError(f"Run pipeline.split.run({pair_id!r}) first; missing {split_fif}.")
    raw = mne.io.read_raw_fif(split_fif, preload=True, verbose=False)
    meta = load_pair_metadata(pair_id)
    return raw, meta.events_df


def preprocess_base(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, list[str]]:
    """Interpolate bad channels BEFORE CAR, downsample to 256 Hz, then apply CAR."""
    bads = list(raw.info["bads"])
    if bads:
        logger.info("Interpolating bad channels before CAR: %s", bads)
        raw.interpolate_bads(reset_bads=True, verbose=False)

    logger.info("Resampling %.0f Hz -> %.0f Hz ...", raw.info["sfreq"], config.RESAMPLE_SFREQ)
    raw.resample(config.RESAMPLE_SFREQ, npad="auto", verbose=False)

    # Apply CAR strictly on this player's 64 channels
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw, bads


def build_ica_fitting_copy(raw: mne.io.BaseRaw, events_df: pd.DataFrame) -> mne.io.BaseRaw:
    """Create the 1-100 Hz + 50 Hz notch copy required for JAMICA & ICLabel (breaks annotated)."""
    raw_ica = raw.copy()
    raw_ica.filter(
        l_freq=config.ICA_FIT_L_FREQ,
        h_freq=config.ICA_FIT_H_FREQ,
        fir_design="firwin",
        verbose=False,
    )
    raw_ica.notch_filter(freqs=[config.LINE_FREQ], fir_design="firwin", verbose=False)
    raw_ica.set_annotations(make_break_annotations(events_df, float(raw_ica.times[-1])))
    return raw_ica


def select_major_eye_components(
    raw_ica: mne.io.BaseRaw,
    ica: mne.preprocessing.ICA,
) -> tuple[list[int], pd.DataFrame, str]:
    """Identify ONLY major ocular (eye blink/movement) components using mne-icalabel."""
    try:
        from mne_icalabel import label_components

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The provided Raw")
            ic_result = label_components(raw_ica, ica, method="iclabel")

        labels = ic_result["labels"]
        probs = np.asarray(ic_result["y_pred_proba"], dtype=float)

        rows = []
        eye_candidates: list[tuple[float, int]] = []
        for idx, (lbl, prob) in enumerate(zip(labels, probs)):
            is_major_eye = (lbl == "eye blink") and (prob >= config.ICLABEL_EYE_PROB_THRESHOLD)
            rows.append(
                {
                    "component": f"ICA{idx:03d}",
                    "ic_index": idx,
                    "predicted_label": lbl,
                    "probability": round(float(prob), 4),
                    "candidate_major_eye": bool(is_major_eye),
                }
            )
            if is_major_eye:
                eye_candidates.append((float(prob), idx))

        eye_candidates.sort(reverse=True)
        excluded = [idx for _, idx in eye_candidates[: config.ICA_MAX_EYE_COMPONENTS]]

        labels_df = pd.DataFrame(rows)
        labels_df["excluded"] = labels_df["ic_index"].isin(excluded)
        method_desc = f"mne-icalabel (eye blink >= {config.ICLABEL_EYE_PROB_THRESHOLD:.2f})"
        return excluded, labels_df, method_desc

    except Exception as exc:
        logger.warning("mne-icalabel unavailable (%s); falling back to Fp1/Fp2 EOG proxy.", exc)
        eog_inds, scores = ica.find_bads_eog(
            raw_ica,
            ch_name=list(config.FALLBACK_EOG_CHANNELS),
            threshold=config.FALLBACK_EOG_Z_THRESHOLD,
            verbose=False,
        )
        max_scores = np.max(np.abs(np.atleast_2d(scores)), axis=0)
        sorted_inds = sorted({int(i) for i in eog_inds}, key=lambda i: max_scores[i], reverse=True)
        excluded = sorted_inds[: config.ICA_MAX_EYE_COMPONENTS]
        labels_df = pd.DataFrame(
            {
                "component": [f"ICA{i:03d}" for i in range(ica.n_components_)],
                "ic_index": list(range(ica.n_components_)),
                "predicted_label": [
                    "eye_proxy" if i in excluded else "kept" for i in range(ica.n_components_)
                ],
                "probability": np.round(max_scores, 4),
                "excluded": [i in excluded for i in range(ica.n_components_)],
            }
        )
        return excluded, labels_df, "fallback find_bads_eog (Fp1/Fp2)"


def find_best_blink_window(
    raw_before: mne.io.BaseRaw,
    raw_after: mne.io.BaseRaw,
    events_df: pd.DataFrame,
    window_sec: float = config.OVERLAY_WINDOW_SEC,
) -> tuple[float, int]:
    """Select an active 5 s trial window with strong, clean ocular ICA correction."""
    sfreq = float(raw_before.info["sfreq"])
    n_win = int(round(window_sec * sfreq))
    max_start = raw_before.n_times - n_win - 1

    frontal_picks = [ch for ch in ("Fp1", "Fp2", "AF7", "AF8", "Fpz") if ch in raw_before.ch_names]
    if not frontal_picks:
        frontal_picks = raw_before.ch_names[:6]

    data_b = raw_before.get_data(picks=frontal_picks) * 1e6
    data_a = raw_after.get_data(picks=frontal_picks) * 1e6

    candidates: list[tuple[float, float, float, int]] = []
    for idx, row in enumerate(events_df.itertuples(index=False)):
        onset_s = float(row.onset)
        s0 = int(round(onset_s * sfreq))
        s1 = s0 + n_win
        if s0 < 0 or s0 > max_start or s1 > raw_before.n_times:
            continue

        seg_b = data_b[:, s0:s1]
        seg_a = data_a[:, s0:s1]
        centered_b = seg_b - np.median(seg_b, axis=1, keepdims=True)
        centered_a = seg_a - np.median(seg_a, axis=1, keepdims=True)
        diff = np.abs(centered_b - centered_a)

        blink_score = float(np.mean(np.maximum(diff - 25.0, 0.0)))
        clean_amp = float(np.percentile(np.abs(centered_a), 99))
        trial_num = int(getattr(row, "trial_num", idx + 1))
        candidates.append((blink_score, clean_amp, onset_s, trial_num))

    if not candidates:
        fallback_trial = int(events_df["trial_num"].iloc[5]) if "trial_num" in events_df else 6
        return float(events_df["onset"].iloc[5]), fallback_trial

    clean_cands = [c for c in candidates if c[1] < 180.0 and c[0] > 0.0]
    pool = clean_cands or candidates
    best = max(pool, key=lambda item: item[0])
    return best[2], best[3]


def plot_channels_before_after_overlay(
    pair_id: str,
    player: config.PlayerId,
    raw_before: mne.io.BaseRaw,
    raw_after: mne.io.BaseRaw,
    excluded: list[int],
    events_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot EEGLAB eegplot()-style stacked EEG traces: dark = before ICA, red = after JAMICA."""
    ch_picks = [ch for ch in config.OVERLAY_CHANNELS if ch in raw_before.ch_names]
    if not ch_picks:
        ch_picks = raw_before.ch_names[:15]

    sfreq = float(raw_before.info["sfreq"])
    win_sec = float(config.OVERLAY_WINDOW_SEC)
    n_win = int(round(win_sec * sfreq))

    if excluded:
        tmin_s, trial_num = find_best_blink_window(raw_before, raw_after, events_df, win_sec)
    else:
        tmin_s = float(events_df["onset"].iloc[5])
        trial_num = int(events_df["trial_num"].iloc[5]) if "trial_num" in events_df else 6

    s0 = int(round(tmin_s * sfreq))
    s1 = min(s0 + n_win, raw_before.n_times)
    times = np.arange(s1 - s0) / sfreq

    before_uv = raw_before.get_data(picks=ch_picks, start=s0, stop=s1) * 1e6
    after_uv = raw_after.get_data(picks=ch_picks, start=s0, stop=s1) * 1e6

    # Align each channel on quiet (non-blink) samples so background EEG overlaps cleanly
    diff_uv = np.abs(before_uv - after_uv)
    before_plot = np.empty_like(before_uv)
    after_plot = np.empty_like(after_uv)
    for i in range(len(ch_picks)):
        quiet = diff_uv[i] <= np.percentile(diff_uv[i], 50)
        if not np.any(quiet):
            quiet = np.ones(before_uv.shape[1], dtype=bool)
        before_plot[i] = before_uv[i] - np.median(before_uv[i, quiet])
        after_plot[i] = after_uv[i] - np.median(after_uv[i, quiet])

    amp_ref = float(np.percentile(np.abs(before_plot), 99))
    step_uv = max(75.0, min(200.0, float(np.ceil(amp_ref * 0.75 / 25.0) * 25.0)))
    scale_bar_uv = step_uv

    n_ch = len(ch_picks)
    y_offsets = np.arange(n_ch - 1, -1, -1) * step_uv

    fig, ax = plt.subplots(figsize=(12.2, 7.5))
    try:
        for i in range(n_ch):
            y0 = y_offsets[i]
            ax.plot(
                times,
                before_plot[i] + y0,
                color="#141b4d",
                lw=0.95,
                label="Before ICA rejection (uncleaned CAR)" if i == 0 else None,
                zorder=2,
            )
            ax.plot(
                times,
                after_plot[i] + y0,
                color="#e53935",
                lw=0.95,
                alpha=0.92,
                label=f"After JAMICA rejection (excluded {excluded})" if i == 0 else None,
                zorder=3,
            )

        top_pad = max(step_uv * 1.45, float(np.max(before_plot[0])) * 1.15)
        bot_pad = max(step_uv * 1.15, float(np.max(np.abs(before_plot[-1]))) * 1.15)

        ax.set_yticks(y_offsets)
        ax.set_yticklabels(ch_picks, fontsize=9)
        ax.set_xlim(0.0, times[-1])
        ax.set_ylim(-bot_pad, y_offsets[0] + top_pad)
        ax.set_xlabel("Time in window (s)", fontsize=10)
        ax.set_ylabel("EEG Channel (Frontal -> Central/Occipital)", fontsize=10)
        ax.grid(axis="x", color="gray", ls=":", alpha=0.35)
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=9.5
        )

        # Vertical uV scale bar on the right margin (EEGLAB eegplot style)
        bar_x = times[-1] + win_sec * 0.025
        bar_y0 = y_offsets[-1] - step_uv * 0.45
        tick_w = win_sec * 0.01
        ax.plot([bar_x, bar_x], [bar_y0, bar_y0 + scale_bar_uv], color="black", lw=1.8, clip_on=False)
        ax.plot([bar_x - tick_w, bar_x + tick_w], [bar_y0, bar_y0], color="black", lw=1.4, clip_on=False)
        ax.plot(
            [bar_x - tick_w, bar_x + tick_w],
            [bar_y0 + scale_bar_uv, bar_y0 + scale_bar_uv],
            color="black",
            lw=1.4,
            clip_on=False,
        )
        ax.text(
            bar_x + win_sec * 0.018,
            bar_y0 + scale_bar_uv / 2.0,
            f"{int(scale_bar_uv)} µV",
            va="center",
            ha="left",
            fontsize=9,
        )

        fig.suptitle(
            f"{pair_id} {player}: Before (dark) vs. After JAMICA (red) — "
            f"Trial {trial_num} (t = {tmin_s:.1f}-{tmin_s + win_sec:.1f} s)",
            fontsize=12,
            y=0.98,
        )
        fig.subplots_adjust(top=0.90, right=0.89, bottom=0.08, left=0.08)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def save_ica_diagnostics(
    pair_id: str,
    player: config.PlayerId,
    raw_before: mne.io.BaseRaw,
    raw_after: mne.io.BaseRaw,
    raw_ica: mne.io.BaseRaw,
    ica: mne.preprocessing.ICA,
    excluded: list[int],
    events_df: pd.DataFrame,
) -> dict[str, str]:
    """Generate and save QC plots: PSD before/after, ICA topomaps, eye properties, overlays."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    saved_figs: dict[str, str] = {}

    # 1. Before vs. After ICA Power Spectral Density (active task window)
    tmin = max(0.0, float(events_df["onset"].min()) - 2.0)
    tmax = min(float(raw_before.times[-1]), float(events_df["onset"].max()) + 6.0)
    psd_b = raw_before.copy().crop(tmin, tmax).compute_psd(fmin=0.5, fmax=60.0, verbose=False)
    psd_a = raw_after.copy().crop(tmin, tmax).compute_psd(fmin=0.5, fmax=60.0, verbose=False)
    pb_data, freqs = psd_b.get_data(return_freqs=True)
    pa_data, _ = psd_a.get_data(return_freqs=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    try:
        ax.plot(freqs, power_to_db_uv(pb_data.mean(axis=0)), label="Before ICA (CAR, unfiltered)", lw=1.8)
        ax.plot(
            freqs,
            power_to_db_uv(pa_data.mean(axis=0)),
            label=f"After JAMICA (excluded {excluded})",
            lw=1.8,
        )
        ax.axvline(
            config.LINE_FREQ,
            color="gray",
            ls="--",
            lw=1.0,
            alpha=0.6,
            label=f"{config.LINE_FREQ:.0f} Hz line noise",
        )
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Mean Power (dB re 1 uV^2/Hz)")
        ax.set_title(f"{pair_id} {player}: PSD Before vs. After Spatial Eye-ICA (No Temporal Filtering)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        psd_path = fig_dir / "02_psd_before_after_ica.png"
        fig.tight_layout()
        fig.savefig(psd_path, dpi=150)
    finally:
        plt.close(fig)
    saved_figs["psd"] = str(psd_path)

    # 2. First 20 ICA component topographies
    n_show = min(20, ica.n_components_)
    figs_comp = ica.plot_components(picks=list(range(n_show)), show=False)
    fig_comp = figs_comp[0] if isinstance(figs_comp, list) else figs_comp
    try:
        comp_path = fig_dir / "02_ica_components_top20.png"
        fig_comp.savefig(comp_path, dpi=150)
    finally:
        plt.close(fig_comp)
    saved_figs["components_top20"] = str(comp_path)

    # 3. Detailed MNE properties & MNE overlay for excluded eye ICs
    if excluded:
        prop_figs = ica.plot_properties(raw_ica, picks=excluded, show=False)
        for ic_idx, pfig in zip(excluded, prop_figs):
            try:
                ppath = fig_dir / f"02_ica_properties_IC{ic_idx:03d}.png"
                pfig.savefig(ppath, dpi=150)
            finally:
                plt.close(pfig)
            saved_figs[f"ic_{ic_idx:03d}_properties"] = str(ppath)

        start_s = int(round(float(events_df["onset"].iloc[5]) * raw_before.info["sfreq"]))
        stop_s = int(round((float(events_df["onset"].iloc[5]) + 15.0) * raw_before.info["sfreq"]))
        ov_fig = ica.plot_overlay(
            raw_before, exclude=excluded, picks="eeg", start=start_s, stop=stop_s, show=False
        )
        try:
            ov_path = fig_dir / "02_ica_overlay.png"
            ov_fig.savefig(ov_path, dpi=150)
        finally:
            plt.close(ov_fig)
        saved_figs["overlay"] = str(ov_path)

    # 4. EEGLAB-style stacked multi-channel overlay (dark = before ICA, red = after JAMICA)
    ch_ov_path = fig_dir / "02_ica_channels_before_after.png"
    plot_channels_before_after_overlay(
        pair_id=pair_id,
        player=player,
        raw_before=raw_before,
        raw_after=raw_after,
        excluded=excluded,
        events_df=events_df,
        out_path=ch_ov_path,
    )
    saved_figs["channels_before_after"] = str(ch_ov_path)

    return saved_figs


def run(
    pair_id: str,
    player: config.PlayerId,
    *,
    force: bool = False,
    reapply_only: bool = False,
) -> dict[str, Any]:
    """Preprocess one player and remove major ocular artifacts spatially with JAMICA."""
    valid_player = config.validate_player(player)
    p_dir = config.get_player_deriv_dir(pair_id, valid_player)
    ica_path = p_dir / f"{pair_id}_{valid_player}-ica.fif"
    excl_json_path = p_dir / f"{pair_id}_{valid_player}_ica_exclude.json"
    labels_csv_path = p_dir / f"{pair_id}_{valid_player}_ica_labels.csv"
    clean_fif_path = p_dir / f"{pair_id}_{valid_player}_clean_raw.fif"
    qc_path = p_dir / "02_ica_qc.json"

    if not force and not reapply_only and clean_fif_path.exists() and qc_path.exists():
        logger.info("[Skip] Step 02 already cached for %s/%s.", pair_id, valid_player)
        return load_json(qc_path)

    if reapply_only and not (ica_path.exists() and excl_json_path.exists()):
        raise FileNotFoundError(
            f"--reapply-only requires existing {ica_path.name} and {excl_json_path.name} in {p_dir}."
        )

    p_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Preprocessing + JAMICA ocular correction for %s / %s ...", pair_id, valid_player)
    with mne.use_log_level("WARNING"):
        jax_info = get_jax_backend_info()
        raw, events_df = load_data(pair_id, valid_player)
        raw, bads = preprocess_base(raw)
        raw_ica = build_ica_fitting_copy(raw, events_df)

        # Exact rank computation (never use raw channel count after CAR + interpolation)
        computed_rank = int(
            mne.compute_rank(raw_ica, tol="auto", tol_kind="relative", verbose=False)["eeg"]
        )
        theoretical_rank = len(raw_ica.ch_names) - 1 - len(bads)
        rank = min(computed_rank, theoretical_rank)
        logger.info(
            "Channels: %d | Bads interpolated: %d | Data rank: %d",
            len(raw_ica.ch_names),
            len(bads),
            rank,
        )

        if reapply_only:
            logger.info("Reapply-only: reloading %s and %s.", ica_path.name, excl_json_path.name)
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            excl_payload = load_json(excl_json_path)
            selection_method = str(excl_payload.get("selection_method", "reloaded_json"))
        else:
            logger.info(
                "Fitting JAMICA via jamica.fit_ica(n_components=%d, max_iter=%d) ...",
                rank,
                config.ICA_MAX_ITER,
            )
            try:
                ica = fit_jamica_mne(
                    raw_ica=raw_ica,
                    n_components=rank,
                    max_iter=config.ICA_MAX_ITER,
                    random_state=config.ICA_RANDOM_STATE,
                )
            finally:
                _clear_jax_memory()

            ica.save(ica_path, overwrite=True, verbose=False)
            excluded, labels_df, selection_method = select_major_eye_components(raw_ica, ica)
            labels_df.to_csv(labels_csv_path, index=False)

            save_json(
                {
                    "pair_id": pair_id,
                    "player": valid_player,
                    "selection_method": selection_method,
                    "exclude": excluded,
                    "note": (
                        "Edit 'exclude' after inspecting 02_ica_components_top20.png "
                        "and re-run with reapply_only=True."
                    ),
                },
                excl_json_path,
            )

        # Reload exclusion indices from disk and apply spatially to UNFILTERED CAR raw
        saved_excl = [int(i) for i in load_json(excl_json_path)["exclude"]]
        ica.exclude = saved_excl
        raw_clean = ica.apply(raw.copy(), verbose=False)

        raw_clean.save(clean_fif_path, overwrite=True, verbose=False)
        saved_figs = save_ica_diagnostics(
            pair_id, valid_player, raw, raw_clean, raw_ica, ica, saved_excl, events_df
        )

    qc: dict[str, Any] = {
        "pair_id": pair_id,
        "player": valid_player,
        "jax_backend": jax_info,
        "bads_interpolated_before_car": bads,
        "resample_sfreq": config.RESAMPLE_SFREQ,
        "reference": "average",
        "ica_fit_filter_hz": [config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ],
        "analysis_temporal_filter": "None (spatial ICA only — zero temporal smearing)",
        "ica_method": config.ICA_METHOD,
        "data_rank": rank,
        "n_components_fitted": int(ica.n_components_),
        "n_iter": int(getattr(ica, "n_iter_", -1)),
        "selection_method": selection_method,
        "excluded_eye_components": saved_excl,
        "figures": saved_figs,
    }
    save_json(qc, qc_path)
    logger.info("Step 02 complete for %s/%s. Excluded eye ICs: %s", pair_id, valid_player, saved_excl)
    return qc


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Step 02: Preprocess & remove major eye ICs with JAMICA."
    )
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=config.PLAYERS)
    parser.add_argument("--force", action="store_true", help="Refit JAMICA even if cached")
    parser.add_argument(
        "--reapply-only",
        action="store_true",
        help="Skip fitting JAMICA and reapply edited *_ica_exclude.json to raw data.",
    )
    args = parser.parse_args()
    run(args.pair, args.player, force=args.force, reapply_only=args.reapply_only)


if __name__ == "__main__":
    main()
