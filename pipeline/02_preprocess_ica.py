"""Step 02: Single-player preprocessing & spatial ocular artifact correction (JAMICA + ICLabel).

Follows WBS 04/05 best practices & Prof. Ehinger's Milestone 2 feedback:
1. Interpolate bad channels (from participants.tsv) BEFORE CAR so noise does not spread.
2. Downsample 2048 -> 256 Hz (built-in anti-aliasing filter).
3. Apply Common Average Reference (CAR) strictly to this single player's 64 channels.
4. Fit JAMICA (GPU-accelerated via JAX in WSL2) using jamica's native MNE wrapper
   on a temporary 1-100 Hz + 50 Hz notch copy with inter-block breaks annotated as
   BAD_break, using exact data rank (n_components = rank, never raw channel count).
5. Classify ICs with mne-icalabel and remove ONLY major eye components (eye blink
   probability >= 0.80, max 3 ICs — "when in doubt, keep it").
6. Save IC exclusion indices to JSON, reload them, and apply ICA back onto the
   UNFILTERED CAR data so ICA acts strictly as a spatial filter (zero temporal smearing).

Usage:
    python pipeline/02_preprocess_ica.py --pair sub-01 --player player1
    python pipeline/02_preprocess_ica.py --pair sub-01 --player player2 --reapply-only
"""

from __future__ import annotations

import argparse
import inspect
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.utils import (
    load_json,
    load_pair_metadata,
    make_break_annotations,
    save_json,
)

mne.set_log_level("WARNING")
warnings.filterwarnings("ignore", message="The provided Raw")


def log_jax_backend() -> str:
    """Print active JAX backend (GPU vs. CPU) so WSL2 GPU usage is verified."""
    try:
        import jax
        backend = jax.default_backend()
        devices = [str(d) for d in jax.devices()]
        print(f"  JAX backend: {backend} | devices: {devices}")
        return f"{backend} ({', '.join(devices)})"
    except Exception as exc:
        print(f"  JAX backend check skipped: {exc}")
        return "unknown"


def fit_jamica_mne(
    raw_ica: mne.io.BaseRaw,
    n_components: int,
    max_iter: int,
    random_state: int,
) -> mne.preprocessing.ICA:
    """Fit JAMICA via jamica's native MNE wrapper and return a standard mne.preprocessing.ICA."""
    import jamica

    if hasattr(jamica, "fit_ica"):
        fit_fn = jamica.fit_ica
        sig = inspect.signature(fit_fn)
        kwargs: dict[str, object] = {}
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
        return fit_fn(raw_ica, **kwargs)

    # Fallback if an older/custom jamica build only exposes Amica / AmicaConfig
    from jamica import Amica, AmicaConfig

    data = raw_ica.get_data(picks="eeg", reject_by_annotation="omit")
    cfg_sig = inspect.signature(AmicaConfig)
    cfg_kwargs: dict[str, object] = {}
    if "n_components" in cfg_sig.parameters:
        cfg_kwargs["n_components"] = n_components
    if "max_iter" in cfg_sig.parameters:
        cfg_kwargs["max_iter"] = max_iter
    if "random_state" in cfg_sig.parameters:
        cfg_kwargs["random_state"] = random_state
    elif "seed" in cfg_sig.parameters:
        cfg_kwargs["seed"] = random_state

    model = Amica(AmicaConfig(**cfg_kwargs)).fit(data)
    ica = mne.preprocessing.ICA(n_components=n_components, method="infomax", random_state=random_state)
    ica.info = raw_ica.info.copy()
    ica.ch_names = list(raw_ica.ch_names)
    ica.n_components_ = n_components
    ica._pre_whitener = np.ones((len(ica.ch_names), 1))
    ica.pca_mean_ = data.mean(axis=1)
    ica.pca_components_ = np.eye(len(ica.ch_names))
    ica.pca_explained_variance_ = np.ones(len(ica.ch_names))
    ica.unmixing_matrix_ = np.asarray(model.unmixing_matrix)
    ica.mixing_matrix_ = np.linalg.pinv(ica.unmixing_matrix_)
    return ica


def load_data(pair_id: str, player: str) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    """Load the separated single-player raw FIF from Step 01 and events.tsv."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    split_fif = p_dir / f"{pair_id}_{player}_split_raw.fif"
    if not split_fif.exists():
        raise FileNotFoundError(f"Run Step 01 first; missing {split_fif}")
    raw = mne.io.read_raw_fif(split_fif, preload=True, verbose=False)
    meta = load_pair_metadata(pair_id)
    return raw, meta["events_df"]


def preprocess_base(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, list[str]]:
    """Interpolate bad channels BEFORE CAR, downsample to 256 Hz, then apply CAR."""
    bads = list(raw.info["bads"])
    if bads:
        print(f"  Interpolating bad channels before CAR: {bads}")
        raw.interpolate_bads(reset_bads=True, verbose=False)

    print(f"  Resampling {raw.info['sfreq']:.0f} Hz -> {config.RESAMPLE_SFREQ:.0f} Hz ...")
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

    # Mark inter-block breaks as BAD_break so JAMICA trains only on active task data
    raw_ica.set_annotations(make_break_annotations(events_df, float(raw_ica.times[-1])))
    return raw_ica


def select_major_eye_components(
    raw_ica: mne.io.BaseRaw,
    ica: mne.preprocessing.ICA,
) -> tuple[list[int], pd.DataFrame, str]:
    """Identify ONLY major ocular (eye blink/movement) components using mne-icalabel."""
    try:
        from mne_icalabel import label_components

        ic_result = label_components(raw_ica, ica, method="iclabel")
        labels = ic_result["labels"]
        probs = np.asarray(ic_result["y_pred_proba"], dtype=float)

        rows = []
        eye_candidates = []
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

        # Keep only the strongest major eye components (capped to avoid over-cleaning)
        eye_candidates.sort(reverse=True)
        excluded = [idx for _, idx in eye_candidates[: config.ICA_MAX_EYE_COMPONENTS]]

        labels_df = pd.DataFrame(rows)
        labels_df["excluded"] = labels_df["ic_index"].isin(excluded)
        return excluded, labels_df, f"mne-icalabel (eye blink >= {config.ICLABEL_EYE_PROB_THRESHOLD:.2f})"

    except Exception as exc:
        print(f"  WARNING: mne-icalabel unavailable ({exc}); falling back to Fp1/Fp2 EOG proxy.")
        eog_inds, scores = ica.find_bads_eog(
            raw_ica,
            ch_name=config.FALLBACK_EOG_CHANNELS,
            threshold=config.FALLBACK_EOG_Z_THRESHOLD,
            verbose=False,
        )
        max_scores = np.max(np.abs(np.atleast_2d(scores)), axis=0)
        eog_inds = sorted(set(int(i) for i in eog_inds), key=lambda i: max_scores[i], reverse=True)
        excluded = eog_inds[: config.ICA_MAX_EYE_COMPONENTS]
        labels_df = pd.DataFrame(
            {
                "component": [f"ICA{i:03d}" for i in range(ica.n_components_)],
                "ic_index": list(range(ica.n_components_)),
                "predicted_label": ["eye_proxy" if i in excluded else "kept" for i in range(ica.n_components_)],
                "probability": np.round(max_scores, 4),
                "excluded": [i in excluded for i in range(ica.n_components_)],
            }
        )
        return excluded, labels_df, "fallback find_bads_eog (Fp1/Fp2)"


def save_ica_diagnostics(
    pair_id: str,
    player: str,
    raw_before: mne.io.BaseRaw,
    raw_after: mne.io.BaseRaw,
    raw_ica: mne.io.BaseRaw,
    ica: mne.preprocessing.ICA,
    excluded: list[int],
    events_df: pd.DataFrame,
) -> dict[str, str]:
    """Generate and save QC plots: PSD before/after, ICA topomaps, eye properties, overlay."""
    fig_dir = config.get_fig_dir(pair_id, player)
    saved_figs: dict[str, str] = {}

    # 1. Before vs. After ICA Power Spectral Density (active task window)
    tmin = max(0.0, float(events_df["onset"].min()) - 2.0)
    tmax = min(float(raw_before.times[-1]), float(events_df["onset"].max()) + 6.0)
    psd_b = raw_before.copy().crop(tmin, tmax).compute_psd(fmin=0.5, fmax=60.0, verbose=False)
    psd_a = raw_after.copy().crop(tmin, tmax).compute_psd(fmin=0.5, fmax=60.0, verbose=False)
    pb_data, freqs = psd_b.get_data(return_freqs=True)
    pa_data, _ = psd_a.get_data(return_freqs=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(freqs, 10 * np.log10(pb_data.mean(axis=0) * 1e12 + 1e-20), label="Before ICA (CAR, unfiltered)", lw=1.8)
    ax.plot(freqs, 10 * np.log10(pa_data.mean(axis=0) * 1e12 + 1e-20), label=f"After JAMICA (excluded {excluded})", lw=1.8)
    ax.axvline(50.0, color="gray", ls="--", lw=1.0, alpha=0.6, label="50 Hz line noise")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Power (dB re 1 uV^2/Hz)")
    ax.set_title(f"{pair_id} {player}: PSD Before vs. After Spatial Eye-ICA (No Temporal Filtering)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    psd_path = fig_dir / "02_psd_before_after_ica.png"
    fig.tight_layout()
    fig.savefig(psd_path, dpi=150)
    plt.close(fig)
    saved_figs["psd"] = str(psd_path)

    # 2. First 20 ICA component topographies (for visual verification)
    n_show = min(20, ica.n_components_)
    figs_comp = ica.plot_components(picks=list(range(n_show)), show=False)
    fig_comp = figs_comp[0] if isinstance(figs_comp, list) else figs_comp
    comp_path = fig_dir / "02_ica_components_top20.png"
    fig_comp.savefig(comp_path, dpi=150)
    plt.close(fig_comp)
    saved_figs["components_top20"] = str(comp_path)

    # 3. Detailed MNE properties (topoplot, segment image, spectrum, variance) for excluded eye ICs
    if excluded:
        prop_figs = ica.plot_properties(raw_ica, picks=excluded, show=False)
        for ic_idx, pfig in zip(excluded, prop_figs):
            ppath = fig_dir / f"02_ica_properties_IC{ic_idx:03d}.png"
            pfig.savefig(ppath, dpi=150)
            plt.close(pfig)
            saved_figs[f"ic_{ic_idx:03d}_properties"] = str(ppath)

        # 4. Before/after overlay on a 15 s active task segment (WBS 05 step 6)
        start_s = int(round((float(events_df["onset"].iloc[5])) * raw_before.info["sfreq"]))
        stop_s = int(round((float(events_df["onset"].iloc[5]) + 15.0) * raw_before.info["sfreq"]))
        ov_fig = ica.plot_overlay(raw_before, exclude=excluded, picks="eeg", start=start_s, stop=stop_s, show=False)
        ov_path = fig_dir / "02_ica_overlay.png"
        ov_fig.savefig(ov_path, dpi=150)
        plt.close(ov_fig)
        saved_figs["overlay"] = str(ov_path)

    return saved_figs


def run(pair_id: str, player: str, reapply_only: bool = False) -> None:
    print(f"[Step 02] Preprocessing + JAMICA ocular correction for {pair_id} / {player} ...")
    p_dir = config.get_player_deriv_dir(pair_id, player)
    ica_path = p_dir / f"{pair_id}_{player}-ica.fif"
    excl_json_path = p_dir / f"{pair_id}_{player}_ica_exclude.json"
    labels_csv_path = p_dir / f"{pair_id}_{player}_ica_labels.csv"
    clean_fif_path = p_dir / f"{pair_id}_{player}_clean_raw.fif"

    jax_info = log_jax_backend()
    raw, events_df = load_data(pair_id, player)
    raw, bads = preprocess_base(raw)
    raw_ica = build_ica_fitting_copy(raw, events_df)

    # Exact rank computation (WBS 05: never use raw channel count after CAR + interpolation)
    computed_rank = int(mne.compute_rank(raw_ica, tol="auto", tol_kind="relative", verbose=False)["eeg"])
    theoretical_rank = len(raw_ica.ch_names) - 1 - len(bads)
    rank = min(computed_rank, theoretical_rank)
    print(f"  Channels: {len(raw_ica.ch_names)} | Bads interpolated: {len(bads)} | Data rank: {rank}")

    if reapply_only and ica_path.exists() and excl_json_path.exists():
        print(f"  --reapply-only: reloading saved JAMICA ({ica_path.name}) and {excl_json_path.name}")
        ica = mne.preprocessing.read_ica(ica_path, verbose=False)
        excl_payload = load_json(excl_json_path)
        excluded = [int(i) for i in excl_payload["exclude"]]
        selection_method = excl_payload.get("selection_method", "reloaded_json")
    else:
        print(f"  Fitting JAMICA via jamica.fit_ica(n_components={rank}, max_iter={config.ICA_MAX_ITER}) ...")
        ica = fit_jamica_mne(
            raw_ica=raw_ica,
            n_components=rank,
            max_iter=config.ICA_MAX_ITER,
            random_state=config.ICA_RANDOM_STATE,
        )
        ica.save(ica_path, overwrite=True, verbose=False)

        excluded, labels_df, selection_method = select_major_eye_components(raw_ica, ica)
        labels_df.to_csv(labels_csv_path, index=False)

        # Save exclusion indices to JSON (editable for manual visual verification!)
        save_json(
            {
                "pair_id": pair_id,
                "player": player,
                "selection_method": selection_method,
                "exclude": excluded,
                "note": "Edit 'exclude' after inspecting 02_ica_components_top20.png and re-run with --reapply-only.",
            },
            excl_json_path,
        )

    # Reload exclusion indices from disk and apply spatially to UNFILTERED CAR raw (WBS 05)
    saved_excl = [int(i) for i in load_json(excl_json_path)["exclude"]]
    ica.exclude = saved_excl
    raw_clean = ica.apply(raw.copy(), verbose=False)

    # Save cleaned continuous raw & diagnostics
    raw_clean.save(clean_fif_path, overwrite=True, verbose=False)
    saved_figs = save_ica_diagnostics(pair_id, player, raw, raw_clean, raw_ica, ica, saved_excl, events_df)

    qc = {
        "pair_id": pair_id,
        "player": player,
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
    save_json(qc, p_dir / "02_ica_qc.json")
    print(f"[Step 02] Done for {pair_id}/{player}. Excluded major eye ICs: {saved_excl}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 02: Preprocess & remove major eye ICs with JAMICA.")
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=["player1", "player2"])
    parser.add_argument(
        "--reapply-only",
        action="store_true",
        help="Skip fitting JAMICA and reapply edited *_ica_exclude.json to raw data.",
    )
    args = parser.parse_args()
    run(args.pair, args.player, reapply_only=args.reapply_only)
