import gc
import inspect
import warnings

import mne
import numpy as np
import pandas as pd

import config
from pipeline import split
from pipeline.utils import (
    cache_reason,
    load_events,
    load_json,
    make_break_annotations,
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
        "random_state": config.ICA_SEED,
        "seed": config.ICA_SEED,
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
    """Use MNE for the paper reconstruction. We resample before channel repair."""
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
        (
            (float(prob), idx)
            for idx, (lbl, prob) in enumerate(zip(res["labels"], probs))
            if lbl == "eye blink" and prob >= config.ICLABEL_EYE_PROB
        ),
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


def _has_valid_fif(path):
    """Return True if a FIF file exists and does not end in crash-zeroed bytes."""
    if not path.exists() or path.stat().st_size < 100_000:
        return False
    with path.open("rb") as fh:
        fh.seek(-100_000, 2)
        return fh.read(100_000).count(b"\x00") < 50_000


def fit_settings():
    return dict(
        resample_sfreq=config.RESAMPLE_SFREQ,
        reference="average",
        ica_fit_filter_hz=[config.ICA_FIT_L_FREQ, config.ICA_FIT_H_FREQ],
        ica_line_noise_method="zapline",
        line_freq=config.LINE_FREQ,
        ica_seed=config.ICA_SEED,
        break_sec=config.BLOCK_BREAK_MIN_SEC,
    )


def check_ica(pair, player):
    """The model depends on the split and breaks. The clean EEG also depends on exclusions."""
    d = config.get_split_player_dir(pair, player)
    stem = f"{pair}_{player}"
    source = d / f"{stem}_split_raw.fif"
    model = d / f"{stem}-ica.fif"
    labels = d / f"{stem}_ica_labels.csv"
    exclusions = d / f"{stem}_ica_exclude.json"
    clean = d / f"{stem}_clean_raw.fif"
    qc = d / "02_ica_qc.json"
    reason = split.cache_issue(pair, player)
    if reason:
        return "fit", f"Check Split first. {reason}"
    settings = dict(
        fit_settings(),
        pair_id=pair,
        player=player,
        bads_interpolated_before_car=load_json(d / "01_split_qc.json")["bads_from_participants_tsv"],
    )
    original = dict(ica_seed=42, line_freq=50, break_sec=6)
    reason = cache_reason(
        [source, config.get_pair_paths(pair)["events_tsv"]],
        [model, labels, qc],
        qc=qc,
        settings=settings,
        legacy=original,
    )
    if reason or model.stat().st_mtime_ns > labels.stat().st_mtime_ns:
        return "fit", reason or "Model newer than its labels"
    try:
        excluded = load_json(exclusions)["exclude"]
        info = load_json(qc)
        if not isinstance(excluded, list) or not all(
            type(i) is int and 0 <= i < info["n_components_fitted"] for i in excluded
        ):
            return "review", f"Check component IDs in {exclusions.name}"
    except (OSError, KeyError, TypeError, ValueError):
        return "review", f"Restore {exclusions.name} before applying ICA"
    if (info.get("eye_threshold", 0.8), info.get("eye_limit", 3)) != (config.ICLABEL_EYE_PROB, config.ICA_MAX_EYE):
        if exclusions.stat().st_mtime_ns <= qc.stat().st_mtime_ns:
            return "review", f"Review and save {exclusions.name} for the changed eye settings"
    reason = cache_reason(
        [model, labels, exclusions],
        [clean, qc],
        qc=qc,
        settings=dict(excluded_eye_components=excluded),
    )
    if reason or cache_reason([clean], [qc]):
        return "reapply", reason or "Incomplete cleaning"
    if not _has_valid_fif(clean) or not split.header_matches(clean, config.RESAMPLE_SFREQ, []):
        return "reapply", f"Check {clean.name}"
    return "skip", None


def cache_action(pair_id, player, force=False, reapply_only=False):
    if force and not reapply_only:
        return "fit"
    action, _ = check_ica(pair_id, player)
    return "reapply" if reapply_only and action == "skip" else action


def protect_exclusions(path, labels):
    """Refuse to replace a selection which differs from the original ICLabel suggestions."""
    if not path.exists():
        return
    record = load_json(path)
    if labels.exists() and str(record.get("selection_method", "")).startswith("mne-icalabel"):
        table = pd.read_csv(labels)
        if "excluded" in table and sorted(record["exclude"]) == table.index[table.excluded].tolist():
            return
    raise ValueError(f"Keep a separate copy of the manual exclusions and move {path.name} before refitting.")


def run(pair_id, player, force=False, reapply_only=False):
    """Preprocess one player and remove eye components with JAMICA."""
    if config.AUTHOR_MODE:
        return {}
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    split_fif = config.get_split_player_dir(pair_id, player) / f"{pair_id}_{player}_split_raw.fif"
    ica_path = p_dir / f"{pair_id}_{player}-ica.fif"
    excl_json = p_dir / f"{pair_id}_{player}_ica_exclude.json"
    labels_csv = p_dir / f"{pair_id}_{player}_ica_labels.csv"
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    qc_path = p_dir / "02_ica_qc.json"

    action = cache_action(pair_id, player, force, reapply_only)
    if action == "skip":
        print(f"[preprocess] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    if action == "review" or (action == "fit" and (not force or reapply_only)):
        raise ValueError(f"{check_ica(pair_id, player)[1]}. ICA refitting requires explicit REFIT_ICA.")
    if action == "fit":
        if split.cache_issue(pair_id, player):
            raise ValueError("Check Split before refitting ICA.")
        protect_exclusions(excl_json, labels_csv)
    reapply_only = action == "reapply"

    print(f"[preprocess] Running {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(split_fif, preload=True, verbose=False)
        events_df = load_events(pair_id)
        raw, bads = preprocess_base(raw)
        if reapply_only:
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            rank = int(ica.n_components_)
            excl_data = load_json(excl_json)
            method = str(excl_data.get("selection_method", "reloaded_json"))
            excluded = [int(i) for i in excl_data["exclude"]]
        else:
            raw_ica = make_ica_copy(raw, events_df)
            computed = mne.compute_rank(raw_ica, tol="auto", tol_kind="relative", verbose=False)
            rank = min(int(computed["eeg"]), len(raw_ica.ch_names) - 1 - len(bads))
            ica = fit_jamica(raw_ica, n_components=rank)
            try:
                import jax
                jax.clear_caches()
            except ImportError:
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

        # Component-property plots use the same filtered copy as the original fit.
        from pipeline.report import save_ica_diagnostics
        if reapply_only:
            raw_ica = make_ica_copy(raw, events_df) if excluded else None
        save_ica_diagnostics(pair_id, player, raw, raw_clean, raw_ica, ica, excluded, events_df)

    qc = {
        "pair_id": pair_id,
        "player": player,
        "bads_interpolated_before_car": bads,
        **fit_settings(),
        "eye_threshold": config.ICLABEL_EYE_PROB,
        "eye_limit": config.ICA_MAX_EYE,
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
        return {}
    p_dir = config.get_player_deriv_dir(pair_id, player)
    qc_path = p_dir / "02_ica_qc.json"
    action = cache_action(pair_id, player, force, reapply_only)
    if action == "skip":
        print(f"[preprocess] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    if action == "review" or (action == "fit" and (not force or reapply_only)):
        raise ValueError(check_ica(pair_id, player)[1])
    run_step_isolated("preprocess", pair_id, player, force=bool(force), reapply_only=(action == "reapply"))
    return load_json(qc_path)
