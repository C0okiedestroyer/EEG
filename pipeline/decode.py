import gc

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

import config
from pipeline import lda
from pipeline.utils import (
    RESP_NAMES,
    add_phase_shading,
    build_trial_metadata,
    load_events,
    load_json,
    run_step_isolated,
    save_json,
    summarize_match,
)

DECODING_PANELS = (
    ("own_resp", "A) Own response"),
    ("opp_resp", "B) Opponent response"),
    ("own_prev_resp", "C) Own previous response"),
    ("opp_prev_resp", "D) Opponent previous response"),
)


def create_trial_epochs(raw, events_df, player, reject_uv=None):
    """Keep the original trial IDs and pre-decision samples through artifact rejection."""
    trial_meta = build_trial_metadata(events_df, player)
    samples = raw.first_samp + np.round(trial_meta["onset"].to_numpy() * raw.info["sfreq"]).astype(int)
    mne_events = np.column_stack(
        [samples, np.zeros(len(samples), dtype=int), trial_meta["own_resp"].to_numpy()]
    )

    present = set(np.unique(mne_events[:, 2]))
    event_id = {name: code for code, name in RESP_NAMES.items() if code in present}

    epochs_full = mne.Epochs(
        raw, mne_events, event_id=event_id,
        tmin=-0.2, tmax=5.02,
        baseline=None, metadata=trial_meta,
        preload=True, reject_by_annotation=False, verbose=False,
    )

    if reject_uv is not None:
        ptp = np.ptp(epochs_full.get_data(picks="eeg") * 1e6, axis=-1).max(axis=1)
        med = float(np.median(ptp))
        mad = float(np.median(np.abs(ptp - med)))
        thresh = max(float(reject_uv), med + 6.0 * 1.4826 * mad)
        bad_idx = np.flatnonzero(ptp > thresh)
        max_drop = int(0.15 * len(epochs_full))
        if len(bad_idx) > max_drop:
            bad_idx = bad_idx[np.argsort(-ptp[bad_idx])[:max_drop]]
        if len(bad_idx) > 0:
            epochs_full.drop(bad_idx, reason="ARTIFACT", verbose=False)

    return epochs_full


def split_phases(epochs_full):
    """Apply the screen-specific baselines used by both pipelines."""
    ep_dec = epochs_full.copy().crop(tmin=None, tmax=2.0).apply_baseline((None, 0.0), verbose=False)

    ep_res = epochs_full.copy().crop(tmin=1.8, tmax=4.0)
    ep_res.shift_time(-2.0)
    ep_res.apply_baseline((None, 0.0), verbose=False)

    ep_fb = epochs_full.copy().crop(tmin=3.8, tmax=5.0)
    ep_fb.shift_time(-4.0)
    ep_fb.apply_baseline((None, 0.0), verbose=False)

    return {"decision": ep_dec, "response": ep_res, "feedback": ep_fb}


def create_phase_epochs(raw, events_df, player, reject_uv=None):
    """Epoch trials, optionally drop extreme artifacts, and split into three task phases."""
    return split_phases(create_trial_epochs(raw, events_df, player, reject_uv))


def bin_phase_epochs(ep, n_bins, picks="eeg", sub_bins=1):
    """Average post-onset samples into fixed-width time bins or finer sub-bins."""
    n_samp = int(round(config.BIN_WIDTH_SEC * ep.info["sfreq"]))
    if n_samp % sub_bins != 0:
        raise ValueError(f"Bin size ({n_samp} samples) is not divisible by sub_bins={sub_bins}.")
    t0 = int(ep.time_as_index(0.0)[0])
    data = ep.get_data(picks=picks)[:, :, t0 : t0 + n_bins * n_samp]
    n_trials, n_ch, _ = data.shape
    return data.reshape(n_trials, n_ch, n_bins * sub_bins, n_samp // sub_bins).mean(axis=-1)


def bin_all_phases(phase_epochs, picks="eeg", sub_bins=1):
    """Concatenate binned feature arrays across Decision, Response, and Feedback phases."""
    return np.concatenate(
        [
            bin_phase_epochs(phase_epochs["decision"], config.N_BINS_DECISION, picks=picks, sub_bins=sub_bins),
            bin_phase_epochs(phase_epochs["response"], config.N_BINS_RESPONSE, picks=picks, sub_bins=sub_bins),
            bin_phase_epochs(phase_epochs["feedback"], config.N_BINS_FEEDBACK, picks=picks, sub_bins=sub_bins),
        ],
        axis=2,
    ).astype(np.float32)


def get_muscle_components(labels_csv):
    """Return ICA component names classified as muscle artifact by mne-icalabel."""
    labels_df = pd.read_csv(labels_csv)
    muscle = labels_df[labels_df["predicted_label"] == "muscle artifact"]
    high_conf = muscle[muscle["probability"] >= config.ICLABEL_MUSCLE_PROB]
    selected = high_conf if len(high_conf) > 0 else muscle
    return selected["component"].tolist()


def make_stratified_folds(y):
    """Assign trials to balanced stratified cross-validation folds across the session."""
    fold_ids = np.empty(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=config.N_CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    for f, (_, test_idx) in enumerate(skf.split(np.zeros((len(y), 1)), y)):
        fold_ids[test_idx] = f
    return fold_ids


def _eval_fold_pseudotrials(scores, y_test, classes, rng):
    """Score repeated 4-trial test pseudotrials per class using linear LDA decision scores."""
    k = config.TRIALS_PER_PSEUDOTRIAL
    n_draws = config.N_TEST_PSEUDOTRIALS
    hits = 0
    total = 0
    for c_idx, cls in enumerate(classes):
        idx = np.flatnonzero(y_test == cls)
        if len(idx) >= k:
            keys = rng.random((n_draws, len(idx)))
            chosen = idx[np.argpartition(keys, k - 1, axis=1)[:, :k]]
        else:
            chosen = rng.choice(idx, size=(n_draws, k), replace=True)
        preds = np.argmax(scores[chosen].mean(axis=1), axis=1)
        hits += int(np.sum(preds == c_idx))
        total += n_draws
    return hits / total


def _eval_author_cv(X, labels_vec, fold_ids):
    """Keep the original local author-mode estimator and sampling order intact."""
    classes = np.unique(labels_vec)
    priors = np.full(len(classes), 1.0 / len(classes), dtype=float)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.01, priors=priors)
    X = X.astype(np.float64) * 1e6
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_steps = X.shape[2]
    accs = np.empty(n_steps, dtype=float)
    for b in range(n_steps):
        xb = X[:, :, b]
        fold_scores = []
        for f in range(config.N_CV_FOLDS):
            tr = fold_ids != f
            te = fold_ids == f
            clf.fit(xb[tr], labels_vec[tr])
            dec = clf.decision_function(xb[te])
            fold_scores.append(_eval_fold_pseudotrials(dec, labels_vec[te], classes, rng))
        accs[b] = np.mean(fold_scores) * 100.0
    return accs


def decode_target(X_binned, y_labels, sub_bins=1, author_mode=False, block_ids=None):
    """Primary stratified CV, plus a separate whole-block check for the team model."""
    mask = y_labels > 0
    X = X_binned[mask]
    y = y_labels[mask]
    folds = make_stratified_folds(y)
    if author_mode:
        acc_mean = _eval_author_cv(X, y, folds)
    else:
        acc_mean = lda.evaluate(X, y, folds, sub_bins)
    result = {"acc_mean": acc_mean.astype(np.float32), "n_trials_used": int(len(y))}
    if not author_mode and block_ids is not None:
        result["blocked"] = lda.evaluate(X, y, block_ids[mask], sub_bins).astype(np.float32)
    return result


def plot_erps_and_topomaps(pair_id, player, phase_epochs):
    """Plot phase-locked ERPs at Oz and Response-phase scalp topographies."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    phases = (("decision", "Decision (0 to 2 s)"), ("response", "Response (0 to 2 s)"), ("feedback", "Feedback (0 to 1 s)"))
    colors = {"Rock": "#1f77b4", "Paper": "#2ca02c", "Scissors": "#d62728"}

    for ax, (key, title) in zip(axes, phases):
        ep = phase_epochs[key]
        for cond, color in colors.items():
            if cond in ep.event_id and len(ep[cond]) > 0:
                ev = ep[cond].average(picks=["Oz"])
                ax.plot(ev.times, ev.data[0] * 1e6, label=cond, lw=1.6, color=color)
        ev_all = ep["own_resp > 0"].average(picks=["Oz"])
        ax.plot(ev_all.times, ev_all.data[0] * 1e6, color="black", lw=2.0, ls="--", label="All valid")
        ax.axvline(0.0, color="gray", ls=":", lw=1.2)
        ax.axhline(0.0, color="gray", ls="-", lw=0.7, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Time from phase onset (s)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Amplitude at Oz (uV)")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{pair_id} {player} phase-locked ERPs at Oz", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "03_erps_Oz.png", dpi=150)
    plt.close(fig)

    ev_res = phase_epochs["response"]["own_resp > 0"].average()
    topo_fig = ev_res.plot_topomap(times=[0.00, 0.12, 0.20, 0.35, 0.50], ch_type="eeg", show=False)
    topo_fig.suptitle(f"{pair_id} {player} response scalp topographies", y=1.02)
    topo_fig.savefig(fig_dir / "03_response_topomaps.png", dpi=150, bbox_inches="tight")
    plt.close(topo_fig)


def plot_lda_decoding(pair_id, player, results, out_name="03_lda_decoding.png", label="regularized LDA decoding"):
    """Plot 3-class LDA accuracy curves for all four decoding targets."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    bin_centers = config.get_bin_centers()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
        res = results[key]
        add_phase_shading(ax, label_y=55.5)
        ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
        ax.plot(bin_centers, res["acc_mean"], "o-", color="#1565c0", lw=2.0, ms=4.5, label="LDA accuracy")
        ax.set_title(f"{title} (n={res['n_trials_used']})")
        ax.set_ylim(20, 58)
        ax.grid(True, alpha=0.25)

    axes[1, 0].set_xlabel("Time in trial (s)")
    axes[1, 1].set_xlabel("Time in trial (s)")
    axes[0, 0].set_ylabel("3-class decoding accuracy (%)")
    axes[1, 0].set_ylabel("3-class decoding accuracy (%)")
    axes[0, 1].legend(loc="lower right", fontsize=8)
    bin_ms = int(round(config.BIN_WIDTH_SEC * 1000))
    fig.suptitle(f"{pair_id} {player} {label} ({bin_ms} ms bins, {config.N_CV_FOLDS}-fold CV)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(fig_dir / out_name, dpi=150)
    plt.close(fig)


def plot_dyad_lda_comparison(
    pair_id, npz_suffix="lda_decoding", out_name=None, title_label="LDA decoding"
):
    """Plot Player 1 vs. Player 2 LDA decoding accuracy for a pair."""
    p1_npz = config.get_player_deriv_dir(pair_id, "player1") / f"{pair_id}_player1_{npz_suffix}.npz"
    p2_npz = config.get_player_deriv_dir(pair_id, "player2") / f"{pair_id}_player2_{npz_suffix}.npz"
    if not (p1_npz.exists() and p2_npz.exists()):
        return None
    match = summarize_match(load_events(pair_id))
    p1_lbl = f"Player 1 ({match['roles']['player1']}, {match['p1_wins']} wins)"
    p2_lbl = f"Player 2 ({match['roles']['player2']}, {match['p2_wins']} wins)"

    with np.load(p1_npz) as d1, np.load(p2_npz) as d2:
        bin_centers = d1["bin_centers"]
        fname = out_name or f"{pair_id}_winner_vs_loser_lda.png"
        out_path = config.get_pair_deriv_dir(pair_id, create=True) / fname

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
            add_phase_shading(ax, label_y=55.5)
            ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
            ax.plot(bin_centers, d1[f"{key}_mean"], "o-", color="#1f77b4", lw=2.0, ms=4.5, label=p1_lbl)
            ax.plot(bin_centers, d2[f"{key}_mean"], "s-", color="#2ca02c", lw=2.0, ms=4.5, label=p2_lbl)
            ax.set_title(title)
            ax.set_ylim(20, 58)
            ax.grid(True, alpha=0.25)

        axes[1, 0].set_xlabel("Time in trial (s)")
        axes[1, 1].set_xlabel("Time in trial (s)")
        axes[0, 0].set_ylabel("3-class LDA accuracy (%)")
        axes[1, 0].set_ylabel("3-class LDA accuracy (%)")
        axes[0, 1].legend(loc="lower right", fontsize=8)
        fig.suptitle(f"{pair_id} Player 1 vs. Player 2 {title_label}", fontsize=12.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    return out_path


def _save_decoding_npz(path, bin_centers, dec_results):
    """Save decoding mean accuracy curves to a compressed NPZ file."""
    np.savez_compressed(
        path,
        bin_centers=bin_centers,
        **{f"{k}_mean": v["acc_mean"] for k, v in dec_results.items()},
        **{f"{k}_blocked": v["blocked"] for k, v in dec_results.items() if "blocked" in v},
    )


def _summarize_decoding(dec_results, bin_centers):
    """Extract peak accuracy and peak time per decoding target."""
    return {
        k: {
            "peak_pct": round(float(np.max(v["acc_mean"])), 2),
            "peak_time_s": round(float(bin_centers[int(np.argmax(v["acc_mean"]))]), 3),
        }
        for k, v in dec_results.items()
    }


def _current_decode_settings():
    """Return the active decoding hyperparameters used to validate cached outputs."""
    if config.AUTHOR_MODE:
        return {
            "author_mode": True,
            "cv_scheme": f"stratified_{config.N_CV_FOLDS}fold",
            "filter_hz": [None, None],
            "sub_bins": 1,
            "reject_uv": None,
            "lda_shrinkage": 0.01,
            "n_cv_folds": config.N_CV_FOLDS,
            "test_pseudotrials_per_class_fold": config.N_TEST_PSEUDOTRIALS,
        }
    return {
        "decoder": lda.METHOD,
        "cv_scheme": f"stratified_{config.N_CV_FOLDS}fold",
        "sensitivity_cv": "six_folds_two_adjacent_blocks",
        "filter_hz": [config.FILTER_L_FREQ, config.FILTER_H_FREQ],
        "bin_width_sec": config.BIN_WIDTH_SEC,
        "sub_bins": config.DECODE_SUB_BINS,
        "reject_uv": config.DECODE_REJECT_UV,
        "spatial_ridge": config.LDA_SPATIAL_RIDGE,
        "temporal_ridge_by_phase": list(config.LDA_TEMPORAL_RIDGE),
        "muscle_min_probability": config.ICLABEL_MUSCLE_PROB,
        "muscle_matched_trials": True,
        "n_cv_folds": config.N_CV_FOLDS,
        "test_pseudotrials_per_class_fold": config.N_TEST_PSEUDOTRIALS,
        "trials_per_pseudotrial": config.TRIALS_PER_PSEUDOTRIAL,
        "seed": config.RANDOM_SEED,
    }


def _is_cached(p_dir, pair_id, player):
    """Check whether cached LDA outputs exist and match the active decoding settings."""
    lda_npz = p_dir / f"{pair_id}_{player}_lda_decoding.npz"
    qc_path = p_dir / "03_decode_qc.json"
    if not (lda_npz.exists() and qc_path.exists()):
        return False
    qc = load_json(qc_path)
    if not all(qc.get(k) == v for k, v in _current_decode_settings().items()):
        return False
    if config.AUTHOR_MODE:
        return True
    stem = f"{pair_id}_{player}"
    inputs = [p_dir / f"{stem}_clean_raw.fif", p_dir / f"{stem}_ica_labels.csv",
              config.get_pair_paths(pair_id)["events_tsv"]]
    outputs = [lda_npz, qc_path]
    if qc["n_muscle_ics"]:
        inputs.append(p_dir / f"{stem}-ica.fif")
        outputs.append(p_dir / f"{stem}_muscle_lda_decoding.npz")
    return (all(p.exists() for p in inputs + outputs) and
            max(p.stat().st_mtime for p in inputs) <= min(p.stat().st_mtime for p in outputs))


def _read_inputs(pair_id, player, events_df, sub_bins, force):
    """Use cached, label-free EEG when possible. Keep raw and cache paths aligned."""
    from pipeline import features

    p_dir = config.get_player_deriv_dir(pair_id, player)
    stem = f"{pair_id}_{player}"
    erps = ("03_erps_Oz.png", "03_response_topomaps.png")
    if (not config.AUTHOR_MODE and not force and
            all((p_dir / "figures" / name).exists() for name in erps) and
            features.is_current(pair_id, player)):
        with np.load(features.path_for(pair_id, player)) as data:
            components = data["components"].tolist()
            return data["scalp"], data["rows"], components, data["muscle"] if components else None

    muscle_ics, muscle = [], None
    with mne.use_log_level("WARNING"):
        if config.AUTHOR_MODE:
            from pipeline.preprocess import preprocess_author

            split = config.get_split_player_dir(pair_id, player) / f"{stem}_split_raw.fif"
            raw, _ = preprocess_author(mne.io.read_raw_fif(split, preload=True, verbose=False))
            phases = create_phase_epochs(raw, events_df, player)
        else:
            raw = mne.io.read_raw_fif(p_dir / f"{stem}_clean_raw.fif", preload=True, verbose=False)
            muscle_ics = get_muscle_components(p_dir / f"{stem}_ica_labels.csv")
            if muscle_ics:
                ica = mne.preprocessing.read_ica(p_dir / f"{stem}-ica.fif", verbose=False)
                unfiltered = create_phase_epochs(raw, events_df, player)
                muscle_rows = unfiltered["decision"].selection
                sources = {key: ica.get_sources(ep) for key, ep in unfiltered.items()}
                muscle = bin_all_phases(sources, picks=muscle_ics, sub_bins=sub_bins)
                del ica, unfiltered, sources
            raw.filter(config.FILTER_L_FREQ, config.FILTER_H_FREQ, fir_design="firwin", n_jobs=1, verbose=False)
            phases = create_phase_epochs(raw, events_df, player, reject_uv=config.DECODE_REJECT_UV)

        rows = phases["decision"].selection
        if muscle is not None:
            idx = np.searchsorted(muscle_rows, rows)
            if np.any(idx >= len(muscle_rows)) or not np.array_equal(muscle_rows[idx], rows):
                raise ValueError("EEG and muscle trials do not align.")
            muscle = muscle[idx]
        plot_erps_and_topomaps(pair_id, player, phases)
        return bin_all_phases(phases, sub_bins=sub_bins), rows, muscle_ics, muscle


def run(pair_id, player, force=False):
    """Epoch data, plot ERPs and topomaps, and run scalp EEG and muscle-IC LDA decoding."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    lda_npz = p_dir / f"{pair_id}_{player}_lda_decoding.npz"
    muscle_npz = p_dir / f"{pair_id}_{player}_muscle_lda_decoding.npz"
    qc_path = p_dir / "03_decode_qc.json"

    if not force and _is_cached(p_dir, pair_id, player):
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    author_mode = config.AUTHOR_MODE
    sub_bins = 1 if author_mode else config.DECODE_SUB_BINS
    print(f"[decode] Running {pair_id}/{player} ({'author' if author_mode else 'zugvoegel'}) ...")
    bin_centers = config.get_bin_centers()
    events_df = load_events(pair_id)

    X_binned, rows, muscle_ics, X_muscle = _read_inputs(pair_id, player, events_df, sub_bins, force)
    gc.collect()
    meta = build_trial_metadata(events_df, player)
    meta_df = meta.iloc[rows]
    block_ids = None
    if not author_mode:
        # Define boundaries before trial rejection. Two adjacent blocks per fold.
        block_ids = (meta["is_block_start"].to_numpy().cumsum()[rows] - 1) // 2

    def decode_all(x):
        return {key: decode_target(x, meta_df[key].to_numpy(), sub_bins, author_mode, block_ids)
                for key, _ in DECODING_PANELS}

    dec_results = decode_all(X_binned)
    label = "regularized LDA decoding" if author_mode else "Zugvoegel separable LDA"
    plot_lda_decoding(pair_id, player, dec_results, label=label)
    _save_decoding_npz(lda_npz, bin_centers, dec_results)

    muscle_summary = {}
    if X_muscle is not None:
        muscle_results = decode_all(X_muscle)
        plot_lda_decoding(
            pair_id,
            player,
            muscle_results,
            out_name="03_muscle_lda_decoding.png",
            label=f"muscle-IC LDA decoding ({len(muscle_ics)} ICs)",
        )
        _save_decoding_npz(muscle_npz, bin_centers, muscle_results)
        muscle_summary = _summarize_decoding(muscle_results, bin_centers)
    else:
        muscle_npz.unlink(missing_ok=True)
        (config.get_fig_dir(pair_id, player) / "03_muscle_lda_decoding.png").unlink(missing_ok=True)

    summary = {
        "pair_id": pair_id,
        "player": player,
        "n_epochs_total": len(meta_df),
        "n_epochs_rejected": int(len(events_df) - len(meta_df)),
        **_current_decode_settings(),
        "peak_accuracy_pct": _summarize_decoding(dec_results, bin_centers),
        "muscle_ics": muscle_ics,
        "n_muscle_ics": len(muscle_ics),
        "muscle_peak_accuracy_pct": muscle_summary,
    }
    save_json(summary, qc_path)
    print(f"[decode] Done {pair_id}/{player} (rejected {summary['n_epochs_rejected']}, muscle ICs: {len(muscle_ics)}).")
    return summary


def run_isolated(pair_id, player, force=False):
    """Run decoding in a fresh subprocess unless cached outputs already exist."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    qc_path = p_dir / "03_decode_qc.json"
    if not force and _is_cached(p_dir, pair_id, player):
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    run_step_isolated("decode", pair_id, player, force=bool(force))
    return load_json(qc_path)
