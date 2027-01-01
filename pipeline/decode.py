import gc

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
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


def create_phase_epochs(raw, events_df, player):
    """Epoch trials and split them into baseline-corrected Decision, Response, and Feedback phases."""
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

    ep_dec = epochs_full.copy().crop(tmin=None, tmax=2.0).apply_baseline((None, 0.0), verbose=False)

    ep_res = epochs_full.copy().crop(tmin=1.8, tmax=4.0)
    ep_res.shift_time(-2.0)
    ep_res.apply_baseline((None, 0.0), verbose=False)

    ep_fb = epochs_full.copy().crop(tmin=3.8, tmax=5.0)
    ep_fb.shift_time(-4.0)
    ep_fb.apply_baseline((None, 0.0), verbose=False)

    return {"decision": ep_dec, "response": ep_res, "feedback": ep_fb}


def bin_phase_epochs(ep, n_bins, picks="eeg", slices=1):
    """Average post-onset samples into non-overlapping fixed-width time bins.

    With several slices per bin, each channel gives one average per slice, so the features are channels x slices.
    """
    n_samp = int(round(config.BIN_WIDTH_SEC * ep.info["sfreq"]))
    t0 = int(ep.time_as_index(0.0)[0])
    data = ep.get_data(picks=picks)[:, :, t0 : t0 + n_bins * n_samp]
    n_trials, n_ch, _ = data.shape
    means = data.reshape(n_trials, n_ch, n_bins, slices, n_samp // slices).mean(axis=-1)
    return means.transpose(0, 1, 3, 2).reshape(n_trials, n_ch * slices, n_bins)


def bin_all_phases(phase_epochs, picks="eeg", slices=1):
    """Concatenate 250 ms binned arrays across Decision, Response, and Feedback phases."""
    return np.concatenate(
        [
            bin_phase_epochs(phase_epochs["decision"], config.N_BINS_DECISION, picks=picks, slices=slices),
            bin_phase_epochs(phase_epochs["response"], config.N_BINS_RESPONSE, picks=picks, slices=slices),
            bin_phase_epochs(phase_epochs["feedback"], config.N_BINS_FEEDBACK, picks=picks, slices=slices),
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


def make_balanced_folds(y):
    """Deal the trials of each move in turn to the folds, as the authors' CoSMoMVPA code does.

    Every fold gets almost the same number of each move, but rounds from one block land in both training and test.
    """
    fold_ids = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        fold_ids[idx] = np.arange(len(idx)) % config.N_CV_FOLDS
    return fold_ids


def make_block_folds(blocks):
    """Hold out whole game blocks, so a fold never shares its button mapping or slow EEG drift with training.

    Two blocks form one fold because one player never chose scissors in one of their blocks.
    """
    return np.asarray(blocks) // config.BLOCKS_PER_FOLD


def build_pseudotrials(X, y, fold_ids, rng):
    """Average random subsets of trials per class within each fold to create pseudotrials."""
    classes = np.unique(y)
    folds = np.unique(fold_ids)
    total = len(folds) * len(classes) * config.N_PSEUDOTRIALS

    pseudo_x = np.empty((total, X.shape[1], X.shape[2]), dtype=float)
    pseudo_y = np.empty(total, dtype=int)
    pseudo_folds = np.empty(total, dtype=int)

    k = 0
    for f in folds:
        for c in classes:
            idx = np.flatnonzero((fold_ids == f) & (y == c))
            assert len(idx) > 0, f"Fold {f} has no trials of class {c}"
            replace = len(idx) < config.TRIALS_PER_PSEUDOTRIAL
            for _ in range(config.N_PSEUDOTRIALS):
                chosen = rng.choice(idx, size=config.TRIALS_PER_PSEUDOTRIAL, replace=replace)
                pseudo_x[k] = X[chosen].mean(axis=0)
                pseudo_y[k] = c
                pseudo_folds[k] = f
                k += 1
    return pseudo_x, pseudo_y, pseudo_folds


def _eval_once(X, labels_vec, fold_ids, rng, shrinkage):
    """Run cross-validated regularized LDA across all time bins for one pseudotrial draw."""
    px, py, pf = build_pseudotrials(X, labels_vec, fold_ids, rng)
    clf = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage),
    )
    n_bins = X.shape[2]
    accs = np.empty(n_bins, dtype=float)
    for b in range(n_bins):
        xb = px[:, :, b]
        scores = []
        for f in np.unique(pf):
            tr = pf != f
            te = pf == f
            clf.fit(xb[tr], py[tr])
            scores.append(np.mean(clf.predict(xb[te]) == py[te]))
        accs[b] = np.mean(scores) * 100.0
    return accs


def _eval_repeats(X, labels_vec, fold_ids, base_seed, shrinkage):
    """Average cross-validated LDA accuracy across repeated pseudotrial draws."""
    rep_accs = [
        _eval_once(X, labels_vec, fold_ids, np.random.default_rng(base_seed + r), shrinkage)
        for r in range(config.N_DECODE_REPEATS)
    ]
    return np.mean(rep_accs, axis=0)


def _eval_permutation(X, y, fold_ids, perm_idx, shrinkage):
    """Shuffle labels within each fold and evaluate repeated-draw LDA for one null permutation."""
    rng_p = np.random.default_rng(config.RANDOM_SEED + 10_000 + perm_idx)
    y_perm = y.copy()
    for f in np.unique(fold_ids):
        idx_f = np.flatnonzero(fold_ids == f)
        y_perm[idx_f] = rng_p.permutation(y_perm[idx_f])
    seed = config.RANDOM_SEED + 100_000 + perm_idx * config.N_DECODE_REPEATS
    return _eval_repeats(X, y_perm, fold_ids, seed, shrinkage)


def decode_target(X_binned, y_labels, blocks=None, shrinkage=config.LDA_SHRINKAGE):
    """Decode a 3-class move target over time and optionally compute a permutation null band.

    Uses the authors' balanced folds by default. Passing each trial's block number tests on held-out blocks instead.
    """
    mask = y_labels > 0
    X = X_binned[mask]
    y = y_labels[mask]
    fold_ids = make_balanced_folds(y) if blocks is None else make_block_folds(blocks[mask])

    acc_mean = _eval_repeats(X, y, fold_ids, config.RANDOM_SEED, shrinkage)
    if config.N_PERMUTATIONS > 0:
        if config.DECODE_N_JOBS > 1:
            perm_accs = np.array(
                Parallel(n_jobs=config.DECODE_N_JOBS)(
                    delayed(_eval_permutation)(X, y, fold_ids, p, shrinkage) for p in range(config.N_PERMUTATIONS)
                )
            )
        else:
            perm_accs = np.array([_eval_permutation(X, y, fold_ids, p, shrinkage) for p in range(config.N_PERMUTATIONS)])
        null_p05 = np.percentile(perm_accs, 5, axis=0).astype(np.float32)
        null_p95 = np.percentile(perm_accs, 95, axis=0).astype(np.float32)
    else:
        null_p05 = np.full(len(acc_mean), np.nan, dtype=np.float32)
        null_p95 = np.full(len(acc_mean), np.nan, dtype=np.float32)

    return {
        "acc_mean": acc_mean.astype(np.float32),
        "null_p05": null_p05,
        "null_p95": null_p95,
        "n_trials_used": int(len(y)),
    }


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
    """Plot 3-class LDA accuracy and null bands for all four decoding targets."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    bin_centers = config.get_bin_centers()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
        res = results[key]
        add_phase_shading(ax, label_y=55.5)
        ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
        has_null = np.any(np.isfinite(res["null_p95"]))
        if has_null:
            ax.fill_between(bin_centers, res["null_p05"], res["null_p95"], color="gray", alpha=0.22, label="5 to 95% null (uncorrected)")
        ax.plot(bin_centers, res["acc_mean"], "o-", color="#1565c0", lw=2.0, ms=4.5, label="LDA accuracy")

        if has_null:
            sig = res["acc_mean"] > res["null_p95"]
            if np.any(sig):
                ax.scatter(bin_centers[sig], res["acc_mean"][sig], color="#d32f2f", s=50, zorder=5, label="> 95% null")

        ax.set_title(f"{title} (n={res['n_trials_used']})")
        ax.set_ylim(20, 58)
        ax.grid(True, alpha=0.25)

    axes[1, 0].set_xlabel("Time in trial (s)")
    axes[1, 1].set_xlabel("Time in trial (s)")
    axes[0, 0].set_ylabel("3-class decoding accuracy (%)")
    axes[1, 0].set_ylabel("3-class decoding accuracy (%)")
    axes[0, 1].legend(loc="lower right", fontsize=8)
    bin_ms = int(round(config.BIN_WIDTH_SEC * 1000))
    fig.suptitle(f"{pair_id} {player} {label} ({bin_ms} ms bins)", fontsize=12.5)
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
            p05 = 0.5 * (d1[f"{key}_p05"] + d2[f"{key}_p05"])
            p95 = 0.5 * (d1[f"{key}_p95"] + d2[f"{key}_p95"])
            if np.any(np.isfinite(p95)):
                ax.fill_between(bin_centers, p05, p95, color="gray", alpha=0.18, label="Mean 5 to 95% null (uncorrected)")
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
    """Save decoding mean accuracy and null-band arrays to a compressed NPZ file."""
    np.savez_compressed(
        path,
        bin_centers=bin_centers,
        **{f"{k}_mean": v["acc_mean"] for k, v in dec_results.items()},
        **{f"{k}_p05": v["null_p05"] for k, v in dec_results.items()},
        **{f"{k}_p95": v["null_p95"] for k, v in dec_results.items()},
    )


def _summarize_decoding(dec_results, bin_centers):
    """Extract peak accuracy, peak time, and significant bin counts per target."""
    return {
        k: {
            "peak_pct": round(float(np.max(v["acc_mean"])), 2),
            "peak_time_s": round(float(bin_centers[int(np.argmax(v["acc_mean"]))]), 3),
            "n_bins_above_p95": int(np.sum(np.isfinite(v["null_p95"]) & (v["acc_mean"] > v["null_p95"]))),
        }
        for k, v in dec_results.items()
    }


def run(pair_id, player, force=False):
    """Epoch data, plot ERPs and topomaps, and run scalp EEG and muscle-IC LDA decoding."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    lda_npz = p_dir / f"{pair_id}_{player}_lda_decoding.npz"
    block_npz = p_dir / f"{pair_id}_{player}_block_lda_decoding.npz"
    muscle_npz = p_dir / f"{pair_id}_{player}_muscle_lda_decoding.npz"
    binned_npz = p_dir / f"{pair_id}_{player}_binned.npz"
    qc_path = p_dir / "03_decode_qc.json"

    if not force and lda_npz.exists() and block_npz.exists() and binned_npz.exists() and qc_path.exists():
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    print(f"[decode] Running {pair_id}/{player} ...")
    bin_centers = config.get_bin_centers()
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    ica_path = p_dir / f"{pair_id}_{player}-ica.fif"
    labels_csv = p_dir / f"{pair_id}_{player}_ica_labels.csv"

    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
        phase_epochs = create_phase_epochs(raw, load_events(pair_id), player)
        ep_dec = phase_epochs["decision"]

        X_binned = bin_all_phases(phase_epochs)
        meta_df = ep_dec.metadata.reset_index(drop=True)
        meta_df.to_csv(p_dir / f"{pair_id}_{player}_trial_metadata.csv", index=False)
        np.savez_compressed(binned_npz, X_binned=X_binned, bin_centers=bin_centers)
        plot_erps_and_topomaps(pair_id, player, phase_epochs)

        muscle_ics = get_muscle_components(labels_csv)
        X_muscle = None
        if muscle_ics:
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            muscle_phases = {name: ica.get_sources(ep) for name, ep in phase_epochs.items()}
            X_muscle = bin_all_phases(muscle_phases, picks=muscle_ics)
            del ica, muscle_phases

        del raw, phase_epochs, ep_dec
    gc.collect()

    dec_results = {key: decode_target(X_binned, meta_df[key].to_numpy()) for key, _ in DECODING_PANELS}
    plot_lda_decoding(pair_id, player, dec_results)
    _save_decoding_npz(lda_npz, bin_centers, dec_results)

    blocks = meta_df["block"].to_numpy()
    block_results = {key: decode_target(X_binned, meta_df[key].to_numpy(), blocks) for key, _ in DECODING_PANELS}
    _save_decoding_npz(block_npz, bin_centers, block_results)

    muscle_summary = {}
    if X_muscle is not None:
        muscle_results = {key: decode_target(X_muscle, meta_df[key].to_numpy()) for key, _ in DECODING_PANELS}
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
        "lda_shrinkage": config.LDA_SHRINKAGE,
        "n_cv_folds": config.N_CV_FOLDS,
        "cv_scheme": f"balanced_{config.N_CV_FOLDS}fold",
        "pseudotrials_per_class_fold": config.N_PSEUDOTRIALS,
        "peak_accuracy_pct": _summarize_decoding(dec_results, bin_centers),
        "held_out_blocks_peak_accuracy_pct": _summarize_decoding(block_results, bin_centers),
        "muscle_ics": muscle_ics,
        "n_muscle_ics": len(muscle_ics),
        "muscle_peak_accuracy_pct": muscle_summary,
    }
    save_json(summary, qc_path)
    print(f"[decode] Done {pair_id}/{player} (muscle ICs: {len(muscle_ics)}).")
    return summary


def run_isolated(pair_id, player, force=False):
    """Run decoding in a fresh subprocess unless cached outputs already exist."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    lda_npz = p_dir / f"{pair_id}_{player}_lda_decoding.npz"
    block_npz = p_dir / f"{pair_id}_{player}_block_lda_decoding.npz"
    binned_npz = p_dir / f"{pair_id}_{player}_binned.npz"
    qc_path = p_dir / "03_decode_qc.json"
    if not force and lda_npz.exists() and block_npz.exists() and binned_npz.exists() and qc_path.exists():
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    run_step_isolated("decode", pair_id, player, force=bool(force))
    return load_json(qc_path)


def run_slices(pair_id, player, force=False):
    """Decode again with four 62.5 ms slices per 250 ms bin, next to the paper's single average in run().

    One average over 250 ms hides fast responses, for example to the feedback picture. Four slices give the LDA
    four times as many features, so scikit-learn sets the shrinkage from the training data instead of a fixed 0.01.
    """
    p_dir = config.get_player_deriv_dir(pair_id, player)
    slices_npz = p_dir / f"{pair_id}_{player}_slices_lda_decoding.npz"
    block_npz = p_dir / f"{pair_id}_{player}_slices_block_lda_decoding.npz"
    if not force and slices_npz.exists() and block_npz.exists():
        print(f"[decode] Skipping slices for {pair_id}/{player} (cached).")
        return

    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(p_dir / f"{pair_id}_{player}_clean_raw.fif", preload=True, verbose=False)
        phase_epochs = create_phase_epochs(raw, load_events(pair_id), player)
    X = bin_all_phases(phase_epochs, slices=config.SLICES_PER_BIN)
    meta_df = phase_epochs["decision"].metadata
    del raw, phase_epochs

    for path, blocks in ((slices_npz, None), (block_npz, meta_df["block"].to_numpy())):
        results = {
            key: decode_target(X, meta_df[key].to_numpy(), blocks, config.SLICE_LDA_SHRINKAGE)
            for key, _ in DECODING_PANELS
        }
        _save_decoding_npz(path, config.get_bin_centers(), results)
    print(f"[decode] Done slices for {pair_id}/{player}.")
