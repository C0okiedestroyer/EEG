import matplotlib.pyplot as plt
import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from pipeline.utils import (
    RESP_NAMES,
    add_phase_shading,
    build_trial_metadata,
    load_json,
    load_pair_metadata,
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
    trial_meta = build_trial_metadata(events_df, player)
    samples = np.round(trial_meta["onset"].to_numpy() * raw.info["sfreq"]).astype(int)
    mne_events = np.column_stack(
        [samples, np.zeros(len(samples), dtype=int), trial_meta["own_resp"].to_numpy()]
    )

    present = set(np.unique(mne_events[:, 2]))
    event_id = {name: code for code, name in RESP_NAMES.items() if code in present}

    epochs_full = mne.Epochs(
        raw, mne_events, event_id=event_id,
        tmin=-0.2, tmax=5.02,  # Small buffer so the 5.0 s bin stays intact after resampling.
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

    return epochs_full, {"decision": ep_dec, "response": ep_res, "feedback": ep_fb}


def bin_phase_epochs(ep, n_bins, bin_sec=config.BIN_WIDTH_SEC):
    n_samp = int(round(bin_sec * ep.info["sfreq"]))
    t0 = int(ep.time_as_index(0.0)[0])
    data = ep.get_data(picks="eeg")[:, :, t0 : t0 + n_bins * n_samp]
    n_trials, n_ch, _ = data.shape
    return data.reshape(n_trials, n_ch, n_bins, n_samp).mean(axis=-1)


def make_chronological_folds(y, n_splits):
    # Contiguous folds avoid leaking adjacent trials between train and test sets.
    classes = np.unique(y)
    fold_ids = np.empty(len(y), dtype=int)
    for f, chunk in enumerate(np.array_split(np.arange(len(y)), n_splits)):
        fold_ids[chunk] = f

    if not all(np.any((fold_ids == f) & (y == c)) for f in range(n_splits) for c in classes):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=False)
        for f, (_, test_idx) in enumerate(skf.split(np.zeros((len(y), 1)), y)):
            fold_ids[test_idx] = f
    return fold_ids


def build_pseudotrials(X, y, fold_ids, rng):
    classes = np.unique(y)
    n_folds = int(fold_ids.max()) + 1
    total = n_folds * len(classes) * config.N_PSEUDOTRIALS

    pseudo_x = np.empty((total, X.shape[1], X.shape[2]), dtype=float)
    pseudo_y = np.empty(total, dtype=int)
    pseudo_folds = np.empty(total, dtype=int)

    k = 0
    for f in range(n_folds):
        for c in classes:
            idx = np.flatnonzero((fold_ids == f) & (y == c))
            replace = len(idx) < config.TRIALS_PER_PSEUDOTRIAL
            for _ in range(config.N_PSEUDOTRIALS):
                chosen = rng.choice(idx, size=config.TRIALS_PER_PSEUDOTRIAL, replace=replace)
                pseudo_x[k] = X[chosen].mean(axis=0)
                pseudo_y[k] = c
                pseudo_folds[k] = f
                k += 1
    return pseudo_x, pseudo_y, pseudo_folds


def decode_target(X_binned, y_labels, valid_mask=None):
    mask = y_labels > 0
    if valid_mask is not None:
        mask = mask & valid_mask

    X = X_binned[mask]
    y = y_labels[mask]
    n_bins = X.shape[2]
    fold_ids = make_chronological_folds(y, config.N_CV_FOLDS)

    clf = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage=config.LDA_SHRINKAGE),
    )

    def eval_once(labels_vec, rng):
        px, py, pf = build_pseudotrials(X, labels_vec, fold_ids, rng)
        accs = np.empty(n_bins, dtype=float)
        for b in range(n_bins):
            xb = px[:, :, b]
            scores = []
            for f in range(config.N_CV_FOLDS):
                tr = pf != f
                te = pf == f
                clf.fit(xb[tr], py[tr])
                scores.append(balanced_accuracy_score(py[te], clf.predict(xb[te])))
            accs[b] = np.mean(scores) * 100.0
        return accs

    rep_accs = np.array(
        [eval_once(y, np.random.default_rng(config.RANDOM_SEED + r)) for r in range(config.N_DECODE_REPEATS)]
    )

    perm_accs = np.empty((config.N_PERMUTATIONS, n_bins), dtype=float)
    for p in range(config.N_PERMUTATIONS):
        rng_p = np.random.default_rng(config.RANDOM_SEED + 10_000 + p)
        y_perm = y.copy()
        for f in range(config.N_CV_FOLDS):
            idx_f = np.flatnonzero(fold_ids == f)
            y_perm[idx_f] = rng_p.permutation(y_perm[idx_f])
        perm_accs[p] = eval_once(y_perm, rng_p)

    return {
        "acc_mean": rep_accs.mean(axis=0).astype(np.float32),
        "acc_std": rep_accs.std(axis=0).astype(np.float32),
        "null_p05": np.percentile(perm_accs, 5, axis=0).astype(np.float32),
        "null_p95": np.percentile(perm_accs, 95, axis=0).astype(np.float32),
        "n_trials_used": int(len(y)),
    }


def plot_erps_and_topomaps(
    pair_id, player, phase_epochs, erp_channel="Oz", topomap_times=(0.00, 0.12, 0.20, 0.35, 0.50)
):
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    saved = {}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    phases = (("decision", "Decision (0 to 2 s)"), ("response", "Response (0 to 2 s)"), ("feedback", "Feedback (0 to 1 s)"))
    colors = {"Rock": "#1f77b4", "Paper": "#2ca02c", "Scissors": "#d62728"}

    for ax, (key, title) in zip(axes, phases):
        ep = phase_epochs[key]
        for cond, color in colors.items():
            if cond in ep.event_id and len(ep[cond]) > 0:
                ev = ep[cond].average(picks=[erp_channel])
                ax.plot(ev.times, ev.data[0] * 1e6, label=cond, lw=1.6, color=color)
        ev_all = ep["own_resp > 0"].average(picks=[erp_channel])
        ax.plot(ev_all.times, ev_all.data[0] * 1e6, color="black", lw=2.0, ls="--", label="All valid")
        ax.axvline(0.0, color="gray", ls=":", lw=1.2)
        ax.axhline(0.0, color="gray", ls="-", lw=0.7, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Time from phase onset (s)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel(f"Amplitude at {erp_channel} (uV)")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{pair_id} {player} phase-locked ERPs at {erp_channel}", fontsize=12)
    fig.tight_layout()
    erp_path = fig_dir / "03_erps_Oz.png"
    fig.savefig(erp_path, dpi=150)
    plt.close(fig)
    saved["erps_oz"] = str(erp_path)

    ev_res = phase_epochs["response"]["own_resp > 0"].average()
    topo_fig = ev_res.plot_topomap(times=list(topomap_times), ch_type="eeg", show=False)
    topo_fig.suptitle(f"{pair_id} {player} response scalp topographies", y=1.02)
    topo_path = fig_dir / "03_response_topomaps.png"
    topo_fig.savefig(topo_path, dpi=150, bbox_inches="tight")
    plt.close(topo_fig)
    saved["response_topomaps"] = str(topo_path)
    return saved


def plot_lda_decoding(pair_id, player, results):
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    bin_centers = config.get_bin_centers()
    out_path = fig_dir / "03_lda_decoding.png"

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
        res = results[key]
        add_phase_shading(ax, label_y=55.5)
        ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
        ax.fill_between(bin_centers, res["null_p05"], res["null_p95"], color="gray", alpha=0.22, label="5 to 95% null")
        ax.plot(bin_centers, res["acc_mean"], "o-", color="#1565c0", lw=2.0, ms=4.5, label="LDA accuracy")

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
    fig.suptitle(f"{pair_id} {player} regularized LDA decoding (250 ms bins, 10-fold CV)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_dyad_lda_comparison(pair_id):
    """Plot Player 1 vs. Player 2 LDA decoding accuracy for a pair."""
    p1_npz = config.get_player_deriv_dir(pair_id, "player1") / f"{pair_id}_player1_lda_decoding.npz"
    p2_npz = config.get_player_deriv_dir(pair_id, "player2") / f"{pair_id}_player2_lda_decoding.npz"
    match = summarize_match(load_pair_metadata(pair_id)["events_df"])
    p1_lbl = f"Player 1 ({match['roles']['player1']}, {match['p1_wins']} wins)"
    p2_lbl = f"Player 2 ({match['roles']['player2']}, {match['p2_wins']} wins)"

    with np.load(p1_npz) as d1, np.load(p2_npz) as d2:
        bin_centers = d1["bin_centers"]
        out_path = config.get_pair_deriv_dir(pair_id, create=True) / f"{pair_id}_winner_vs_loser_lda.png"

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
            add_phase_shading(ax, label_y=55.5)
            ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
            p05 = 0.5 * (d1[f"{key}_p05"] + d2[f"{key}_p05"])
            p95 = 0.5 * (d1[f"{key}_p95"] + d2[f"{key}_p95"])
            ax.fill_between(bin_centers, p05, p95, color="gray", alpha=0.18, label="5 to 95% null")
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
        fig.suptitle(f"{pair_id} Player 1 vs. Player 2 LDA decoding", fontsize=12.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    return out_path


def run(pair_id, player, force=False):
    """Epoch data, plot ERPs and topomaps, and run 3-class LDA decoding for one player."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    lda_npz = p_dir / f"{pair_id}_{player}_lda_decoding.npz"
    binned_npz = p_dir / f"{pair_id}_{player}_binned.npz"
    qc_path = p_dir / "03_decode_qc.json"

    if not force and lda_npz.exists() and binned_npz.exists() and qc_path.exists():
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    print(f"[decode] Running {pair_id}/{player} ...")
    bin_centers = config.get_bin_centers()
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"

    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
        events_df = load_pair_metadata(pair_id)["events_df"]
        epochs_full, phase_epochs = create_phase_epochs(raw, events_df, player)
        epochs_full.save(p_dir / f"{pair_id}_{player}_full_epo.fif", overwrite=True, verbose=False)

        X_binned = np.concatenate(
            [
                bin_phase_epochs(phase_epochs["decision"], config.N_BINS_DECISION),
                bin_phase_epochs(phase_epochs["response"], config.N_BINS_RESPONSE),
                bin_phase_epochs(phase_epochs["feedback"], config.N_BINS_FEEDBACK),
            ],
            axis=2,
        ).astype(np.float32)

        meta_df = epochs_full.metadata.reset_index(drop=True)
        meta_df.to_csv(p_dir / f"{pair_id}_{player}_trial_metadata.csv", index=False)
        np.savez_compressed(
            binned_npz,
            X_binned=X_binned,
            ch_names=np.array(epochs_full.ch_names),
            bin_centers=bin_centers,
        )
        erp_figs = plot_erps_and_topomaps(pair_id, player, phase_epochs)

    not_block_start = ~meta_df["is_block_start"].to_numpy()
    targets = (
        ("own_resp", meta_df["own_resp"].to_numpy(), None),
        ("opp_resp", meta_df["opp_resp"].to_numpy(), None),
        ("own_prev_resp", meta_df["own_prev_resp"].to_numpy(), not_block_start),
        ("opp_prev_resp", meta_df["opp_prev_resp"].to_numpy(), not_block_start),
    )

    dec_results = {key: decode_target(X_binned, labels, mask) for key, labels, mask in targets}
    dec_fig = plot_lda_decoding(pair_id, player, dec_results)

    np.savez_compressed(
        lda_npz,
        bin_centers=bin_centers,
        **{f"{k}_mean": v["acc_mean"] for k, v in dec_results.items()},
        **{f"{k}_std": v["acc_std"] for k, v in dec_results.items()},
        **{f"{k}_p05": v["null_p05"] for k, v in dec_results.items()},
        **{f"{k}_p95": v["null_p95"] for k, v in dec_results.items()},
    )

    summary = {
        "pair_id": pair_id,
        "player": player,
        "n_epochs_total": len(epochs_full),
        "lda_shrinkage": config.LDA_SHRINKAGE,
        "n_cv_folds": config.N_CV_FOLDS,
        "cv_scheme": "chronological_10fold",
        "pseudotrials_per_class_fold": config.N_PSEUDOTRIALS,
        "peak_accuracy_pct": {
            k: {
                "peak_pct": round(float(np.max(v["acc_mean"])), 2),
                "peak_time_s": round(float(bin_centers[int(np.argmax(v["acc_mean"]))]), 3),
                "n_bins_above_p95": int(np.sum(v["acc_mean"] > v["null_p95"])),
            }
            for k, v in dec_results.items()
        },
        "figures": {**erp_figs, "lda_decoding": dec_fig},
    }
    save_json(summary, qc_path)
    print(f"[decode] Done {pair_id}/{player}.")
    return summary
