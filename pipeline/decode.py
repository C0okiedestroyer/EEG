"""Step 03: 3-phase epoching, Oz ERPs, scalp topomaps & time-resolved 3-class LDA decoding.

Usage (notebook):
    from pipeline import decode
    decode.run("sub-01", "player2")
    decode.plot_dyad_lda_comparison("sub-01")

Usage (CLI):
    python -m pipeline.decode --pair sub-01 --player player2
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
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
    configure_logging,
    load_json,
    load_pair_metadata,
    save_json,
    summarize_match,
)

logger = logging.getLogger(__name__)

DECODING_PANELS: tuple[tuple[str, str], ...] = (
    ("own_resp", "A) Own Response"),
    ("opp_resp", "B) Opponent's Response"),
    ("own_prev_resp", "C) Own Previous Response"),
    ("opp_prev_resp", "D) Opponent's Previous Response"),
)


@dataclass(frozen=True)
class LDAResult:
    """Single-target time-resolved LDA decoding accuracy and permutation null bounds."""

    acc_mean: np.ndarray
    acc_std: np.ndarray
    null_p05: np.ndarray
    null_p95: np.ndarray
    n_trials_used: int


def load_data(pair_id: str, player: config.PlayerId) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    """Load cleaned continuous 256 Hz raw FIF from Step 02 and BIDS events.tsv."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    if not clean_fif.exists():
        raise FileNotFoundError(
            f"Run pipeline.preprocess.run({pair_id!r}, {player!r}) first; missing {clean_fif}."
        )
    raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
    meta = load_pair_metadata(pair_id)
    return raw, meta.events_df


def create_phase_epochs(
    raw: mne.io.BaseRaw,
    events_df: pd.DataFrame,
    player: config.PlayerId,
) -> tuple[mne.Epochs, dict[str, mne.Epochs]]:
    """Build trial metadata first, epoch -0.2..5.02 s, and split into 3 baseline-corrected phases."""
    trial_meta = build_trial_metadata(events_df, player)
    sfreq = float(raw.info["sfreq"])
    samples = np.round(trial_meta["onset"].to_numpy() * sfreq).astype(int)
    mne_events = np.column_stack(
        [samples, np.zeros(len(samples), dtype=int), trial_meta["own_resp"].to_numpy()]
    )

    present_codes = set(np.unique(mne_events[:, 2]))
    event_id = {name: code for code, name in RESP_NAMES.items() if code in present_codes}

    epochs_full = mne.Epochs(
        raw,
        mne_events,
        event_id=event_id,
        tmin=config.EPOCH_TMIN,
        tmax=config.EPOCH_TMAX,
        baseline=None,
        metadata=trial_meta,
        preload=True,
        reject_by_annotation=False,
        verbose=False,
    )

    ep_dec = epochs_full.copy().crop(tmin=None, tmax=2.0).apply_baseline(config.BASELINE, verbose=False)

    ep_res = epochs_full.copy().crop(tmin=1.8, tmax=4.0)
    ep_res.shift_time(-2.0)
    ep_res.apply_baseline(config.BASELINE, verbose=False)

    ep_fb = epochs_full.copy().crop(tmin=3.8, tmax=5.0)
    ep_fb.shift_time(-4.0)
    ep_fb.apply_baseline(config.BASELINE, verbose=False)

    return epochs_full, {"decision": ep_dec, "response": ep_res, "feedback": ep_fb}


def bin_phase_epochs(ep: mne.Epochs, n_bins: int, bin_sec: float = config.BIN_WIDTH_SEC) -> np.ndarray:
    """Average epoch voltages into contiguous 250 ms bins starting at t = 0.0 s."""
    sfreq = int(round(ep.info["sfreq"]))
    n_samp_bin = int(round(bin_sec * sfreq))
    t0 = int(ep.time_as_index(0.0)[0])
    data = ep.get_data(picks="eeg")[:, :, t0 : t0 + n_bins * n_samp_bin]
    if data.shape[2] != n_bins * n_samp_bin:
        raise ValueError(f"Expected {n_bins * n_samp_bin} samples, got {data.shape[2]}.")
    n_trials, n_ch, _ = data.shape
    return data.reshape(n_trials, n_ch, n_bins, n_samp_bin).mean(axis=-1)


def make_chronological_folds(y: np.ndarray, n_splits: int) -> np.ndarray:
    """Create contiguous chronological folds (matching CoSMoMVPA) to prevent temporal leakage."""
    classes = np.unique(y)
    chunks = np.array_split(np.arange(len(y)), n_splits)
    fold_ids = np.empty(len(y), dtype=int)
    for fold_idx, chunk in enumerate(chunks):
        fold_ids[chunk] = fold_idx

    # Fall back to unshuffled StratifiedKFold only if a chronological fold misses a class
    if not all(np.any((fold_ids == f) & (y == c)) for f in range(n_splits) for c in classes):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=False)
        for fold_idx, (_, test_idx) in enumerate(skf.split(np.zeros((len(y), 1)), y)):
            fold_ids[test_idx] = fold_idx
    return fold_ids


def build_pseudotrials(
    X: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
    rng: np.random.Generator,
    n_pseudo: int = config.N_PSEUDOTRIALS_PER_CLASS_FOLD,
    avg_n: int = config.TRIALS_PER_PSEUDOTRIAL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average random subsets of trials within each fold & class into pseudotrials."""
    classes = np.unique(y)
    n_folds = int(fold_ids.max()) + 1
    total = n_folds * len(classes) * n_pseudo

    pseudo_x = np.empty((total, X.shape[1], X.shape[2]), dtype=np.float64)
    pseudo_y = np.empty(total, dtype=int)
    pseudo_folds = np.empty(total, dtype=int)

    cursor = 0
    for fold_idx in range(n_folds):
        for cls in classes:
            idx = np.flatnonzero((fold_ids == fold_idx) & (y == cls))
            replace = len(idx) < avg_n
            for _ in range(n_pseudo):
                chosen = rng.choice(idx, size=avg_n, replace=replace)
                pseudo_x[cursor] = X[chosen].mean(axis=0)
                pseudo_y[cursor] = cls
                pseudo_folds[cursor] = fold_idx
                cursor += 1
    return pseudo_x, pseudo_y, pseudo_folds


def decode_one_target_lda(
    X_binned: np.ndarray,
    y_labels: np.ndarray,
    valid_mask: np.ndarray | None = None,
    n_repeats: int = config.N_DECODE_REPEATS,
    n_perms: int = config.N_PERMUTATIONS_SINGLE_SUBJ,
    seed: int = config.RANDOM_SEED,
) -> LDAResult:
    """Run chronological 10-fold regularized LDA (sklearn) + empirical permutation null band."""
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

    def _eval_once(labels_vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        pseudo_x, pseudo_y, pseudo_folds = build_pseudotrials(X, labels_vec, fold_ids, rng)
        accs = np.empty(n_bins, dtype=np.float64)
        for bin_idx in range(n_bins):
            x_bin = pseudo_x[:, :, bin_idx]
            fold_scores = []
            for fold_idx in range(config.N_CV_FOLDS):
                train_mask = pseudo_folds != fold_idx
                test_mask = pseudo_folds == fold_idx
                clf.fit(x_bin[train_mask], pseudo_y[train_mask])
                y_pred = clf.predict(x_bin[test_mask])
                fold_scores.append(balanced_accuracy_score(pseudo_y[test_mask], y_pred))
            accs[bin_idx] = np.mean(fold_scores) * 100.0
        return accs

    rep_accs = np.zeros((n_repeats, n_bins), dtype=np.float64)
    for rep in range(n_repeats):
        rep_accs[rep] = _eval_once(y, np.random.default_rng(seed + rep))

    # Empirical permutation null (shuffle labels within each fold so fold balance stays intact)
    perm_accs = np.zeros((n_perms, n_bins), dtype=np.float64)
    for perm_idx in range(n_perms):
        rng_perm = np.random.default_rng(seed + 10_000 + perm_idx)
        y_perm = y.copy()
        for fold_idx in range(config.N_CV_FOLDS):
            idx_fold = np.flatnonzero(fold_ids == fold_idx)
            y_perm[idx_fold] = rng_perm.permutation(y_perm[idx_fold])
        perm_accs[perm_idx] = _eval_once(y_perm, rng_perm)

    return LDAResult(
        acc_mean=rep_accs.mean(axis=0).astype(np.float32),
        acc_std=rep_accs.std(axis=0).astype(np.float32),
        null_p05=np.percentile(perm_accs, 5, axis=0).astype(np.float32),
        null_p95=np.percentile(perm_accs, 95, axis=0).astype(np.float32),
        n_trials_used=int(len(y)),
    )


def plot_erps_and_topomaps(
    pair_id: str,
    player: config.PlayerId,
    phase_epochs: dict[str, mne.Epochs],
) -> dict[str, str]:
    """Generate phase-locked ERP plots at Oz and Response-phase scalp topomaps."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    saved: dict[str, str] = {}

    # 1. Oz phase-locked ERPs (Decision, Response, Feedback)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    phase_specs = (
        ("decision", "Decision (0-2 s)"),
        ("response", "Response (0-2 s)"),
        ("feedback", "Feedback (0-1 s)"),
    )
    colors = {"Rock": "#1f77b4", "Paper": "#2ca02c", "Scissors": "#d62728"}
    try:
        for ax, (key, title) in zip(axes, phase_specs):
            ep = phase_epochs[key]
            for cond, color in colors.items():
                if cond in ep.event_id and len(ep[cond]) > 0:
                    ev = ep[cond].average(picks=[config.ERP_PLOT_CHANNEL])
                    ax.plot(ev.times, ev.data[0] * 1e6, label=cond, lw=1.6, color=color)
            ev_all = ep["own_resp > 0"].average(picks=[config.ERP_PLOT_CHANNEL])
            ax.plot(ev_all.times, ev_all.data[0] * 1e6, color="black", lw=2.0, ls="--", label="All valid")
            ax.axvline(0.0, color="gray", ls=":", lw=1.2)
            ax.axhline(0.0, color="gray", ls="-", lw=0.7, alpha=0.6)
            ax.set_title(title)
            ax.set_xlabel("Time relative to phase onset (s)")
            ax.grid(True, alpha=0.25)

        axes[0].set_ylabel(f"Amplitude at {config.ERP_PLOT_CHANNEL} (uV)")
        axes[2].legend(loc="upper right", fontsize=8)
        fig.suptitle(
            f"{pair_id} {player}: Phase-Locked ERPs at {config.ERP_PLOT_CHANNEL} (JAMICA Cleaned)",
            fontsize=12,
        )
        fig.tight_layout()
        erp_path = fig_dir / "03_erps_Oz.png"
        fig.savefig(erp_path, dpi=150)
    finally:
        plt.close(fig)
    saved["erps_oz"] = str(erp_path)

    # 2. Response-phase scalp topographies
    ev_res_all = phase_epochs["response"]["own_resp > 0"].average()
    topo_fig = ev_res_all.plot_topomap(times=list(config.TOPOMAP_TIMES), ch_type="eeg", show=False)
    try:
        topo_fig.suptitle(f"{pair_id} {player}: Response-Phase Scalp Topographies", y=1.02)
        topo_path = fig_dir / "03_response_topomaps.png"
        topo_fig.savefig(topo_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(topo_fig)
    saved["response_topomaps"] = str(topo_path)

    return saved


def plot_lda_decoding(
    pair_id: str,
    player: config.PlayerId,
    results: dict[str, LDAResult],
) -> str:
    """Plot 4-panel time-resolved 3-class LDA decoding (matching Moerel et al. Fig. 2 layout)."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    bin_centers = config.get_bin_centers()
    out_path = fig_dir / "03_lda_decoding.png"

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    try:
        for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
            res = results[key]
            add_phase_shading(ax, label_y=55.5)
            ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
            ax.fill_between(
                bin_centers, res.null_p05, res.null_p95, color="gray", alpha=0.22, label="5-95% perm. null"
            )
            ax.plot(bin_centers, res.acc_mean, "o-", color="#1565c0", lw=2.0, ms=4.5, label="LDA accuracy")

            sig = res.acc_mean > res.null_p95
            if np.any(sig):
                ax.scatter(
                    bin_centers[sig], res.acc_mean[sig], color="#d32f2f", s=50, zorder=5, label="> 95% null"
                )

            ax.set_title(f"{title} (n={res.n_trials_used} trials)")
            ax.set_ylim(20, 58)
            ax.grid(True, alpha=0.25)

        axes[1, 0].set_xlabel("Time in trial (s)")
        axes[1, 1].set_xlabel("Time in trial (s)")
        axes[0, 0].set_ylabel("3-Class Decoding Accuracy (%)")
        axes[1, 0].set_ylabel("3-Class Decoding Accuracy (%)")
        axes[0, 1].legend(loc="lower right", fontsize=8)

        fig.suptitle(
            f"{pair_id} {player}: Time-Resolved Regularized LDA Decoding "
            "(250 ms bins, Chronological 10-Fold CV)",
            fontsize=12.5,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return str(out_path)


def plot_dyad_lda_comparison(pair_id: str) -> Path:
    """Plot Winner vs. Loser (Player 1 vs. Player 2) 4-panel LDA decoding comparison for a pair."""
    p1_npz = config.get_player_deriv_dir(pair_id, "player1") / f"{pair_id}_player1_lda_decoding.npz"
    p2_npz = config.get_player_deriv_dir(pair_id, "player2") / f"{pair_id}_player2_lda_decoding.npz"
    if not (p1_npz.exists() and p2_npz.exists()):
        raise FileNotFoundError(
            f"Run pipeline.decode.run for both players of {pair_id} before plotting dyad comparison."
        )

    match = summarize_match(load_pair_metadata(pair_id).events_df)
    p1_label = f"Player 1 ({match.role('player1')}, {match.p1_wins} W)"
    p2_label = f"Player 2 ({match.role('player2')}, {match.p2_wins} W)"

    with np.load(p1_npz) as d1, np.load(p2_npz) as d2:
        bin_centers = d1["bin_centers"]
        out_path = config.get_pair_deriv_dir(pair_id, create=True) / f"{pair_id}_winner_vs_loser_lda.png"

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        try:
            for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
                add_phase_shading(ax, label_y=55.5)
                ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")

                p05 = 0.5 * (d1[f"{key}_p05"] + d2[f"{key}_p05"])
                p95 = 0.5 * (d1[f"{key}_p95"] + d2[f"{key}_p95"])
                ax.fill_between(bin_centers, p05, p95, color="gray", alpha=0.18, label="5-95% perm. null")

                ax.plot(bin_centers, d1[f"{key}_mean"], "o-", color="#1f77b4", lw=2.0, ms=4.5, label=p1_label)
                ax.plot(bin_centers, d2[f"{key}_mean"], "s-", color="#2ca02c", lw=2.0, ms=4.5, label=p2_label)
                ax.set_title(title)
                ax.set_ylim(20, 58)
                ax.grid(True, alpha=0.25)

            axes[1, 0].set_xlabel("Time in trial (s)")
            axes[1, 1].set_xlabel("Time in trial (s)")
            axes[0, 0].set_ylabel("3-Class LDA Accuracy (%)")
            axes[1, 0].set_ylabel("3-Class LDA Accuracy (%)")
            axes[0, 1].legend(loc="lower right", fontsize=8)
            fig.suptitle(
                f"{pair_id}: Player 1 vs. Player 2 — Time-Resolved 3-Class LDA (Fig. 3 Structure)",
                fontsize=12.5,
            )
            fig.tight_layout()
            fig.savefig(out_path, dpi=150)
        finally:
            plt.close(fig)

    logger.info("Saved dyad LDA comparison -> %s", out_path)
    return out_path


def run(pair_id: str, player: config.PlayerId, *, force: bool = False) -> dict[str, Any]:
    """Run epoching, ERPs, topomaps, and 3-class chronological LDA decoding for one player."""
    valid_player = config.validate_player(player)
    p_dir = config.get_player_deriv_dir(pair_id, valid_player)
    lda_npz_path = p_dir / f"{pair_id}_{valid_player}_lda_decoding.npz"
    binned_npz_path = p_dir / f"{pair_id}_{valid_player}_binned.npz"
    qc_path = p_dir / "03_decode_qc.json"

    if not force and lda_npz_path.exists() and binned_npz_path.exists() and qc_path.exists():
        logger.info("[Skip] Step 03 already cached for %s/%s.", pair_id, valid_player)
        return load_json(qc_path)

    p_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Epoching, ERPs & 3-class LDA decoding for %s / %s ...", pair_id, valid_player)
    bin_centers = config.get_bin_centers()

    with mne.use_log_level("WARNING"):
        raw, events_df = load_data(pair_id, valid_player)
        epochs_full, phase_epochs = create_phase_epochs(raw, events_df, valid_player)
        epochs_full.save(p_dir / f"{pair_id}_{valid_player}_full_epo.fif", overwrite=True, verbose=False)

        X_binned = np.concatenate(
            [
                bin_phase_epochs(phase_epochs["decision"], config.N_BINS_DECISION),
                bin_phase_epochs(phase_epochs["response"], config.N_BINS_RESPONSE),
                bin_phase_epochs(phase_epochs["feedback"], config.N_BINS_FEEDBACK),
            ],
            axis=2,
        ).astype(np.float32)

        meta_df = epochs_full.metadata.reset_index(drop=True)
        meta_df.to_csv(p_dir / f"{pair_id}_{valid_player}_trial_metadata.csv", index=False)
        np.savez_compressed(
            binned_npz_path,
            X_binned=X_binned,
            ch_names=np.array(epochs_full.ch_names),
            bin_centers=bin_centers,
        )

        erp_figs = plot_erps_and_topomaps(pair_id, valid_player, phase_epochs)

    not_block_start = ~meta_df["is_block_start"].to_numpy()
    target_specs = (
        ("own_resp", meta_df["own_resp"].to_numpy(), None),
        ("opp_resp", meta_df["opp_resp"].to_numpy(), None),
        ("own_prev_resp", meta_df["own_prev_resp"].to_numpy(), not_block_start),
        ("opp_prev_resp", meta_df["opp_prev_resp"].to_numpy(), not_block_start),
    )

    dec_results: dict[str, LDAResult] = {}
    for key, labels, valid_mask in target_specs:
        logger.info("Decoding target: %s ...", key)
        dec_results[key] = decode_one_target_lda(X_binned, labels, valid_mask=valid_mask)

    dec_fig = plot_lda_decoding(pair_id, valid_player, dec_results)

    np.savez_compressed(
        lda_npz_path,
        bin_centers=bin_centers,
        **{f"{k}_mean": v.acc_mean for k, v in dec_results.items()},
        **{f"{k}_std": v.acc_std for k, v in dec_results.items()},
        **{f"{k}_p05": v.null_p05 for k, v in dec_results.items()},
        **{f"{k}_p95": v.null_p95 for k, v in dec_results.items()},
    )

    summary: dict[str, Any] = {
        "pair_id": pair_id,
        "player": valid_player,
        "n_epochs_total": len(epochs_full),
        "lda_shrinkage": config.LDA_SHRINKAGE,
        "n_cv_folds": config.N_CV_FOLDS,
        "cv_scheme": "chronological_10fold",
        "pseudotrials_per_class_fold": config.N_PSEUDOTRIALS_PER_CLASS_FOLD,
        "peak_accuracy_pct": {
            k: {
                "peak_pct": round(float(np.max(v.acc_mean)), 2),
                "peak_time_s": round(float(bin_centers[int(np.argmax(v.acc_mean))]), 3),
                "n_bins_above_p95": int(np.sum(v.acc_mean > v.null_p95)),
            }
            for k, v in dec_results.items()
        },
        "figures": {**erp_figs, "lda_decoding": dec_fig},
    }
    save_json(summary, qc_path)
    logger.info("Step 03 complete for %s/%s. Peaks: %s", pair_id, valid_player, summary["peak_accuracy_pct"])
    return summary


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Step 03: Epoching, ERPs & 3-class LDA decoding."
    )
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=config.PLAYERS)
    parser.add_argument("--force", action="store_true", help="Recompute even if cached")
    args = parser.parse_args()
    run(args.pair, args.player, force=args.force)


if __name__ == "__main__":
    main()
