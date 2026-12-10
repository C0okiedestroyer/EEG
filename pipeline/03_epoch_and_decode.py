"""Step 03: 3-phase epoching, Oz ERPs, scalp topomaps & time-resolved 3-class LDA decoding.

Matches Moerel et al. (2025) analysis protocol using clean standard libraries (MNE + scikit-learn):
1. Builds full 480-trial metadata BEFORE epoching so prior-trial labels never shift.
2. Epochs -0.2 to +5.0 s, splits into Decision (0-2 s), Response (2-4 s), Feedback (4-5 s),
   and baseline-corrects each stage to (-0.2, 0.0 s).
3. Computes & plots Oz phase-locked ERPs and Response-phase scalp topographies.
4. Averages each stage into 250 ms bins (20 bins across 0-5 s) and saves *_binned.npz
   for both LDA decoding here and extended RSA in Step 04.
5. Runs contiguous chronological 10-fold CV with regularized LDA (shrinkage=0.01) and
   20 pseudotrials per class/fold (averaging 4 trials), plus a permutation null band.

Usage:
    python pipeline/03_epoch_and_decode.py --pair sub-01 --player player2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.utils import (
    RESP_NAMES,
    build_trial_metadata,
    load_pair_metadata,
    save_json,
)

mne.set_log_level("WARNING")


def load_data(pair_id: str, player: str) -> tuple[mne.io.BaseRaw, pd.DataFrame]:
    """Load cleaned continuous 256 Hz raw FIF from Step 02 and BIDS events.tsv."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    if not clean_fif.exists():
        raise FileNotFoundError(f"Run Step 02 first; missing {clean_fif}")
    raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
    meta = load_pair_metadata(pair_id)
    return raw, meta["events_df"]


def create_phase_epochs(
    raw: mne.io.BaseRaw,
    events_df: pd.DataFrame,
    player: str,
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
        raise ValueError(f"Expected {n_bins * n_samp_bin} samples, got {data.shape[2]}")
    n_trials, n_ch, _ = data.shape
    return data.reshape(n_trials, n_ch, n_bins, n_samp_bin).mean(axis=-1)


def make_chronological_folds(y: np.ndarray, n_splits: int) -> np.ndarray:
    """Create contiguous chronological folds (matching CoSMoMVPA) to prevent temporal leakage."""
    classes = np.unique(y)
    chunks = np.array_split(np.arange(len(y)), n_splits)
    fold_ids = np.empty(len(y), dtype=int)
    for fi, ch in enumerate(chunks):
        fold_ids[ch] = fi

    # Fallback to unshuffled StratifiedKFold only if a chronological fold misses a class
    if not all(np.sum((fold_ids == f) & (y == c)) > 0 for f in range(n_splits) for c in classes):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=False)
        for fi, (_, test_idx) in enumerate(skf.split(np.zeros((len(y), 1)), y)):
            fold_ids[test_idx] = fi
    return fold_ids


def build_pseudotrials(
    X: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
    rng: np.random.Generator,
    n_pseudo: int = config.N_PSEUDOTRIALS_PER_CLASS_FOLD,
    avg_n: int = config.TRIALS_PER_PSEUDOTRIAL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average random subsets of 4 trials within each fold & class into 20 pseudotrials."""
    classes = np.unique(y)
    n_folds = int(fold_ids.max()) + 1
    total = n_folds * len(classes) * n_pseudo

    pX = np.empty((total, X.shape[1], X.shape[2]), dtype=np.float64)
    py = np.empty(total, dtype=int)
    pf = np.empty(total, dtype=int)

    k = 0
    for f in range(n_folds):
        for c in classes:
            idx = np.where((fold_ids == f) & (y == c))[0]
            replace = len(idx) < avg_n
            for _ in range(n_pseudo):
                chosen = rng.choice(idx, size=avg_n, replace=replace)
                pX[k] = X[chosen].mean(axis=0)
                py[k] = c
                pf[k] = f
                k += 1
    return pX, py, pf


def decode_one_target_lda(
    X_binned: np.ndarray,
    y_labels: np.ndarray,
    valid_mask: np.ndarray | None = None,
    n_repeats: int = config.N_DECODE_REPEATS,
    n_perms: int = config.N_PERMUTATIONS_SINGLE_SUBJ,
    seed: int = config.RANDOM_SEED,
) -> dict[str, np.ndarray]:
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
        pX, py, pf = build_pseudotrials(X, labels_vec, fold_ids, rng)
        accs = np.empty(n_bins, dtype=np.float64)
        for b in range(n_bins):
            Xb = pX[:, :, b]
            fold_scores = []
            for f in range(config.N_CV_FOLDS):
                tr = pf != f
                te = pf == f
                clf.fit(Xb[tr], py[tr])
                y_pred = clf.predict(Xb[te])
                fold_scores.append(balanced_accuracy_score(py[te], y_pred))
            accs[b] = np.mean(fold_scores) * 100.0
        return accs

    # Observed decoding accuracy averaged over repeated pseudotrial draws
    rep_accs = np.zeros((n_repeats, n_bins), dtype=np.float64)
    for rep in range(n_repeats):
        rep_accs[rep] = _eval_once(y, np.random.default_rng(seed + rep))

    # Empirical permutation null (shuffle labels within each fold so fold balance stays intact)
    perm_accs = np.zeros((n_perms, n_bins), dtype=np.float64)
    for pi in range(n_perms):
        rng_p = np.random.default_rng(seed + 10_000 + pi)
        y_perm = y.copy()
        for f in range(config.N_CV_FOLDS):
            idx_f = np.where(fold_ids == f)[0]
            y_perm[idx_f] = rng_p.permutation(y_perm[idx_f])
        perm_accs[pi] = _eval_once(y_perm, rng_p)

    return {
        "acc_mean": rep_accs.mean(axis=0).astype(np.float32),
        "acc_std": rep_accs.std(axis=0).astype(np.float32),
        "null_p05": np.percentile(perm_accs, 5, axis=0).astype(np.float32),
        "null_p95": np.percentile(perm_accs, 95, axis=0).astype(np.float32),
        "n_trials_used": int(len(y)),
    }


def plot_erps_and_topomaps(
    pair_id: str,
    player: str,
    phase_epochs: dict[str, mne.Epochs],
) -> dict[str, str]:
    """Generate clean Milestone 3 ERP plots at Oz and Response-phase scalp topomaps."""
    fig_dir = config.get_fig_dir(pair_id, player)
    saved: dict[str, str] = {}

    # 1. Oz phase-locked ERPs (Decision, Response, Feedback)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    phase_specs = [
        ("decision", "Decision (0-2 s)"),
        ("response", "Response (0-2 s)"),
        ("feedback", "Feedback (0-1 s)"),
    ]
    colors = {"Rock": "#1f77b4", "Paper": "#2ca02c", "Scissors": "#d62728"}

    for ax, (key, title) in zip(axes, phase_specs):
        ep = phase_epochs[key]
        for cond in ["Rock", "Paper", "Scissors"]:
            if cond in ep.event_id and len(ep[cond]) > 0:
                ev = ep[cond].average(picks=[config.ERP_PLOT_CHANNEL])
                ax.plot(ev.times, ev.data[0] * 1e6, label=cond, lw=1.6, color=colors[cond])
        ev_all = ep["own_resp > 0"].average(picks=[config.ERP_PLOT_CHANNEL])
        ax.plot(ev_all.times, ev_all.data[0] * 1e6, color="black", lw=2.0, ls="--", label="All valid")
        ax.axvline(0.0, color="gray", ls=":", lw=1.2)
        ax.axhline(0.0, color="gray", ls="-", lw=0.7, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Time relative to phase onset (s)")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel(f"Amplitude at {config.ERP_PLOT_CHANNEL} (uV)")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{pair_id} {player}: Phase-Locked ERPs at {config.ERP_PLOT_CHANNEL} (JAMICA Cleaned)", fontsize=12)
    fig.tight_layout()
    erp_path = fig_dir / "03_erps_Oz.png"
    fig.savefig(erp_path, dpi=150)
    plt.close(fig)
    saved["erps_oz"] = str(erp_path)

    # 2. Response-phase scalp topographies
    ev_res_all = phase_epochs["response"]["own_resp > 0"].average()
    topo_fig = ev_res_all.plot_topomap(times=config.TOPOMAP_TIMES, ch_type="eeg", show=False)
    topo_fig.suptitle(f"{pair_id} {player}: Response-Phase Scalp Topographies", y=1.02)
    topo_path = fig_dir / "03_response_topomaps.png"
    topo_fig.savefig(topo_path, dpi=150, bbox_inches="tight")
    plt.close(topo_fig)
    saved["response_topomaps"] = str(topo_path)

    return saved


def plot_lda_decoding(
    pair_id: str,
    player: str,
    results: dict[str, dict],
) -> str:
    """Plot 4-panel time-resolved 3-class LDA decoding (matching Moerel et al. Fig. 2 layout)."""
    fig_dir = config.get_fig_dir(pair_id, player)
    bin_centers = np.arange(20) * config.BIN_WIDTH_SEC + config.BIN_WIDTH_SEC / 2.0

    panels = [
        ("own_resp", "A) Own Response"),
        ("opp_resp", "B) Opponent's Response"),
        ("own_prev_resp", "C) Own Previous Response"),
        ("opp_prev_resp", "D) Opponent's Previous Response"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, panels):
        res = results[key]
        acc = res["acc_mean"]
        p05, p95 = res["null_p05"], res["null_p95"]

        # Phase background shading
        ax.axvspan(0.0, 2.0, color="#fff3e0", alpha=0.55)
        ax.axvspan(2.0, 4.0, color="#ffebee", alpha=0.55)
        ax.axvspan(4.0, 5.0, color="#f3e5f5", alpha=0.55)
        ax.axvline(2.0, color="gray", ls="--", lw=0.9)
        ax.axvline(4.0, color="gray", ls="--", lw=0.9)
        ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")

        ax.fill_between(bin_centers, p05, p95, color="gray", alpha=0.22, label="5-95% perm. null")
        ax.plot(bin_centers, acc, "o-", color="#1565c0", lw=2.0, ms=4.5, label="LDA accuracy")

        # Mark bins exceeding 95th percentile of single-subject permutation null
        sig = acc > p95
        if np.any(sig):
            ax.scatter(bin_centers[sig], acc[sig], color="#d32f2f", s=50, zorder=5, label="> 95% null")

        ax.set_title(f"{title} (n={res['n_trials_used']} trials)")
        ax.set_ylim(20, 58)
        ax.grid(True, alpha=0.25)

        # Phase labels at top
        ax.text(1.0, 55.5, "Decision", ha="center", fontsize=8, color="#e65100")
        ax.text(3.0, 55.5, "Response", ha="center", fontsize=8, color="#b71c1c")
        ax.text(4.5, 55.5, "Feedback", ha="center", fontsize=8, color="#4a148c")

    axes[1, 0].set_xlabel("Time in trial (s)")
    axes[1, 1].set_xlabel("Time in trial (s)")
    axes[0, 0].set_ylabel("3-Class Decoding Accuracy (%)")
    axes[1, 0].set_ylabel("3-Class Decoding Accuracy (%)")
    axes[0, 1].legend(loc="lower right", fontsize=8)

    fig.suptitle(
        f"{pair_id} {player}: Time-Resolved Regularized LDA Decoding (250 ms bins, Chronological 10-Fold CV)",
        fontsize=12.5,
    )
    fig.tight_layout()
    out_path = fig_dir / "03_lda_decoding.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def run(pair_id: str, player: str) -> None:
    print(f"[Step 03] Epoching, ERPs & 3-class LDA decoding for {pair_id} / {player} ...")
    p_dir = config.get_player_deriv_dir(pair_id, player)
    raw, events_df = load_data(pair_id, player)

    epochs_full, phase_epochs = create_phase_epochs(raw, events_df, player)
    epochs_full.save(p_dir / f"{pair_id}_{player}_full_epo.fif", overwrite=True, verbose=False)

    # 20 x 250 ms binned tensor: shape (n_trials, 64, 20)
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
        p_dir / f"{pair_id}_{player}_binned.npz",
        X_binned=X_binned,
        ch_names=np.array(epochs_full.ch_names),
        bin_centers=np.arange(20) * config.BIN_WIDTH_SEC + config.BIN_WIDTH_SEC / 2.0,
    )

    erp_figs = plot_erps_and_topomaps(pair_id, player, phase_epochs)

    # Decode all 4 targets
    not_block_start = ~meta_df["is_block_start"].to_numpy()
    target_specs = [
        ("own_resp", meta_df["own_resp"].to_numpy(), None),
        ("opp_resp", meta_df["opp_resp"].to_numpy(), None),
        ("own_prev_resp", meta_df["own_prev_resp"].to_numpy(), not_block_start),
        ("opp_prev_resp", meta_df["opp_prev_resp"].to_numpy(), not_block_start),
    ]

    dec_results: dict[str, dict] = {}
    for key, labels, vmask in target_specs:
        print(f"  Decoding target: {key} ...")
        dec_results[key] = decode_one_target_lda(X_binned, labels, valid_mask=vmask)

    dec_fig = plot_lda_decoding(pair_id, player, dec_results)

    # Save numeric decoding arrays + summary JSON
    np.savez_compressed(
        p_dir / f"{pair_id}_{player}_lda_decoding.npz",
        bin_centers=np.arange(20) * config.BIN_WIDTH_SEC + config.BIN_WIDTH_SEC / 2.0,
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
        "pseudotrials_per_class_fold": config.N_PSEUDOTRIALS_PER_CLASS_FOLD,
        "peak_accuracy_pct": {
            k: {
                "peak_pct": round(float(np.max(v["acc_mean"])), 2),
                "peak_time_s": round(float((int(np.argmax(v["acc_mean"])) + 0.5) * config.BIN_WIDTH_SEC), 3),
                "n_bins_above_p95": int(np.sum(v["acc_mean"] > v["null_p95"])),
            }
            for k, v in dec_results.items()
        },
        "figures": {**erp_figs, "lda_decoding": dec_fig},
    }
    save_json(summary, p_dir / "03_decode_qc.json")
    print(f"[Step 03] Done for {pair_id}/{player}. Peak accuracies: {summary['peak_accuracy_pct']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 03: Epoching, ERPs & 3-class LDA decoding.")
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=["player1", "player2"])
    args = parser.parse_args()
    run(args.pair, args.player)
