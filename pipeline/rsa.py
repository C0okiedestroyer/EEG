"""Step 04 (Extended Analysis): Time-Resolved 9x9 Joint-Action RSA via mne-rsa.

Methodological design for Rock-Paper-Scissors:
- Represents each trial by its 9 Joint-Action Game States:
  (Own Move, Opponent Move) in {R, P, S} x {R, P, S} -> 9x9 neural RDM (36 unique pairs)
  per 250 ms bin using 5-fold cross-validation via `mne-rsa`.
- Evaluates 3 theoretical Model RDMs simultaneously:
    1. Own Move Model RDM      (same vs. different own move)
    2. Opponent Move Model RDM (same vs. different opponent move)
    3. Game Outcome Model RDM  (same vs. different outcome: Win / Loss / Draw)
- Repeated for both Current-Trial and Previous-Trial joint game states.

Usage (notebook):
    from pipeline import rsa
    rsa.run("sub-01", "player2")

Usage (CLI):
    python -m pipeline.rsa --pair sub-01 --player player2
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import matplotlib.pyplot as plt
import mne_rsa
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

import config
from pipeline.utils import (
    add_phase_shading,
    configure_logging,
    load_json,
    save_json,
)

logger = logging.getLogger(__name__)

# Canonical 9 joint-action states: "Own-Opponent"
JOINT_STATES: Final[tuple[str, ...]] = (
    "R-R", "R-P", "R-S",
    "P-R", "P-P", "P-S",
    "S-R", "S-P", "S-S",
)

OUTCOME_MAP: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "R-R": "Draw", "P-P": "Draw", "S-S": "Draw",
        "R-S": "Win",  "P-R": "Win",  "S-P": "Win",
        "R-P": "Loss", "P-S": "Loss", "S-R": "Loss",
    }
)

_MOVE_CODE: Final[MappingProxyType[str, int]] = MappingProxyType({"R": 0, "P": 1, "S": 2})
_OUTCOME_CODE: Final[MappingProxyType[str, int]] = MappingProxyType({"Draw": 0, "Win": 1, "Loss": 2})


@dataclass(frozen=True)
class RSAResult:
    """Time-resolved 9x9 neural RDMs and model RSA correlations for one trial alignment."""

    states: np.ndarray
    model_names: np.ndarray
    neural_rdms: np.ndarray
    rsa_scores: np.ndarray
    null_p95: np.ndarray
    n_trials_used: int


def load_data(pair_id: str, player: config.PlayerId) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load 250 ms binned epochs and trial metadata saved by Step 03."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    binned_path = p_dir / f"{pair_id}_{player}_binned.npz"
    meta_path = p_dir / f"{pair_id}_{player}_trial_metadata.csv"
    if not binned_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Run pipeline.decode.run({pair_id!r}, {player!r}) first; "
            f"missing {binned_path} or {meta_path}."
        )

    with np.load(binned_path) as npz:
        X_binned = npz["X_binned"].astype(np.float64)
        bin_centers = npz["bin_centers"].astype(np.float64)
    meta_df = pd.read_csv(meta_path)
    return X_binned, bin_centers, meta_df


def build_joint_state_model_rdms(states: list[str]) -> dict[str, np.ndarray]:
    """Build condensed categorical model RDMs (0=same, 1=different) using mne_rsa.compute_rdm."""
    own_codes = np.array([_MOVE_CODE[s.split("-")[0]] for s in states])[:, None]
    opp_codes = np.array([_MOVE_CODE[s.split("-")[1]] for s in states])[:, None]
    out_codes = np.array([_OUTCOME_CODE[OUTCOME_MAP[s]] for s in states])[:, None]

    return {
        "Own Move": mne_rsa.compute_rdm(own_codes, metric="hamming"),
        "Opponent Move": mne_rsa.compute_rdm(opp_codes, metric="hamming"),
        "Game Outcome": mne_rsa.compute_rdm(out_codes, metric="hamming"),
    }


def run_time_resolved_rsa(
    X_binned: np.ndarray,
    state_labels: np.ndarray,
    valid_mask: np.ndarray,
) -> RSAResult:
    """Compute cross-validated 9x9 neural RDMs and Spearman RSA across all bins via mne-rsa."""
    X = X_binned[valid_mask]
    labels = state_labels[valid_mask]
    present_states = [s for s in JOINT_STATES if np.sum(labels == s) >= config.RSA_N_FOLDS]
    if len(present_states) < 6:
        raise ValueError(
            f"Too few joint states with >= {config.RSA_N_FOLDS} trials: {present_states}"
        )

    keep = np.isin(labels, present_states)
    X = X[keep]
    labels = labels[keep]

    # Align model RDMs to sorted(present_states) (exact order returned by mne_rsa)
    sorted_states = sorted(present_states)
    aligned_models = build_joint_state_model_rdms(sorted_states)
    model_names = list(aligned_models.keys())
    model_list = [aligned_models[k] for k in model_names]

    n_bins = X.shape[2]
    n_pairs = len(sorted_states) * (len(sorted_states) - 1) // 2
    neural_rdms = np.empty((n_bins, n_pairs), dtype=np.float64)
    rsa_scores = np.empty((len(model_names), n_bins), dtype=np.float64)

    cv = StratifiedKFold(n_splits=config.RSA_N_FOLDS, shuffle=False)
    labels_list = labels.tolist()

    for bin_idx in range(n_bins):
        x_bin = X[:, :, bin_idx]
        rdm_bin = mne_rsa.rdm_array(
            x_bin,
            patches=None,
            dist_metric=config.RSA_DATA_METRIC,
            labels=labels_list,
            n_folds=cv,
        )
        if hasattr(rdm_bin, "__next__"):
            rdm_bin = next(rdm_bin)
        neural_rdms[bin_idx] = np.asarray(rdm_bin, dtype=np.float64)

        scores_bin = mne_rsa.rsa_array(
            x_bin,
            rdm_model=model_list,
            patches=None,
            data_rdm_metric=config.RSA_DATA_METRIC,
            rsa_metric=config.RSA_COMPARE_METRIC,
            labels_X=labels_list,
            labels_rdm_model=sorted_states,
            n_folds=cv,
        )
        rsa_scores[:, bin_idx] = np.asarray(scores_bin, dtype=np.float64).ravel()

    # Permutation null (shuffle state labels of the 9x9 RDM matrix -> 95th percentile threshold)
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_states = len(sorted_states)
    null_dist = np.zeros((len(model_names), config.RSA_N_PERMUTATIONS, n_bins), dtype=np.float64)
    for model_idx, model_rdm in enumerate(model_list):
        model_sq = squareform(model_rdm)
        for perm_idx in range(config.RSA_N_PERMUTATIONS):
            perm = rng.permutation(n_states)
            perm_rdm = squareform(model_sq[np.ix_(perm, perm)], checks=False)
            for bin_idx in range(n_bins):
                null_dist[model_idx, perm_idx, bin_idx] = spearmanr(
                    neural_rdms[bin_idx], perm_rdm
                ).statistic

    null_p95 = np.nanpercentile(null_dist, 95, axis=1)

    return RSAResult(
        states=np.array(sorted_states),
        model_names=np.array(model_names),
        neural_rdms=neural_rdms.astype(np.float32),
        rsa_scores=rsa_scores.astype(np.float32),
        null_p95=null_p95.astype(np.float32),
        n_trials_used=int(len(labels)),
    )


def plot_rsa_results(
    pair_id: str,
    player: config.PlayerId,
    bin_centers: np.ndarray,
    rsa_curr: RSAResult,
    rsa_prev: RSAResult,
) -> dict[str, str]:
    """Save (1) time-resolved RSA curves and (2) Model vs. Empirical 9x9 RDMs."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    saved: dict[str, str] = {}

    # 1. Time-resolved RSA curves (Current Trial vs. Previous Trial)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    colors = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}
    try:
        for ax, (res, title) in zip(
            axes,
            (
                (rsa_curr, f"Current-Trial 9x9 RSA (n={rsa_curr.n_trials_used})"),
                (rsa_prev, f"Previous-Trial 9x9 RSA (n={rsa_prev.n_trials_used})"),
            ),
        ):
            add_phase_shading(ax)
            ax.axhline(0.0, color="black", ls=":", lw=1.0)

            for model_idx, name in enumerate(res.model_names):
                curve = res.rsa_scores[model_idx]
                p95 = res.null_p95[model_idx]
                ax.plot(bin_centers, curve, "o-", lw=2.0, ms=4.5, color=colors[name], label=name)
                sig = curve > p95
                if np.any(sig):
                    ax.scatter(
                        bin_centers[sig],
                        curve[sig],
                        color=colors[name],
                        edgecolor="black",
                        s=65,
                        zorder=5,
                    )

            ax.set_title(title)
            ax.set_xlabel("Time in trial (s)")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper left", fontsize=8.5)

        axes[0].set_ylabel("RSA Correlation (Spearman rho)")
        fig.suptitle(
            f"{pair_id} {player}: Extended Analysis — Time-Resolved 9x9 Joint-Action RSA (mne-rsa)",
            fontsize=12.5,
        )
        fig.tight_layout()
        tc_path = fig_dir / "04_rsa_timecourse.png"
        fig.savefig(tc_path, dpi=150)
    finally:
        plt.close(fig)
    saved["rsa_timecourse"] = str(tc_path)

    # 2. Theoretical Model RDMs (top) & Phase-Averaged Empirical Neural RDMs (bottom)
    states = list(rsa_curr.states)
    model_rdms = build_joint_state_model_rdms(states)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))
    try:
        for ax, (model_name, model_rdm) in zip(axes[0], model_rdms.items()):
            im = ax.imshow(squareform(model_rdm), cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"Model RDM: {model_name}")
            ax.set_xticks(range(len(states)))
            ax.set_yticks(range(len(states)))
            ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(states, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        dec_end = config.N_BINS_DECISION
        res_end = dec_end + config.N_BINS_RESPONSE
        phase_slices = (
            ("Neural RDM: Decision (0-2 s)", slice(0, dec_end)),
            ("Neural RDM: Response (2-4 s)", slice(dec_end, res_end)),
            ("Neural RDM: Feedback (4-5 s)", slice(res_end, config.N_TOTAL_BINS)),
        )
        for ax, (phase_title, sl) in zip(axes[1], phase_slices):
            avg_rdm = squareform(rsa_curr.neural_rdms[sl].mean(axis=0))
            im = ax.imshow(avg_rdm, cmap="magma")
            ax.set_title(phase_title)
            ax.set_xticks(range(len(states)))
            ax.set_yticks(range(len(states)))
            ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(states, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Corr. dist")

        fig.suptitle(f"{pair_id} {player}: Theoretical vs. Empirical 9x9 Joint-Action RDMs", fontsize=12.5)
        fig.tight_layout()
        rdm_path = fig_dir / "04_rsa_rdms.png"
        fig.savefig(rdm_path, dpi=150)
    finally:
        plt.close(fig)
    saved["rsa_rdms"] = str(rdm_path)

    return saved


def _summarize_rsa(res: RSAResult, bin_centers: np.ndarray) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for model_idx, name in enumerate(res.model_names):
        curve = res.rsa_scores[model_idx]
        peak_idx = int(np.argmax(curve))
        summary[str(name)] = {
            "peak_rho": round(float(curve[peak_idx]), 3),
            "peak_time_s": round(float(bin_centers[peak_idx]), 3),
            "n_bins_above_p95": int(np.sum(curve > res.null_p95[model_idx])),
        }
    return summary


def run(pair_id: str, player: config.PlayerId, *, force: bool = False) -> dict[str, Any]:
    """Run time-resolved 9x9 Joint-Action RSA for one player."""
    valid_player = config.validate_player(player)
    p_dir = config.get_player_deriv_dir(pair_id, valid_player)
    rsa_npz_path = p_dir / f"{pair_id}_{valid_player}_rsa_results.npz"
    qc_path = p_dir / "04_rsa_qc.json"

    if not force and rsa_npz_path.exists() and qc_path.exists():
        logger.info("[Skip] Step 04 already cached for %s/%s.", pair_id, valid_player)
        return load_json(qc_path)

    p_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running Extended RSA (mne-rsa) for %s / %s ...", pair_id, valid_player)
    X_binned, bin_centers, meta_df = load_data(pair_id, valid_player)

    curr_states = meta_df["joint_state"].to_numpy()
    prev_states = meta_df["prev_joint_state"].to_numpy()
    not_block_start = ~meta_df["is_block_start"].to_numpy()

    curr_mask = curr_states != "invalid"
    prev_mask = (prev_states != "invalid") & not_block_start

    rsa_curr = run_time_resolved_rsa(X_binned, curr_states, curr_mask)
    rsa_prev = run_time_resolved_rsa(X_binned, prev_states, prev_mask)
    figs = plot_rsa_results(pair_id, valid_player, bin_centers, rsa_curr, rsa_prev)

    np.savez_compressed(
        rsa_npz_path,
        bin_centers=bin_centers,
        states=rsa_curr.states,
        model_names=rsa_curr.model_names,
        curr_rsa_scores=rsa_curr.rsa_scores,
        curr_null_p95=rsa_curr.null_p95,
        curr_neural_rdms=rsa_curr.neural_rdms,
        prev_rsa_scores=rsa_prev.rsa_scores,
        prev_null_p95=rsa_prev.null_p95,
        prev_neural_rdms=rsa_prev.neural_rdms,
    )

    qc: dict[str, Any] = {
        "pair_id": pair_id,
        "player": valid_player,
        "library": "mne-rsa",
        "n_folds": config.RSA_N_FOLDS,
        "data_metric": config.RSA_DATA_METRIC,
        "compare_metric": config.RSA_COMPARE_METRIC,
        "current_trial_summary": _summarize_rsa(rsa_curr, bin_centers),
        "previous_trial_summary": _summarize_rsa(rsa_prev, bin_centers),
        "figures": figs,
    }
    save_json(qc, qc_path)
    logger.info(
        "Step 04 complete for %s/%s. Current-trial peaks: %s",
        pair_id,
        valid_player,
        qc["current_trial_summary"],
    )
    return qc


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Step 04: Extended 9x9 Joint-Action RSA via mne-rsa."
    )
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=config.PLAYERS)
    parser.add_argument("--force", action="store_true", help="Recompute even if cached")
    args = parser.parse_args()
    run(args.pair, args.player, force=args.force)


if __name__ == "__main__":
    main()
