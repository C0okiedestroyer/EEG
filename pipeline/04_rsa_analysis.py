"""Step 04 (Extended Analysis): Time-Resolved Representational Similarity Analysis (mne-rsa).

Addresses Prof. Ehinger's Milestone 2 feedback:
"RSA is not really a decoder, but you can use it to compare different activity patterns.
Maybe as an extended analysis?"

Methodological design for Rock-Paper-Scissors:
- Moerel et al. (2025) note that 3 moves alone only yield a 3x3 RDM (3 unique pairs).
- To perform rich, statistically meaningful RSA, we represent each trial by its
  9 Joint-Action Game States: (Own Move, Opponent Move) in {R, P, S} x {R, P, S}
  -> 9x9 neural RDM (36 unique condition pairs) at each 250 ms bin, computed with
  5-fold cross-validation via the official `mne-rsa` library.
- We test 3 complementary theoretical Model RDMs simultaneously on the same 9x9
  neural representational geometry:
    1. Own Move Model RDM      (same vs. different own move)
    2. Opponent Move Model RDM (same vs. different opponent move)
    3. Game Outcome Model RDM  (same vs. different outcome: Win / Loss / Draw)
- Repeated for both Current-Trial and Previous-Trial joint game states.

Usage:
    python pipeline/04_rsa_analysis.py --pair sub-01 --player player1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne_rsa
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.utils import save_json

# Canonical 9 joint-action states: "Own-Opponent"
JOINT_STATES = [
    "R-R", "R-P", "R-S",
    "P-R", "P-P", "P-S",
    "S-R", "S-P", "S-S",
]

OUTCOME_MAP = {
    "R-R": "Draw", "P-P": "Draw", "S-S": "Draw",
    "R-S": "Win",  "P-R": "Win",  "S-P": "Win",
    "R-P": "Loss", "P-S": "Loss", "S-R": "Loss",
}


def load_data(pair_id: str, player: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load 250 ms binned epochs and trial metadata saved by Step 03."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    binned_path = p_dir / f"{pair_id}_{player}_binned.npz"
    meta_path = p_dir / f"{pair_id}_{player}_trial_metadata.csv"
    if not binned_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Run Step 03 first; missing {binned_path} or {meta_path}")

    npz = np.load(binned_path)
    X_binned = npz["X_binned"].astype(np.float64)
    bin_centers = npz["bin_centers"].astype(np.float64)
    meta_df = pd.read_csv(meta_path)
    return X_binned, bin_centers, meta_df


def build_joint_state_model_rdms(states: list[str]) -> dict[str, np.ndarray]:
    """Build 9x9 condensed categorical model RDMs (0=same, 1=different) using mne_rsa.compute_rdm."""
    own_codes = np.array([{"R": 0, "P": 1, "S": 2}[s.split("-")[0]] for s in states])[:, None]
    opp_codes = np.array([{"R": 0, "P": 1, "S": 2}[s.split("-")[1]] for s in states])[:, None]
    out_codes = np.array([{"Draw": 0, "Win": 1, "Loss": 2}[OUTCOME_MAP[s]] for s in states])[:, None]

    return {
        "Own Move": mne_rsa.compute_rdm(own_codes, metric="hamming"),
        "Opponent Move": mne_rsa.compute_rdm(opp_codes, metric="hamming"),
        "Game Outcome": mne_rsa.compute_rdm(out_codes, metric="hamming"),
    }


def run_time_resolved_rsa(
    X_binned: np.ndarray,
    state_labels: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute cross-validated 9x9 neural RDMs and Spearman RSA across all 20 bins via mne-rsa."""
    X = X_binned[valid_mask]
    labels = state_labels[valid_mask]
    present_states = [s for s in JOINT_STATES if np.sum(labels == s) >= config.RSA_N_FOLDS]
    if len(present_states) < 6:
        raise ValueError(f"Too few joint states with >= {config.RSA_N_FOLDS} trials: {present_states}")

    keep = np.isin(labels, present_states)
    X = X[keep]
    labels = labels[keep]

    # Rebuild model RDMs aligned to sorted(present_states) (exact order returned by mne_rsa)
    sorted_states = sorted(present_states)
    aligned_models = build_joint_state_model_rdms(sorted_states)
    model_names = list(aligned_models.keys())
    model_list = [aligned_models[k] for k in model_names]

    n_bins = X.shape[2]
    n_pairs = len(sorted_states) * (len(sorted_states) - 1) // 2
    neural_rdms = np.empty((n_bins, n_pairs), dtype=np.float64)
    rsa_scores = np.empty((len(model_names), n_bins), dtype=np.float64)

    cv = StratifiedKFold(n_splits=config.RSA_N_FOLDS, shuffle=False)

    for b in range(n_bins):
        Xb = X[:, :, b]  # (n_trials, 64)
        # 1. Empirical cross-validated neural RDM at bin b via mne_rsa.rdm_array
        rdm_b = mne_rsa.rdm_array(
            Xb,
            patches=None,
            dist_metric=config.RSA_DATA_METRIC,
            labels=labels.tolist(),
            n_folds=cv,
        )
        if hasattr(rdm_b, "__next__"):
            rdm_b = next(rdm_b)
        neural_rdms[b] = np.asarray(rdm_b, dtype=np.float64)

        # 2. Spearman RSA against all 3 theoretical models via mne_rsa.rsa_array
        scores_b = mne_rsa.rsa_array(
            Xb,
            rdm_model=model_list,
            patches=None,
            data_rdm_metric=config.RSA_DATA_METRIC,
            rsa_metric=config.RSA_COMPARE_METRIC,
            labels_X=labels.tolist(),
            labels_rdm_model=sorted_states,
            n_folds=cv,
        )
        rsa_scores[:, b] = np.asarray(scores_b, dtype=np.float64).ravel()

    # Permutation null (shuffle state labels of the 9x9 RDM matrix -> 95th percentile threshold)
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_s = len(sorted_states)
    null_max = np.zeros((len(model_names), config.RSA_N_PERMUTATIONS, n_bins), dtype=np.float64)
    for mi, m_rdm in enumerate(model_list):
        m_sq = squareform(m_rdm)
        for pi in range(config.RSA_N_PERMUTATIONS):
            perm = rng.permutation(n_s)
            m_perm = squareform(m_sq[np.ix_(perm, perm)], checks=False)
            for b in range(n_bins):
                null_max[mi, pi, b] = spearmanr(neural_rdms[b], m_perm).statistic

    null_p95 = np.nanpercentile(null_max, 95, axis=1)

    return {
        "states": np.array(sorted_states),
        "model_names": np.array(model_names),
        "neural_rdms": neural_rdms.astype(np.float32),
        "rsa_scores": rsa_scores.astype(np.float32),
        "null_p95": null_p95.astype(np.float32),
        "n_trials_used": int(len(labels)),
    }


def plot_rsa_results(
    pair_id: str,
    player: str,
    bin_centers: np.ndarray,
    rsa_curr: dict,
    rsa_prev: dict,
    model_rdms: dict[str, np.ndarray],
) -> dict[str, str]:
    """Save (1) time-resolved RSA curves and (2) Model vs. Peak Empirical 9x9 RDMs."""
    fig_dir = config.get_fig_dir(pair_id, player)
    saved: dict[str, str] = {}

    # --- Figure 1: Time-resolved RSA curves (Current Trial vs. Previous Trial) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    colors = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}

    for ax, (res, title) in zip(
        axes,
        [
            (rsa_curr, f"Current-Trial 9x9 RSA (n={rsa_curr['n_trials_used']})"),
            (rsa_prev, f"Previous-Trial 9x9 RSA (n={rsa_prev['n_trials_used']})"),
        ],
    ):
        ax.axvspan(0.0, 2.0, color="#fff3e0", alpha=0.55)
        ax.axvspan(2.0, 4.0, color="#ffebee", alpha=0.55)
        ax.axvspan(4.0, 5.0, color="#f3e5f5", alpha=0.55)
        ax.axvline(2.0, color="gray", ls="--", lw=0.9)
        ax.axvline(4.0, color="gray", ls="--", lw=0.9)
        ax.axhline(0.0, color="black", ls=":", lw=1.0)

        for mi, name in enumerate(res["model_names"]):
            curve = res["rsa_scores"][mi]
            p95 = res["null_p95"][mi]
            ax.plot(bin_centers, curve, "o-", lw=2.0, ms=4.5, color=colors[name], label=name)
            sig = curve > p95
            if np.any(sig):
                ax.scatter(bin_centers[sig], curve[sig], color=colors[name], edgecolor="black", s=65, zorder=5)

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
    plt.close(fig)
    saved["rsa_timecourse"] = str(tc_path)

    # --- Figure 2: Theoretical Model RDMs (top) & Peak Empirical Neural RDMs (bottom) ---
    states = list(rsa_curr["states"])
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))

    # Top row: 3 theoretical model RDMs
    for ax, (mname, mrdm) in zip(axes[0], model_rdms.items()):
        im = ax.imshow(squareform(mrdm), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"Model RDM: {mname}")
        ax.set_xticks(range(len(states)))
        ax.set_yticks(range(len(states)))
        ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(states, fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom row: Empirical 9x9 neural RDMs averaged per phase (Decision, Response, Feedback)
    phase_slices = [
        ("Neural RDM: Decision (0-2 s)", slice(0, 8)),
        ("Neural RDM: Response (2-4 s)", slice(8, 16)),
        ("Neural RDM: Feedback (4-5 s)", slice(16, 20)),
    ]
    for ax, (ptitle, sl) in zip(axes[1], phase_slices):
        avg_rdm = squareform(rsa_curr["neural_rdms"][sl].mean(axis=0))
        im = ax.imshow(avg_rdm, cmap="magma")
        ax.set_title(ptitle)
        ax.set_xticks(range(len(states)))
        ax.set_yticks(range(len(states)))
        ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(states, fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Corr. dist")

    fig.suptitle(f"{pair_id} {player}: Theoretical vs. Empirical 9x9 Joint-Action RDMs", fontsize=12.5)
    fig.tight_layout()
    rdm_path = fig_dir / "04_rsa_rdms.png"
    fig.savefig(rdm_path, dpi=150)
    plt.close(fig)
    saved["rsa_rdms"] = str(rdm_path)

    return saved


def run(pair_id: str, player: str) -> None:
    print(f"[Step 04] Running Extended RSA (mne-rsa) for {pair_id} / {player} ...")
    p_dir = config.get_player_deriv_dir(pair_id, player)
    X_binned, bin_centers, meta_df = load_data(pair_id, player)

    curr_states = meta_df["joint_state"].to_numpy()
    prev_states = meta_df["prev_joint_state"].to_numpy()
    not_block_start = ~meta_df["is_block_start"].to_numpy()

    curr_mask = curr_states != "invalid"
    prev_mask = (prev_states != "invalid") & not_block_start

    base_models = build_joint_state_model_rdms(sorted(JOINT_STATES))
    rsa_curr = run_time_resolved_rsa(X_binned, curr_states, curr_mask)
    rsa_prev = run_time_resolved_rsa(X_binned, prev_states, prev_mask)

    figs = plot_rsa_results(pair_id, player, bin_centers, rsa_curr, rsa_prev, base_models)

    np.savez_compressed(
        p_dir / f"{pair_id}_{player}_rsa_results.npz",
        bin_centers=bin_centers,
        states=rsa_curr["states"],
        model_names=rsa_curr["model_names"],
        curr_rsa_scores=rsa_curr["rsa_scores"],
        curr_null_p95=rsa_curr["null_p95"],
        curr_neural_rdms=rsa_curr["neural_rdms"],
        prev_rsa_scores=rsa_prev["rsa_scores"],
        prev_null_p95=rsa_prev["null_p95"],
        prev_neural_rdms=rsa_prev["neural_rdms"],
    )

    def _summarize(res: dict) -> dict:
        out = {}
        for mi, name in enumerate(res["model_names"]):
            curve = res["rsa_scores"][mi]
            peak_idx = int(np.argmax(curve))
            out[str(name)] = {
                "peak_rho": round(float(curve[peak_idx]), 3),
                "peak_time_s": round(float(bin_centers[peak_idx]), 3),
                "n_bins_above_p95": int(np.sum(curve > res["null_p95"][mi])),
            }
        return out

    qc = {
        "pair_id": pair_id,
        "player": player,
        "library": "mne-rsa",
        "n_folds": config.RSA_N_FOLDS,
        "data_metric": config.RSA_DATA_METRIC,
        "compare_metric": config.RSA_COMPARE_METRIC,
        "current_trial_summary": _summarize(rsa_curr),
        "previous_trial_summary": _summarize(rsa_prev),
        "figures": figs,
    }
    save_json(qc, p_dir / "04_rsa_qc.json")
    print(f"[Step 04] Done for {pair_id}/{player}. Current-trial RSA peaks: {qc['current_trial_summary']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 04: Extended 9x9 Joint-Action RSA via mne-rsa.")
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=["player1", "player2"])
    args = parser.parse_args()
    run(args.pair, args.player)
