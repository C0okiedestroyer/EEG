import matplotlib.pyplot as plt
import mne_rsa
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

import config
from pipeline.utils import add_phase_shading, load_json, save_json

JOINT_STATES = ("R-R", "R-P", "R-S", "P-R", "P-P", "P-S", "S-R", "S-P", "S-S")
OUTCOME_MAP = {
    "R-R": "Draw", "P-P": "Draw", "S-S": "Draw",
    "R-S": "Win",  "P-R": "Win",  "S-P": "Win",
    "R-P": "Loss", "P-S": "Loss", "S-R": "Loss",
}
MOVE_CODE = {"R": 0, "P": 1, "S": 2}
OUTCOME_CODE = {"Draw": 0, "Win": 1, "Loss": 2}


def build_model_rdms(states):
    own = np.array([MOVE_CODE[s.split("-")[0]] for s in states])[:, None]
    opp = np.array([MOVE_CODE[s.split("-")[1]] for s in states])[:, None]
    out = np.array([OUTCOME_CODE[OUTCOME_MAP[s]] for s in states])[:, None]
    return {
        "Own Move": mne_rsa.compute_rdm(own, metric="hamming"),
        "Opponent Move": mne_rsa.compute_rdm(opp, metric="hamming"),
        "Game Outcome": mne_rsa.compute_rdm(out, metric="hamming"),
    }


def run_time_resolved_rsa(X_binned, state_labels, valid_mask):
    X = X_binned[valid_mask]
    labels = state_labels[valid_mask]
    present = [s for s in JOINT_STATES if np.sum(labels == s) >= config.RSA_N_FOLDS]
    if len(present) < 6:
        raise ValueError(f"Too few joint states with >= {config.RSA_N_FOLDS} trials: {present}")

    keep = np.isin(labels, present)
    X = X[keep]
    labels = labels[keep]

    # mne_rsa orders conditions alphabetically.
    sorted_states = sorted(present)
    models = build_model_rdms(sorted_states)
    model_names = list(models.keys())
    model_list = [models[k] for k in model_names]

    n_bins = X.shape[2]
    n_pairs = len(sorted_states) * (len(sorted_states) - 1) // 2
    neural_rdms = np.empty((n_bins, n_pairs), dtype=float)
    rsa_scores = np.empty((len(model_names), n_bins), dtype=float)

    cv = StratifiedKFold(n_splits=config.RSA_N_FOLDS, shuffle=False)
    labels_list = labels.tolist()

    for b in range(n_bins):
        xb = X[:, :, b]
        rdm_bin = mne_rsa.rdm_array(
            xb, patches=None, dist_metric=config.RSA_DATA_METRIC, labels=labels_list, n_folds=cv,
        )
        if hasattr(rdm_bin, "__next__"):
            rdm_bin = next(rdm_bin)
        neural_rdms[b] = np.asarray(rdm_bin, dtype=float)

        scores_bin = mne_rsa.rsa_array(
            xb, rdm_model=model_list, patches=None,
            data_rdm_metric=config.RSA_DATA_METRIC, rsa_metric="spearman",
            labels_X=labels_list, labels_rdm_model=sorted_states, n_folds=cv,
        )
        rsa_scores[:, b] = np.asarray(scores_bin, dtype=float).ravel()

    rng = np.random.default_rng(config.RANDOM_SEED)
    n_states = len(sorted_states)
    null_dist = np.zeros((len(model_names), config.RSA_N_PERMUTATIONS, n_bins), dtype=float)
    for m_idx, model_rdm in enumerate(model_list):
        model_sq = squareform(model_rdm)
        for p_idx in range(config.RSA_N_PERMUTATIONS):
            perm = rng.permutation(n_states)
            perm_rdm = squareform(model_sq[np.ix_(perm, perm)], checks=False)
            for b in range(n_bins):
                null_dist[m_idx, p_idx, b] = spearmanr(neural_rdms[b], perm_rdm).statistic

    return {
        "states": np.array(sorted_states),
        "model_names": np.array(model_names),
        "neural_rdms": neural_rdms.astype(np.float32),
        "rsa_scores": rsa_scores.astype(np.float32),
        "null_p95": np.nanpercentile(null_dist, 95, axis=1).astype(np.float32),
        "n_trials_used": int(len(labels)),
    }


def plot_rsa_results(pair_id, player, bin_centers, rsa_curr, rsa_prev):
    fig_dir = config.get_fig_dir(pair_id, player, create=True)
    saved = {}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    colors = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}
    panels = (
        (rsa_curr, f"Current trial 9x9 RSA (n={rsa_curr['n_trials_used']})"),
        (rsa_prev, f"Previous trial 9x9 RSA (n={rsa_prev['n_trials_used']})"),
    )
    for ax, (res, title) in zip(axes, panels):
        add_phase_shading(ax)
        ax.axhline(0.0, color="black", ls=":", lw=1.0)
        for idx, name in enumerate(res["model_names"]):
            curve = res["rsa_scores"][idx]
            ax.plot(bin_centers, curve, "o-", lw=2.0, ms=4.5, color=colors[name], label=name)
            sig = curve > res["null_p95"][idx]
            if np.any(sig):
                ax.scatter(bin_centers[sig], curve[sig], color=colors[name], edgecolor="black", s=65, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("Time in trial (s)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5)

    axes[0].set_ylabel("RSA correlation (Spearman rho)")
    fig.suptitle(f"{pair_id} {player} time-resolved 9x9 joint-action RSA", fontsize=12.5)
    fig.tight_layout()
    tc_path = fig_dir / "04_rsa_timecourse.png"
    fig.savefig(tc_path, dpi=150)
    plt.close(fig)
    saved["rsa_timecourse"] = str(tc_path)

    states = list(rsa_curr["states"])
    model_rdms = build_model_rdms(states)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))

    for ax, (name, rdm) in zip(axes[0], model_rdms.items()):
        im = ax.imshow(squareform(rdm), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"Model RDM ({name})")
        ax.set_xticks(range(len(states)))
        ax.set_yticks(range(len(states)))
        ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(states, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    dec_end = config.N_BINS_DECISION
    res_end = dec_end + config.N_BINS_RESPONSE
    phase_slices = (
        ("Neural RDM Decision (0 to 2 s)", slice(0, dec_end)),
        ("Neural RDM Response (2 to 4 s)", slice(dec_end, res_end)),
        ("Neural RDM Feedback (4 to 5 s)", slice(res_end, config.N_TOTAL_BINS)),
    )
    for ax, (title, sl) in zip(axes[1], phase_slices):
        im = ax.imshow(squareform(rsa_curr["neural_rdms"][sl].mean(axis=0)), cmap="magma")
        ax.set_title(title)
        ax.set_xticks(range(len(states)))
        ax.set_yticks(range(len(states)))
        ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(states, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Corr. dist")

    fig.suptitle(f"{pair_id} {player} theoretical vs. empirical 9x9 RDMs", fontsize=12.5)
    fig.tight_layout()
    rdm_path = fig_dir / "04_rsa_rdms.png"
    fig.savefig(rdm_path, dpi=150)
    plt.close(fig)
    saved["rsa_rdms"] = str(rdm_path)
    return saved


def _summarize_rsa(res, bin_centers):
    out = {}
    for idx, name in enumerate(res["model_names"]):
        curve = res["rsa_scores"][idx]
        peak_idx = int(np.argmax(curve))
        out[str(name)] = {
            "peak_rho": round(float(curve[peak_idx]), 3),
            "peak_time_s": round(float(bin_centers[peak_idx]), 3),
            "n_bins_above_p95": int(np.sum(curve > res["null_p95"][idx])),
        }
    return out


def run(pair_id, player, force=False):
    """Run time-resolved 9x9 joint-action RSA for one player."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    rsa_npz = p_dir / f"{pair_id}_{player}_rsa_results.npz"
    qc_path = p_dir / "04_rsa_qc.json"

    if not force and rsa_npz.exists() and qc_path.exists():
        print(f"[rsa] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    print(f"[rsa] Running {pair_id}/{player} ...")
    with np.load(p_dir / f"{pair_id}_{player}_binned.npz") as npz:
        X_binned = npz["X_binned"].astype(float)
        bin_centers = npz["bin_centers"].astype(float)
    meta_df = pd.read_csv(p_dir / f"{pair_id}_{player}_trial_metadata.csv")

    curr_states = meta_df["joint_state"].to_numpy()
    prev_states = meta_df["prev_joint_state"].to_numpy()
    not_block_start = ~meta_df["is_block_start"].to_numpy()

    rsa_curr = run_time_resolved_rsa(X_binned, curr_states, curr_states != "invalid")
    rsa_prev = run_time_resolved_rsa(X_binned, prev_states, (prev_states != "invalid") & not_block_start)
    figs = plot_rsa_results(pair_id, player, bin_centers, rsa_curr, rsa_prev)

    np.savez_compressed(
        rsa_npz,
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

    qc = {
        "pair_id": pair_id,
        "player": player,
        "library": "mne-rsa",
        "n_folds": config.RSA_N_FOLDS,
        "data_metric": config.RSA_DATA_METRIC,
        "compare_metric": "spearman",
        "current_trial_summary": _summarize_rsa(rsa_curr, bin_centers),
        "previous_trial_summary": _summarize_rsa(rsa_prev, bin_centers),
        "figures": figs,
    }
    save_json(qc, qc_path)
    print(f"[rsa] Done {pair_id}/{player}.")
    return qc
