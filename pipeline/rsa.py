from itertools import combinations

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

import config
from pipeline import preprocess
from pipeline.features import bin_all_phases, create_trial_epochs, split_phases
from pipeline.utils import (
    ORIGINAL_WINDOWS,
    PHASE_LABELS,
    archive_reason,
    cache_reason,
    load_events,
    load_json,
    run_step_isolated,
    save_json,
    save_npz,
    style_time_axis,
    window_settings,
)

WIN_PAIRS = {("R", "S"), ("P", "R"), ("S", "P")}


def _hamming_rdm(values):
    """Build a condensed pairwise Hamming distance vector (0 if equal, 1 if different)."""
    return np.array([a != b for a, b in combinations(values, 2)], dtype=float)


def build_model_rdms(states):
    """Build theoretical Hamming RDMs for Own Move, Opponent Move, and Game Outcome."""
    pairs = [tuple(s.split("-")) for s in states]
    own = [o for o, _ in pairs]
    opp = [p for _, p in pairs]
    outcome = ["Draw" if o == p else ("Win" if (o, p) in WIN_PAIRS else "Loss") for o, p in pairs]
    return {
        "Own Move": _hamming_rdm(own),
        "Opponent Move": _hamming_rdm(opp),
        "Game Outcome": _hamming_rdm(outcome),
    }


def run_time_resolved_rsa(X_binned, state_labels):
    """Compute cross-validated neural RDMs, Spearman model correlations, and a Mantel null per bin."""
    import mne_rsa

    valid = state_labels != "invalid"
    X = X_binned[valid]
    labels = state_labels[valid]
    sorted_states = sorted(s for s in set(labels) if np.sum(labels == s) >= config.RSA_N_FOLDS)
    if len(sorted_states) < 6:
        raise ValueError(f"Too few joint states with >= {config.RSA_N_FOLDS} trials: {sorted_states}")

    keep = np.isin(labels, sorted_states)
    X = X[keep]
    labels = labels[keep]

    models = build_model_rdms(sorted_states)
    model_names = list(models)
    model_list = list(models.values())

    n_bins = X.shape[2]
    n_pairs = len(sorted_states) * (len(sorted_states) - 1) // 2
    neural_rdms = np.empty((n_bins, n_pairs), dtype=float)
    rsa_scores = np.empty((len(model_names), n_bins), dtype=float)

    cv = StratifiedKFold(n_splits=config.RSA_N_FOLDS, shuffle=False)
    labels_list = labels.tolist()

    for b in range(n_bins):
        rdm_gen = mne_rsa.rdm_array(
            X[:, :, b], patches=None, dist_metric=config.RSA_DATA_METRIC, labels=labels_list, n_folds=cv,
        )
        neural_rdms[b] = np.asarray(next(rdm_gen), dtype=float)
        for m_idx, model_rdm in enumerate(model_list):
            rsa_scores[m_idx, b] = spearmanr(neural_rdms[b], model_rdm).statistic

    rng = np.random.default_rng(config.RANDOM_SEED)
    null_dist = np.zeros((len(model_names), config.RSA_N_PERMUTATIONS, n_bins), dtype=float)
    for m_idx, model_rdm in enumerate(model_list):
        model_sq = squareform(model_rdm)
        for p_idx in range(config.RSA_N_PERMUTATIONS):
            perm = rng.permutation(len(sorted_states))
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


def plot_rdm_grid(states, neural_rdms, title, out_path, neural_prefix="Neural RDM"):
    """Plot a 2x3 grid of theoretical model RDMs and phase-averaged empirical neural RDMs."""
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))

    def draw_rdm(ax, rdm_vec, panel_title, cmap, vmin=None, vmax=None, cbar_label=""):
        im = ax.imshow(squareform(rdm_vec), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(panel_title)
        ax.set_xticks(range(len(states)))
        ax.set_yticks(range(len(states)))
        ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(states, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)

    for ax, (name, rdm) in zip(axes[0], build_model_rdms(states).items()):
        draw_rdm(ax, rdm, f"Model RDM ({name})", cmap="viridis", vmin=0, vmax=1)

    for ax, (name, window) in zip(axes[1], config.phase_bins().items()):
        start, end = config.PHASES[name]
        title_phase = f"{neural_prefix} {name} ({start} to {end} s)"
        draw_rdm(ax, neural_rdms[window].mean(axis=0), title_phase, cmap="magma", cbar_label="Corr. dist")

    fig.suptitle(title, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_rsa_results(pair_id, player, bin_centers, rsa_curr, rsa_prev):
    """Save time-resolved RSA curves and model and neural RDMs."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    colors = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}
    for ax, (res, label) in zip(axes, ((rsa_curr, "Current"), (rsa_prev, "Previous"))):
        n = len(res["states"])
        title = f"{label} trial {n}×{n} RSA (n={res['n_trials_used']})"
        style_time_axis(ax, title, 0)
        for idx, name in enumerate(res["model_names"]):
            curve = res["rsa_scores"][idx]
            ax.plot(bin_centers, curve, "o-", lw=2.0, ms=4.5, color=colors[name], label=name)
            sig = curve > res["null_p95"][idx]
            if np.any(sig):
                ax.scatter(bin_centers[sig], curve[sig], color=colors[name], edgecolor="black", s=65, zorder=5)

    axes[0].set_ylabel("RSA correlation (Spearman rho)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        f"{pair_id} {player} time-resolved RSA ({config.FILTER_L_FREQ} to {config.FILTER_H_FREQ:g} Hz, black rings above 95% null)",
        fontsize=12,
        y=0.99,
    )
    fig.text(0.5, 0.025, PHASE_LABELS, ha="center")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.88))
    fig.savefig(fig_dir / "04_rsa_timecourse.png", dpi=150)
    plt.close(fig)

    plot_rdm_grid(
        list(rsa_curr["states"]),
        rsa_curr["neural_rdms"],
        f"{pair_id} {player} model and neural RDMs ({len(rsa_curr['states'])} states)",
        fig_dir / "04_rsa_rdms.png",
    )


def _summarize_rsa(res, bin_centers):
    """Extract peak Spearman rho, peak time, and significant bin counts per model."""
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


def settings():
    return dict(
        window_settings(),
        filter_hz=[config.FILTER_L_FREQ, config.FILTER_H_FREQ],
        n_folds=config.RSA_N_FOLDS,
        data_metric=config.RSA_DATA_METRIC,
        n_permutations=config.RSA_N_PERMUTATIONS,
        seed=config.RANDOM_SEED,
        compare_metric="spearman",
        labels="valid_joint_states",
    )


def cache_issue(pair, player):
    folder = config.get_split_player_dir(pair, player)
    clean = folder / f"{pair}_{player}_clean_raw.fif"
    results = folder / f"{pair}_{player}_rsa_results.npz"
    qc = folder / "04_rsa_qc.json"
    action, reason = preprocess.check_ica(pair, player)
    if action != "skip":
        return f"Check ICA ({action}). {reason}"
    original = dict(ORIGINAL_WINDOWS, n_permutations=200, seed=42, labels="valid_joint_states")
    keys = ["bin_centers", "states", "prev_states", "model_names"]
    keys += [prefix + key for prefix in ("curr_", "prev_") for key in ("rsa_scores", "null_p95", "neural_rdms")]
    return (
        cache_reason(
            [clean, config.get_pair_paths(pair)["events_tsv"]],
            [results, qc],
            qc=qc,
            settings=settings(),
            legacy=original,
        )
        or cache_reason([results], [qc])
        or archive_reason(results, keys)
    )


def is_cached(pair_id, player):
    return cache_issue(pair_id, player) is None


def run(pair_id, player, force=False):
    """Run time-resolved joint-action RSA for one player."""
    if config.AUTHOR_MODE:
        return {}
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    clean_fif = p_dir / f"{pair_id}_{player}_clean_raw.fif"
    rsa_npz = p_dir / f"{pair_id}_{player}_rsa_results.npz"
    qc_path = p_dir / "04_rsa_qc.json"

    if not force and is_cached(pair_id, player):
        print(f"[rsa] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    action, reason = preprocess.check_ica(pair_id, player)
    if action != "skip":
        raise ValueError(f"Check ICA ({action}). {reason}")
    print(f"[rsa] Running {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(clean_fif, preload=True, verbose=False)
        raw.filter(config.FILTER_L_FREQ, config.FILTER_H_FREQ, fir_design="firwin", verbose=False)
        phase_epochs = split_phases(create_trial_epochs(raw, load_events(pair_id), player))
        X_binned = bin_all_phases(phase_epochs).astype(float)
        meta_df = phase_epochs["decision"].metadata.reset_index(drop=True)
    bin_centers = config.get_bin_centers()

    rsa_curr = run_time_resolved_rsa(X_binned, meta_df["joint_state"].to_numpy())
    rsa_prev = run_time_resolved_rsa(X_binned, meta_df["prev_joint_state"].to_numpy())
    plot_rsa_results(pair_id, player, bin_centers, rsa_curr, rsa_prev)

    save_npz(
        rsa_npz,
        bin_centers=bin_centers,
        states=rsa_curr["states"],
        prev_states=rsa_prev["states"],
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
        **settings(),
        "current_trial_summary": _summarize_rsa(rsa_curr, bin_centers),
        "previous_trial_summary": _summarize_rsa(rsa_prev, bin_centers),
    }
    save_json(qc, qc_path)
    print(f"[rsa] Done {pair_id}/{player}.")
    return qc


def run_isolated(pair_id, player, force=False):
    """Run RSA in a fresh subprocess unless cached outputs already exist."""
    if config.AUTHOR_MODE:
        return {}
    p_dir = config.get_player_deriv_dir(pair_id, player)
    qc_path = p_dir / "04_rsa_qc.json"
    if not force and is_cached(pair_id, player):
        print(f"[rsa] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)
    run_step_isolated("rsa", pair_id, player, force=bool(force))
    return load_json(qc_path)
