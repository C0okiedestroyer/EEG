"""Decode the four move labels independently for each player."""

import matplotlib.pyplot as plt
import mne
import numpy as np

import config
from pipeline import features, lda, preprocess, split
from pipeline.utils import (
    ORIGINAL_WINDOWS,
    PHASE_LABELS,
    add_phase_shading,
    archive_reason,
    build_trial_metadata,
    cache_reason,
    load_events,
    load_json,
    run_step_isolated,
    save_json,
    save_npz,
    style_time_axis,
    summarize_match,
    window_settings,
)

DECODING_PANELS = (
    ("own_resp", "Own move"),
    ("opp_resp", "Opponent move"),
    ("own_prev_resp", "Previous own move"),
    ("opp_prev_resp", "Previous opponent move"),
)


def decode_target(x, labels, block_ids=None):
    """A zero means no response, or no previous move at the start of a block."""
    valid = labels > 0
    x, y = x[valid], labels[valid]
    if config.AUTHOR_MODE:
        return lda.paper_accuracy(x, y), None

    folds = lda.stratified_folds(y)
    curve = lda.evaluate(x, y, folds, config.DECODE_SUB_BINS)
    blocked = lda.evaluate(x, y, block_ids[valid], config.DECODE_SUB_BINS)
    return curve, blocked


def plot_moves(curves, title, blocked=False, example=None):
    """Plot saved scores for the chosen folds. Circle the notebook's worked example."""
    times = config.get_bin_centers()
    suffix = "_blocked" if blocked else "_mean"
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, sharey=True)
    for ax, (key, label) in zip(axes.flat, DECODING_PANELS):
        curve = curves[key + suffix]
        style_time_axis(ax, label, 100 / 3)
        ax.plot(times, curve, "o-", color="#006e6a", ms=3, lw=1.8)
        if example and example[0] == key:
            b = example[1]
            ax.scatter(times[b], curve[b], s=120, facecolor="none", edgecolor="#92512b", lw=2)
    folds = "Held-out blocks" if blocked else "Shuffled trials"
    fig.suptitle(f"{title} · {folds} · 33.33% chance")
    fig.supylabel("Accuracy (%)", fontsize=11)
    fig.text(0.5, 0.025, PHASE_LABELS, ha="center")
    fig.tight_layout(rect=(0.01, 0.05, 1, 1))
    return fig


def plot_dyad_lda_comparison(
    pair_id, npz_suffix="lda_decoding", out_name=None, title_label="separable LDA decoding"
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

        vals = []
        for key, _ in DECODING_PANELS:
            vals.extend([d1[f"{key}_mean"], d2[f"{key}_mean"]])
            if f"{key}_p05" in d1 and f"{key}_p05" in d2 and f"{key}_p95" in d1 and f"{key}_p95" in d2:
                p05 = 0.5 * (d1[f"{key}_p05"] + d2[f"{key}_p05"])
                p95 = 0.5 * (d1[f"{key}_p95"] + d2[f"{key}_p95"])
                if np.any(np.isfinite(p05)):
                    vals.append(p05[np.isfinite(p05)])
                if np.any(np.isfinite(p95)):
                    vals.append(p95[np.isfinite(p95)])
        all_vals = np.concatenate([np.ravel(v) for v in vals])
        finite_vals = all_vals[np.isfinite(all_vals)]
        y_lo = min(22.0, float(np.min(finite_vals)) - 2.0) if finite_vals.size else 22.0
        y_hi = max(52.0, float(np.max(finite_vals)) + 4.0) if finite_vals.size else 52.0
        label_y = y_hi - 0.08 * (y_hi - y_lo)

        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
            add_phase_shading(ax, label_y=label_y)
            ax.axhline(100.0 / 3.0, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
            if f"{key}_p05" in d1 and f"{key}_p05" in d2 and f"{key}_p95" in d1 and f"{key}_p95" in d2:
                p05 = 0.5 * (d1[f"{key}_p05"] + d2[f"{key}_p05"])
                p95 = 0.5 * (d1[f"{key}_p95"] + d2[f"{key}_p95"])
                if np.any(np.isfinite(p95)):
                    ax.fill_between(
                        bin_centers, p05, p95, color="gray", alpha=0.18,
                        label="Mean 5 to 95% null (uncorrected)",
                    )
            ax.plot(bin_centers, d1[f"{key}_mean"], "o-", color="#1f77b4", lw=2.0, ms=4.5, label=p1_lbl)
            ax.plot(bin_centers, d2[f"{key}_mean"], "s-", color="#2ca02c", lw=2.0, ms=4.5, label=p2_lbl)
            ax.set_title(title)
            ax.set_ylim(y_lo, y_hi)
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


def decode_moves(x, meta, blocks):
    """Use the same folds and test draws for scalp EEG and muscle components."""
    times = config.get_bin_centers()
    curves, peaks = {}, {}
    for key, _ in DECODING_PANELS:
        curve, blocked = decode_target(x, meta[key].to_numpy(), blocks)
        curves[key + "_mean"] = curve.astype(np.float32)
        if blocked is not None:
            curves[key + "_blocked"] = blocked.astype(np.float32)
        peaks[key] = dict(
            peak_pct=round(float(curve.max()), 2),
            peak_time_s=float(times[curve.argmax()]),
        )
    return curves, peaks


def save_moves(curves, folder, stem, muscle=False):
    prefix = "muscle_" if muscle else ""
    fig = plot_moves(curves, f"{stem} · {'Muscle components' if muscle else 'Scalp EEG'}")
    fig.savefig(folder / "figures" / f"03_{prefix}lda_decoding.png")
    plt.close(fig)
    save_npz(folder / f"{stem}_{prefix}lda_decoding.npz", bin_centers=config.get_bin_centers(), **curves)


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


def settings(author_mode=None):
    if author_mode is None:
        author_mode = config.AUTHOR_MODE
    common = dict(
        n_cv_folds=config.N_CV_FOLDS,
        trials_per_pseudotrial=config.TRIALS_PER_PSEUDOTRIAL,
        seed=config.RANDOM_SEED,
        **window_settings(),
    )
    if author_mode:
        return dict(
            common,
            author_mode=True,
            decoder="paper_lda",
            sub_bins=1,
            spatial_ridge=0.01,
            train_pseudotrials_per_class_fold=config.PAPER_DRAWS,
            test_pseudotrials_per_class_fold=config.PAPER_DRAWS,
        )
    return dict(
        common,
        decoder=lda.METHOD,
        blocks_per_fold=2,
        test_pseudotrials_per_class_fold=config.N_TEST_PSEUDOTRIALS,
        filter_hz=[config.FILTER_L_FREQ, config.FILTER_H_FREQ],
        sub_bins=config.DECODE_SUB_BINS,
        reject_uv=config.DECODE_REJECT_UV,
        spatial_ridge=config.LDA_SPATIAL_RIDGE,
        temporal_ridge_by_phase=list(config.LDA_TEMPORAL_RIDGE),
        muscle_min_probability=config.ICLABEL_MUSCLE_PROB,
        muscle_matched_trials=True,
    )


def input_issue(pair, player, paper):
    if paper:
        reason = split.cache_issue(pair, player)
        return f"Run Split. {reason}" if reason else None
    action, reason = preprocess.check_ica(pair, player)
    if action != "skip":
        return f"Check ICA ({action}). {reason}"
    return None


def cache_issue(pair, player, *, author_mode=None):
    paper = config.AUTHOR_MODE if author_mode is None else author_mode
    folder = config.get_player_deriv_dir(pair, player, author_mode=paper)
    stem = f"{pair}_{player}"
    qc = folder / "03_decode_qc.json"
    issue = input_issue(pair, player, paper)
    if issue:
        return issue
    issue = features.feature_issue(pair, player, paper)
    if issue:
        return f"Run LDA to rebuild features. {issue}"

    scores = [folder / f"{stem}_lda_decoding.npz"]
    expected = settings(paper)
    original = dict(ORIGINAL_WINDOWS, blocks_per_fold=2)
    issue = cache_reason([], [qc], qc=qc, settings=expected, legacy=original)
    if issue:
        return f"Run LDA. {issue}"
    if not paper and load_json(qc).get("n_muscle_ics"):
        scores.append(folder / f"{stem}_muscle_lda_decoding.npz")
    suffixes = ("_mean",) if paper else ("_mean", "_blocked")
    keys = [key + suffix for key, _ in DECODING_PANELS for suffix in suffixes]
    feature = features.feature_file(pair, player, paper)
    with np.load(feature) as data:
        # Copying the original means did not change when they were calculated.
        created = int(data.get("copied_ns", feature.stat().st_mtime_ns))
    for path in scores:
        issue = archive_reason(path, ["bin_centers", *keys]) or cache_reason([path], [qc])
        if issue:
            return f"Run LDA. {issue}"
        if created > path.stat().st_mtime_ns:
            return "Run LDA. Newer features available"
    return None


def is_cached(pair, player, *, author_mode=None):
    return cache_issue(pair, player, author_mode=author_mode) is None


def run(pair_id, player, force=False):
    folder = config.get_player_deriv_dir(pair_id, player, create=True)
    qc_path = folder / "03_decode_qc.json"
    if not force and is_cached(pair_id, player):
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(qc_path)

    print(f"[decode] Running {pair_id}/{player} ...")
    stem = f"{pair_id}_{player}"
    issue = input_issue(pair_id, player, config.AUTHOR_MODE)
    if issue:
        raise ValueError(issue)
    events = load_events(pair_id)
    meta = build_trial_metadata(events, player)
    components = []
    blocks = None
    with mne.use_log_level("WARNING"):
        if config.AUTHOR_MODE:
            scalp, rows, phases = features.paper_data(pair_id, player, events)
        else:
            data, phases = features.team_data(pair_id, player, events)
            scalp, rows = data["scalp"], data["rows"]
            components = data["components"].tolist()
            blocks = meta.block_fold.to_numpy()[rows]
        if phases is not None:
            plot_erps_and_topomaps(pair_id, player, phases)

    meta = meta.iloc[rows]
    (folder / "figures").mkdir(exist_ok=True)
    curves, scalp_peaks = decode_moves(scalp, meta, blocks)
    save_moves(curves, folder, stem)
    muscle_peaks = {}
    if components:
        curves, muscle_peaks = decode_moves(data["muscle"], meta, blocks)
        save_moves(curves, folder, stem, muscle=True)
    elif not config.AUTHOR_MODE:
        (folder / f"{stem}_muscle_lda_decoding.npz").unlink(missing_ok=True)
        (folder / "figures" / "03_muscle_lda_decoding.png").unlink(missing_ok=True)

    qc = dict(
        settings(),
        pair_id=pair_id,
        player=player,
        n_epochs_total=len(rows),
        n_epochs_rejected=len(events) - len(rows),
        peak_accuracy_pct=scalp_peaks,
        muscle_ics=components,
        n_muscle_ics=len(components),
        muscle_peak_accuracy_pct=muscle_peaks,
    )
    if not config.AUTHOR_MODE:
        qc["muscle_selection"] = features.muscle_selection(pair_id, player)
    save_json(qc, qc_path)
    print(f"[decode] Done {pair_id}/{player} (muscle ICs: {len(components)}).")
    return qc


def run_isolated(pair_id, player, force=False):
    if not force and is_cached(pair_id, player):
        print(f"[decode] Skipping {pair_id}/{player} (cached).")
        return load_json(config.get_player_deriv_dir(pair_id, player) / "03_decode_qc.json")
    run_step_isolated("decode", pair_id, player, force=force)
    return load_json(config.get_player_deriv_dir(pair_id, player) / "03_decode_qc.json")
