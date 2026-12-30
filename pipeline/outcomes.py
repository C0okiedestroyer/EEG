"""Decode the last round from Feedback and the following Decision."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from pipeline import decode, features, group, lda
from pipeline.utils import (
    archive_reason,
    build_trial_metadata,
    cache_reason,
    load_events,
    run_step_isolated,
    save_npz,
)


def previous_outcome(meta):
    """From this player's perspective, 1 = draw, 2 = win and 3 = loss."""
    own, opp = meta.own_prev_resp.to_numpy(), meta.opp_prev_resp.to_numpy()
    return np.where((own > 0) & (opp > 0), 1 + (own - opp) % 3, 0)


def matched_rounds(kept):
    """Positions of Feedback rounds with usable EEG on both sides of the transition."""
    consecutive = np.diff(kept.index) == 1
    same_block = ~kept.is_block_start.to_numpy()[1:]
    decisive = kept.prev_outcome.to_numpy()[1:] > 1
    # Some recorded moves have a missing response time (100 s).
    responded = kept.player1_rt.between(0, 2) & kept.player2_rt.between(0, 2)
    return np.flatnonzero(consecutive & same_block & decisive & responded.to_numpy()[:-1])


def transition_example(pair, player):
    """Recreate the outcome labels from the event log and this player's saved trial IDs."""
    if config.AUTHOR_MODE or not decode.is_cached(pair, player):
        raise ValueError(f"Run Zugvoegel LDA for {pair}/{player} to see individual transitions.")
    meta = build_trial_metadata(load_events(pair), player)
    with np.load(features.path_for(pair, player)) as data:
        kept = meta.assign(prev_outcome=previous_outcome(meta)).iloc[data["rows"]]
    return kept, matched_rounds(kept)


def analyse(data, meta):
    """Fit one LDA per 250 ms. Within a comparison all windows use the same test draws."""
    kept = meta.assign(prev_outcome=previous_outcome(meta)).iloc[data["rows"]]
    blocks = kept.block_fold.to_numpy()
    x = data["scalp"].astype(float)
    means = x.reshape(len(x), x.shape[1], -1, config.DECODE_SUB_BINS).mean(-1)
    phases = config.phase_bins()
    baseline = data["baseline"][:, :, None]
    corrected = means[:, :, phases["Decision"]]
    uncorrected = corrected + baseline
    decision_windows = np.concatenate([baseline, corrected, uncorrected], axis=2)

    def score(windows, y, folds, classes):
        return lda.cross_validate(
            windows[..., None], y, folds, 0.01, np.zeros(windows.shape[2]), classes=classes
        )

    results = {}
    for key in ("own_prev_resp", "opp_prev_resp", "prev_outcome"):
        y = kept[key].to_numpy()
        valid = y > 0
        results[key] = score(decision_windows[valid], y[valid], blocks[valid], (1, 2, 3))

    # A separate two-class test tracks the same win or loss across two screens.
    feedback_rows = matched_rounds(kept)
    decision_rows = feedback_rows + 1
    feedback = means[feedback_rows, :, phases["Feedback"]]
    windows = np.concatenate([feedback, decision_windows[decision_rows]], axis=2)
    y = kept.prev_outcome.to_numpy()[decision_rows]
    curve = score(windows, y, blocks[feedback_rows], (2, 3))
    results["feedback"], results["win_loss"] = np.split(curve, [feedback.shape[2]])
    results["counts"] = np.bincount(y, minlength=4)[2:]
    return results


def path_for(pair, player):
    return config.DERIV_ROOT / "zugvoegel" / "validation" / "outcomes" / f"{pair}_{player}.npz"


def is_cached(pair, player):
    path = path_for(pair, player)
    if config.AUTHOR_MODE or not path.is_file() or not decode.is_cached(pair, player):
        return False
    qc = config.get_player_deriv_dir(pair, player) / "03_decode_qc.json"
    keys = ("own_prev_resp", "opp_prev_resp", "prev_outcome", "feedback", "win_loss", "counts")
    return not (cache_reason([qc], [path]) or archive_reason(path, keys))


def run(pair, player):
    if config.AUTHOR_MODE or not decode.is_cached(pair, player):
        raise ValueError(f"Run Zugvoegel LDA for {pair}/{player} first.")
    meta = build_trial_metadata(load_events(pair), player)
    with np.load(features.path_for(pair, player)) as data:
        results = analyse(data, meta)
    path = path_for(pair, player)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, **results)


def run_isolated(pair, player, force=False):
    """Run outcome carryover analysis in a fresh subprocess unless cached."""
    if config.AUTHOR_MODE:
        return
    if not force and is_cached(pair, player):
        print(f"[outcomes] Skipping {pair}/{player} (cached).")
        return
    run_step_isolated("outcomes", pair, player)


def read_results(pairs):
    """Count eligible transitions, then average the two players within each pair."""
    players = []
    for pair in pairs:
        for player in config.PLAYERS:
            if not is_cached(pair, player):
                raise ValueError(f"Run outcomes.run() for {pair}/{player} in Zugvoegel mode.")
            with np.load(path_for(pair, player)) as data:
                players.append(dict(data))
    counts = np.sum([p["counts"] for p in players], axis=0)
    curves = {}
    for key in ("own_prev_resp", "opp_prev_resp", "prev_outcome", "feedback", "win_loss"):
        scores = np.stack([p[key] for p in players])
        curves[key] = group.pair_means(scores)
    return curves, counts


def split_scores(scores):
    """One baseline score followed by two sets of eight Decision scores."""
    return np.split(scores, [1, 1 + config.phase_bins()["Decision"].stop], axis=1)


def baseline_table(curves):
    rows = {}
    for key, label in (
        ("own_prev_resp", "Own move"),
        ("opp_prev_resp", "Opponent move"),
        ("prev_outcome", "Outcome"),
    ):
        rows[label] = [x.mean() for x in split_scores(curves[key])]
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.columns = ["Baseline only", "Decision corrected", "Decision uncorrected"]
    return table


def win_loss_table(curves):
    """Intervals and one-sided Bayes factors use the pair as the observation."""
    base, corrected, raw = split_scores(curves["win_loss"])
    rows = []
    for label, scores in (
        ("Feedback", curves["feedback"]),
        ("Decision baseline", base),
        ("Decision with subtraction", corrected),
        ("Decision without subtraction", raw),
    ):
        values = scores.mean(axis=1)
        low, high = group.confidence_interval(values)
        bf = group.bayes_factor_1sample(values, mu0=50)
        rows.append((label, values.mean(), low, high, bf))
    return pd.DataFrame(rows, columns=["Window", "Accuracy %", "Low 95%", "High 95%", "BF10"]).set_index("Window")


def plot_curves(curves, out_path=None):
    """Keep the two chance levels separate. Zero marks the next Decision."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=(2, 3))
    times = config.get_bin_centers()
    n = len(curves["win_loss"])

    def line(ax, x, scores, label, color):
        mean = scores.mean(axis=0)
        if n > 1:
            sem = scores.std(axis=0, ddof=1) / np.sqrt(n)
            ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.13)
        ax.plot(x, mean, "o-", color=color, ms=4, lw=2, label=label)

    for ax, key, title, chance in (
        (axes[0], "prev_outcome", "Win, draw or loss", 100 / 3),
        (axes[1], "win_loss", "Win or loss", 50),
    ):
        _, corrected, raw = split_scores(curves[key])
        x = times[config.phase_bins()["Decision"]]
        line(ax, x, corrected, "Decision with subtraction", "#006e6a")
        line(ax, x, raw, "Decision without subtraction", "#92512b")
        ax.axhline(chance, ls=":", lw=1.3, color="0.35", label="Chance")
        ax.set(title=f"{title}  ·  {chance:.1f}% chance", xticks=np.arange(0, 2.1, 0.5), xlim=(0, 2))
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.set(xticks=np.arange(-1, 2.1, 0.5), xlim=(-1, 2))
    ax.axvspan(-1, 0, color="#edf1f5", zorder=-1)
    ax.axvline(0, color="#a6b0bd", lw=1)
    line(
        ax,
        times[config.phase_bins()["Feedback"]] - config.PHASES["Feedback"][1],
        curves["feedback"],
        "Feedback",
        "#345583",
    )
    axes[0].set_ylabel("Accuracy (%)")
    fig.supxlabel("Time from the next Decision (s)", fontsize=10, y=0.12)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    return fig
