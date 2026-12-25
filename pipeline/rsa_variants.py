"""Check the RSA with three variants. Each one changes a single thing.

no_baseline   Skip the baseline subtraction. This needs the cleaned EEG.
no_draws      Leave out the three draws, so only wins and losses remain.
joint         Test the three models together instead of one at a time.

The last two start from the EEG distance matrices that the original RSA already saved.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr, zscore

import config
from pipeline import group, rsa
from pipeline.features import bin_all_phases, create_trial_epochs, split_phases
from pipeline.utils import cache_reason, load_events, run_step_isolated, save_npz, style_time_axis

VARIANTS = {"original": "Original", "no_baseline": "Without baseline",
            "no_draws": "Without draws", "joint": "Models together"}
TRIALS = {"curr": "Current round", "prev": "Previous round"}
COLORS = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}

# The three findings we want to check: label, round, model, phase.
FINDINGS = (("Own move · Response", "curr", "Own Move", "Response"),
            ("Outcome · Feedback", "curr", "Game Outcome", "Feedback"),
            ("Previous outcome · Decision", "prev", "Game Outcome", "Decision"))


# Variant 1: the original RSA without the baseline subtraction

def path_for(pair, player):
    return config.get_player_deriv_dir(pair, player) / f"{pair}_{player}_rsa_no_baseline.npz"


def is_cached(pair, player):
    clean = config.get_player_deriv_dir(pair, player) / f"{pair}_{player}_clean_raw.fif"
    events = config.get_pair_paths(pair)["events_tsv"]
    return cache_reason([clean, events], [path_for(pair, player)]) is None


def run(pair, player):
    """Repeat the original RSA for one player and only leave out the baseline."""
    clean = config.get_player_deriv_dir(pair, player) / f"{pair}_{player}_clean_raw.fif"
    raw = mne.io.read_raw_fif(clean, preload=True, verbose=False)
    raw.filter(config.FILTER_L_FREQ, config.FILTER_H_FREQ, verbose=False)
    epochs = create_trial_epochs(raw, load_events(pair), player)
    x = bin_all_phases(split_phases(epochs, baseline=False)).astype(float)

    current = rsa.run_time_resolved_rsa(x, epochs.metadata["joint_state"].to_numpy())
    previous = rsa.run_time_resolved_rsa(x, epochs.metadata["prev_joint_state"].to_numpy())
    save_npz(path_for(pair, player),
             states=current["states"], curr_neural_rdms=current["neural_rdms"],
             prev_states=previous["states"], prev_neural_rdms=previous["neural_rdms"])


def run_pairs(pairs, only_missing=False):
    for pair in pairs:
        for player in config.PLAYERS:
            if only_missing and is_cached(pair, player):
                continue
            print("RSA without baseline", pair, player)
            run_step_isolated("rsa_variants", pair, player)


# Variant 2: keep only wins and losses

def drop_draws(rdms, states):
    """Remove the rows and columns of R-R, P-P and S-S from every matrix."""
    keep = [i for i, state in enumerate(states) if state[0] != state[-1]]
    smaller = [squareform(squareform(rdm)[np.ix_(keep, keep)]) for rdm in rdms]
    return np.array(smaller), [states[i] for i in keep]


# Two ways to compare one EEG matrix with the three models

def separate_scores(rdm, models):
    """Original: one Spearman correlation per model."""
    return [spearmanr(rdm, model).statistic for model in models]


def joint_scores(rdm, models):
    """Variant 3: one regression on the ranks, with one weight per model."""
    ranks = zscore(rankdata(rdm))
    predictors = np.column_stack([zscore(model) for model in models])
    return np.linalg.lstsq(predictors, ranks)[0]


def curves(rdms, states, score=separate_scores):
    """One value per model and time window."""
    models = list(rsa.build_model_rdms(states).values())
    return np.array([score(rdm, models) for rdm in rdms]).T


# Collect all variants for the group

def load_matrices(path, trial):
    with np.load(path) as data:
        states = data["states" if trial == "curr" else "prev_states"].tolist()
        return data[f"{trial}_neural_rdms"].astype(float), states


def player_curves(pair, player, trial, with_no_baseline):
    folder = config.get_player_deriv_dir(pair, player)
    rdms, states = load_matrices(folder / f"{pair}_{player}_rsa_results.npz", trial)
    result = {"original": curves(rdms, states),
              "no_draws": curves(*drop_draws(rdms, states)),
              "joint": curves(rdms, states, joint_scores)}
    if with_no_baseline:
        result["no_baseline"] = curves(*load_matrices(path_for(pair, player), trial))
    return result


def compare(pairs):
    """Return scores[variant][trial] with the axes player, model and time."""
    players = [(pair, player) for pair in pairs for player in config.PLAYERS]
    for pair, player in players:
        issue = rsa.cache_issue(pair, player)
        if issue:
            raise ValueError(f"Run RSA for {pair}/{player} first. {issue}")
    with_no_baseline = all(is_cached(*p) for p in players)
    if not with_no_baseline:
        print("Set RERUN_RSA_VARIANTS = True to add the variant without baseline.")

    scores = {}
    for trial in TRIALS:
        by_player = [player_curves(*p, trial, with_no_baseline) for p in players]
        for name in VARIANTS:
            if name in by_player[0]:
                scores.setdefault(name, {})[trial] = np.array([p[name] for p in by_player])
    return scores


def table(scores):
    """Average each finding over its phase and test it against zero."""
    rows = []
    models = list(COLORS)
    for label, trial, model, phase in FINDINGS:
        for name in scores:
            window = config.phase_bins()[phase]
            values = scores[name][trial][:, models.index(model), window].mean(axis=1)
            rows.append((label, VARIANTS[name], values.mean(), group.bayes_factor_1sample(values)))
    return pd.DataFrame(rows, columns=["Finding", "Variant", "Score", "BF10"]).set_index(["Finding", "Variant"])


def plot(scores):
    """One column per variant. Top row current round, bottom row previous round."""
    times = config.get_bin_centers()
    fig, axes = plt.subplots(2, len(scores), figsize=(4 * len(scores), 7),
                             sharex=True, sharey=True, squeeze=False)
    for column, name in enumerate(scores):
        for row, trial in enumerate(TRIALS):
            ax = axes[row, column]
            style_time_axis(ax, f"{VARIANTS[name]}\n{TRIALS[trial]}", 0)
            for i, (model, color) in enumerate(COLORS.items()):
                values = scores[name][trial][:, i]
                mean = values.mean(axis=0)
                sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
                ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=.15, lw=0)
                ax.plot(times, mean, "o-", color=color, ms=3, label=model)
                # Dots at the bottom mark strong evidence for a positive effect.
                strong = times[group.compute_bf_timecourse(values) >= 10]
                ax.scatter(strong, np.full(len(strong), .09 - .03 * i), color=color, s=14,
                           transform=ax.get_xaxis_transform())
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.supylabel("Match with the EEG (Spearman ρ, or regression weight for models together)", fontsize=10)
    fig.supxlabel("Time in round (s)      Bands show ±1 SEM. Dots at the bottom mark BF ≥ 10.",
                  fontsize=10, y=.045)
    fig.tight_layout(rect=(.015, .05, 1, 1))
    return fig
