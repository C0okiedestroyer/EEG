import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import cauchy, nct, t as student_t

import config
from pipeline import decode, features, lda, rsa
from pipeline.decode import DECODING_PANELS
from pipeline.rsa import plot_rdm_grid
from pipeline.utils import (PHASE_LABELS, archive_reason, cache_reason, load_events,
                            load_json, save_json, save_npz, style_time_axis, summarize_match)

BF_RSCALE = np.sqrt(2.0) / 2.0
BF_LOWER = 0.5
CHANCE_PCT = 100.0 / 3.0


def _integrate_tail(func, lower, peak):
    """Integrate func from lower to infinity, splitting at peak when peak exceeds lower."""
    if peak > lower:
        lo, _ = quad(func, lower, peak, limit=100)
        hi, _ = quad(func, peak, np.inf, limit=100)
        return float(lo + hi)
    val, _ = quad(func, lower, np.inf, limit=100)
    return float(val)


def bayes_factor_1sample(values, mu0=0.0, rscale=BF_RSCALE, lower=BF_LOWER, two_sided=False):
    """Compute a JZS Cauchy-prior Bayes factor (BF10) excluding trivial effect sizes below lower."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan

    diff = x - mu0
    sd = float(np.std(diff, ddof=1))
    if sd == 0.0:
        return np.nan

    t_val = float(np.mean(diff) / (sd / np.sqrt(n)))
    df = n - 1
    sqrt_n = np.sqrt(n)
    log_p0 = float(student_t.logpdf(t_val, df))
    d_peak = t_val / sqrt_n

    def integrand(delta):
        log_val = nct.logpdf(t_val, df, delta * sqrt_n) - log_p0 + cauchy.logpdf(delta, scale=rscale)
        if not np.isfinite(log_val):
            return 0.0
        return float(np.exp(np.clip(log_val, -700.0, 700.0)))

    tail_mass = float(1.0 - cauchy.cdf(lower, scale=rscale))
    num_pos = _integrate_tail(integrand, lower, d_peak)
    if not two_sided:
        return float(num_pos / tail_mass)

    num_neg = _integrate_tail(lambda d: integrand(-d), lower, -d_peak)
    return float((num_pos + num_neg) / (2.0 * tail_mass))


def compute_bf_timecourse(curves, mu0=0.0, two_sided=False):
    """Compute one Bayes factor (BF10) per time bin across participants."""
    if curves.shape[0] < 2:
        return np.full(curves.shape[1], np.nan, dtype=float)
    return np.array(
        [bayes_factor_1sample(curves[:, b], mu0=mu0, two_sided=two_sided) for b in range(curves.shape[1])],
        dtype=float,
    )


def confidence_interval(values):
    """95% t interval across independent observations. One pair has no error estimate."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    half = student_t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - half, x.mean() + half


def pair_means(scores):
    """Every adjacent pair of rows belongs to the same match."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) % 2:
        raise ValueError("Both players are required for every pair.")
    return scores.reshape(len(scores) // 2, 2, *scores.shape[1:]).mean(axis=1)


def load_pairs(pair_ids, suffix):
    """Keep both players of a pair together, in player1, player2 order."""
    pairs, players, roles = [], [], []
    for pair in pair_ids:
        paths = [config.get_player_deriv_dir(pair, p) / f"{pair}_{p}_{suffix}.npz"
                 for p in config.PLAYERS]
        if not all(path.exists() for path in paths):
            if suffix == "lda_decoding":
                raise ValueError(f"Missing one or both LDA results for {pair}.")
            continue
        match = summarize_match(load_events(pair))
        pairs.append(pair)
        for player, path in zip(config.PLAYERS, paths):
            roles.append(match["roles"][player])
            with np.load(path) as data:
                players.append(dict(data))
    return pairs, players, np.array(roles)


def describe(curves, bf, metric="pct"):
    mean = curves.mean(axis=0)
    return {
        f"peak_{metric}": round(float(mean.max()), 2 if metric == "pct" else 3),
        "peak_time_s": float(config.get_bin_centers()[mean.argmax()]),
        "n_bins_bf_ge_3": int((bf >= 3).sum()),
        "n_bins_bf_ge_10": int((bf >= 10).sum()),
    }


def plot_curves(panels, title, path, chance=CHANCE_PCT, paired=False):
    """Each panel contains one or two mean curves and a BF for each time bin."""
    times = config.get_bin_centers()
    cols = len(panels) // 2
    fig, axes = plt.subplots(2, cols, figsize=(5 * cols, 6), sharex=True, sharey=True)
    colors = ("#006e6a", "#92512b")
    for ax, (name, (series, bf)) in zip(axes.flat, panels.items()):
        style_time_axis(ax, name, chance)
        for (label, values), color in zip(series.items(), colors):
            mean = values.mean(axis=0)
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0
            ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=.12, lw=0)
            ax.plot(times, mean, "o-", color=color, label=label, ms=3, lw=1.8)
        # Mark strong evidence at the bottom of the panel.
        strong = times[bf >= 10]
        ax.scatter(strong, np.full(len(strong), .045), transform=ax.get_xaxis_transform(),
                   color="#25334d", s=18, marker="s")
    fig.suptitle(title, fontsize=14)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, .937), frameon=False)
    fig.supylabel("Accuracy (%)" if chance else "Spearman correlation", fontsize=11)
    fig.text(.5, .055, PHASE_LABELS, ha="center")
    label = "winner − loser" if paired else labels[0]
    fig.text(.5, .014, f"Bands show ±1 SEM. Squares mark BF ≥ 10 for {label}.", ha="center", fontsize=9)
    fig.tight_layout(rect=(.01, .07, 1, .95))
    fig.savefig(path, dpi=125)
    plt.close(fig)


def compare_team(results, out_dir):
    """Compare both team decoders for the same pairs and time windows."""
    archive = config.get_group_deriv_dir().parent / "archive_lda_v1" / "group" / "group_results.npz"
    if config.AUTHOR_MODE or not archive.exists():
        return {}
    pairs = results["pairs"]
    times = config.get_bin_centers()
    with np.load(archive) as old:
        if not set(pairs).issubset(old["pairs"]) or not np.array_equal(old["bin_centers"], times):
            return {}
        old_pairs = old["pairs"].tolist()
        indices = [old_pairs.index(p) for p in pairs]
        previous = {}
        for key, _ in DECODING_PANELS:
            by_pair = old[f"lda_all_{key}"].reshape(-1, 2, len(times))
            previous[key] = by_pair[indices].reshape(-1, len(times))
    development = np.isin(pairs, config.ALL_VALID_PAIRS[1::2])
    subsets = (("all", np.ones(len(pairs), bool)), ("development", development),
               ("evaluation", ~development))
    rows = []
    for key, _ in DECODING_PANELS:
        before = pair_means(previous[key])
        after = pair_means(results[f"lda_all_{key}"])
        for name, mask in subsets:
            n = int(mask.sum())
            if not n:
                continue
            for phase, window in config.phase_bins().items():
                a = before[mask][:, window].mean(1)
                b = after[mask][:, window].mean(1)
                delta = b - a
                low, high = confidence_interval(delta)
                rows.append(dict(subset=name, target=key, phase=phase, n_pairs=n,
                                 original_pct=a.mean(), updated_pct=b.mean(), change_pp=delta.mean(),
                                 low_pp=low, high_pp=high,
                                 pairs_improved=(delta > 0).sum(),
                                 bf10_difference=bayes_factor_1sample(delta, two_sided=True)))
    pd.DataFrame(rows).to_csv(out_dir / "group_lda_change.csv", index=False, float_format="%.9g")
    return previous


def summarize_lda(players, roles, results, folder, muscle=False):
    key = "muscle" if muscle else "lda"
    label = "Muscle components" if muscle else "Scalp EEG"
    for target, _ in DECODING_PANELS:
        results[f"{key}_all_{target}"] = np.array([p[target + "_mean"] for p in players], float)

    old = {} if muscle else compare_team(results, folder)
    peaks, panels, by_role = {}, {}, {}
    for target, title in DECODING_PANELS:
        curves = results[f"{key}_all_{target}"]
        winners = curves[roles == "Winner"]
        losers = curves[roles == "Loser"]
        bf = compute_bf_timecourse(curves, CHANCE_PCT)
        paired = compute_bf_timecourse(winners - losers, two_sided=True)
        results[f"{key}_bf_all_{target}"] = bf
        if not muscle:
            results[f"lda_win_{target}"] = winners
            results[f"lda_lose_{target}"] = losers
            results[f"lda_bf_win_{target}"] = compute_bf_timecourse(winners, CHANCE_PCT)
            results[f"lda_bf_lose_{target}"] = compute_bf_timecourse(losers, CHANCE_PCT)
            results[f"lda_bf_diff_{target}"] = paired

        peaks[target] = describe(curves, bf)
        series = {label: curves}
        if old:
            series = {"Separable LDA": curves, "Original Zugvoegel": old[target]}
        panels[title] = series, bf
        by_role[title] = {"Winners": winners, "Losers": losers}, paired

    suffix = "muscle_lda" if muscle else "lda"
    plot_curves(panels, f"{label} · {len(players)} players", folder / f"group_all_{suffix}.png")
    if len(winners):
        plot_curves(by_role, f"{label} · {len(winners)} pairs",
                    folder / f"group_winner_vs_loser_{suffix}.png", paired=True)
    return peaks, bool(old)


def summarize_rsa(players, roles, results, folder):
    panels, by_role, peaks = {}, {}, {}
    for tag, trial in (("curr", "current"), ("prev", "previous")):
        scores = np.array([p[f"{tag}_rsa_scores"] for p in players], float)
        winners = scores[roles == "Winner"]
        losers = scores[roles == "Loser"]
        results[f"rsa_all_{tag}"] = scores
        results[f"rsa_win_{tag}"] = winners
        results[f"rsa_lose_{tag}"] = losers
        peaks[trial] = {}
        for i, name in enumerate(players[0]["model_names"]):
            title = f"{trial.capitalize()} trial · {name}"
            bf = compute_bf_timecourse(scores[:, i])
            peaks[trial][name] = describe(scores[:, i], bf, metric="rho")
            panels[title] = {"All players": scores[:, i]}, bf
            paired = compute_bf_timecourse(winners[:, i] - losers[:, i], two_sided=True)
            by_role[title] = {"Winners": winners[:, i], "Losers": losers[:, i]}, paired

    plot_curves(panels, "Similarity to each model", folder / "group_all_rsa_timecourse.png", 0)
    if len(winners):
        plot_curves(by_role, "Similarity by match result",
                    folder / "group_winner_vs_loser_rsa.png", 0, paired=True)
    states = players[0]["states"]
    if all(np.array_equal(states, p["states"]) for p in players):
        rdms = [p["curr_neural_rdms"].astype(float) for p in players]
        title = f"Joint moves · {len(states)} states · {len(rdms)} players"
        plot_rdm_grid(states.tolist(), np.mean(rdms, axis=0), title, folder / "group_all_rsa_rdms.png")
    return peaks


def folder_for(pair_ids):
    """Keep a subset analysis separate from the results for all 31 pairs."""
    pairs = tuple(sorted(pair_ids))
    if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(config.ALL_VALID_PAIRS):
        raise ValueError("Choose one or more distinct pairs in config.ALL_VALID_PAIRS.")
    folder = config.get_group_deriv_dir()
    if pairs == config.ALL_VALID_PAIRS:
        return folder
    return folder / "subsets" / "_".join(p.removeprefix("sub-") for p in pairs)


def sample_info(pairs):
    """Record the exact order of the rows in each group analysis, including legacy files."""
    roles = {pair: summarize_match(load_events(pair))["roles"] for pair in pairs}
    ties = [pair for pair in pairs if roles[pair]["player1"] == "Tie"]
    sample = dict(lda_pairs=list(pairs), player_order=list(config.PLAYERS), roles=roles, ties=ties)
    if config.AUTHOR_MODE:
        return sample
    selections = {}
    muscle, strict, similarity = [], [], []
    for pair in pairs:
        choices = [features.muscle_selection(pair, player) for player in config.PLAYERS]
        selections[pair] = dict(zip(config.PLAYERS, choices))
        if all(c["components"] for c in choices):
            muscle.append(pair)
            if not any(c["fallback"] for c in choices):
                strict.append(pair)
        if all(rsa.is_cached(pair, p) for p in config.PLAYERS):
            similarity.append(pair)
    return dict(sample, muscle_pairs=muscle, strict_pairs=strict, rsa_pairs=similarity,
                muscle_selection=selections)


def read_summary(pair_ids):
    """Keep saved figures tied to the selected pairs and their current analyses."""
    folder = folder_for(pair_ids)
    path = folder / "group_summary.json"
    archive = folder / "group_results.npz"
    keys = ["pairs", "bin_centers", *["lda_all_" + key for key, _ in DECODING_PANELS]]
    issue = cache_reason([archive], [path]) or archive_reason(archive, keys)
    if issue:
        raise ValueError(f"{issue}. Set RERUN_GROUP = True for these pairs.")
    summary = load_json(path)
    if sorted(summary["pairs_included"]) != sorted(pair_ids):
        raise ValueError("The saved results cover different pairs. Set RERUN_GROUP = True.")
    inputs = []
    rsa_pairs = []
    for pair in pair_ids:
        for player in config.PLAYERS:
            reason = decode.cache_issue(pair, player)
            if reason:
                raise ValueError(f"{pair}/{player}. {reason}. Then set RERUN_GROUP = True.")
            player_dir = config.get_player_deriv_dir(pair, player)
            inputs.append(player_dir / "03_decode_qc.json")
        if not config.AUTHOR_MODE and all(rsa.is_cached(pair, p) for p in config.PLAYERS):
            rsa_pairs.append(pair)
            inputs.extend(config.get_player_deriv_dir(pair, p) / "04_rsa_qc.json" for p in config.PLAYERS)
    if len(rsa_pairs) != summary.get("rsa_n_pairs", 0) or rsa_pairs != summary.get("rsa_pairs", rsa_pairs):
        raise ValueError("RSA inputs changed. Check RERUN_RSA, then set RERUN_GROUP = True.")
    issue = cache_reason(inputs, [archive])
    if issue:
        raise ValueError(f"{issue}. Set RERUN_GROUP = True.")
    return summary


def run(pair_ids=config.ALL_VALID_PAIRS):
    """Combine the two players from each match and save the group results."""
    pair_ids = tuple(sorted(pair_ids))
    folder = folder_for(pair_ids)
    for pair in pair_ids:
        for player in config.PLAYERS:
            if not decode.is_cached(pair, player):
                raise ValueError(f"Run decoding first for {pair}/{player}.")

    folder.mkdir(parents=True, exist_ok=True)
    pairs, players, roles = load_pairs(pair_ids, "lda_decoding")
    sample = sample_info(pairs)
    results = dict(pairs=pairs, bin_centers=config.get_bin_centers(), player_order=config.PLAYERS,
                   roles=roles, lda_pairs=pairs)
    peaks, comparison = summarize_lda(players, roles, results, folder)
    summary = dict(n_pairs=len(pairs), n_players=len(players), pairs_included=pairs,
                   bf_prior=dict(distribution="cauchy", rscale=round(float(BF_RSCALE), 4),
                                 lower_bound=BF_LOWER), scalp_lda_all=peaks)
    summary["ties"] = sample["ties"]
    if not config.AUTHOR_MODE:
        for name in ("muscle_pairs", "strict_pairs", "rsa_pairs"):
            results[name] = summary[name] = sample[name]
        summary.update(decoder=lda.METHOD, has_lda_comparison=comparison)
        pairs, players, roles = load_pairs(sample["muscle_pairs"], "muscle_lda_decoding")
        if pairs:
            summary["muscle_lda_n_pairs"] = len(pairs)
            summary["muscle_lda_all"], _ = summarize_lda(players, roles, results, folder, muscle=True)
        pairs, players, roles = load_pairs(sample["rsa_pairs"], "rsa_results")
        if pairs:
            summary["rsa_n_pairs"] = len(pairs)
            summary["same_rsa_states"] = all(np.array_equal(players[0]["states"], p["states"]) for p in players)
            summary["rsa_all"] = summarize_rsa(players, roles, results, folder)

    save_npz(folder / "group_results.npz", **results)
    save_json(sample, folder / "group_samples.json")
    save_json(summary, folder / "group_summary.json")
    return summary
