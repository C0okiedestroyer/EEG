import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import cauchy, nct, sem as stats_sem, t as student_t

import config
from pipeline import decode, features, lda, rsa
from pipeline.decode import DECODING_PANELS
from pipeline.rsa import plot_rdm_grid
from pipeline.utils import (
    add_phase_shading,
    load_events,
    save_json,
    save_npz,
    summarize_match,
)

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
    mean = float(x.mean())
    se = float(stats_sem(x, ddof=1))
    if se == 0.0:
        return mean, mean
    lo, hi = student_t.interval(0.95, len(x) - 1, loc=mean, scale=se)
    return float(lo), float(hi)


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
        paths = [
            config.get_player_deriv_dir(pair, p) / f"{pair}_{p}_{suffix}.npz"
            for p in config.PLAYERS
        ]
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
        "n_bins_bf_ge_3": int(np.sum(np.isfinite(bf) & (bf >= 3.0))),
        "n_bins_bf_ge_10": int(np.sum(np.isfinite(bf) & (bf >= 10.0))),
    }


def _mean_sem(arr):
    """Compute mean and standard error across the first axis."""
    mean = np.mean(arr, axis=0)
    sem = stats_sem(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return mean, sem


def _bf_dot_colors(bf_vals):
    """Map Bayes factor values to standard evidence colors (H1 blue, inconclusive gray, H0 orange)."""
    colors = []
    for bf in bf_vals:
        if not np.isfinite(bf):
            colors.append("#cccccc")
        elif bf >= 10.0:
            colors.append("#0d47a1")
        elif bf >= 3.0:
            colors.append("#64b5f6")
        elif bf <= 1.0 / 10.0:
            colors.append("#e65100")
        elif bf <= 1.0 / 3.0:
            colors.append("#ffb74d")
        else:
            colors.append("#9e9e9e")
    return colors


def _plot_bf_strip(ax, bin_centers, bf_rows):
    """Plot horizontal rows of Bayes factor evidence dots under a timecourse panel."""
    add_phase_shading(ax)
    n_rows = len(bf_rows)
    for row_idx, (label, bf_vals) in enumerate(bf_rows):
        y_pos = n_rows - 1 - row_idx
        ax.scatter(
            bin_centers,
            np.full_like(bin_centers, y_pos, dtype=float),
            c=_bf_dot_colors(bf_vals),
            s=28,
            edgecolors="none",
            zorder=4,
        )
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([lbl for lbl, _ in reversed(bf_rows)], fontsize=7.5)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.set_xlim(0.0, 5.0)
    ax.grid(axis="x", alpha=0.25)


def plot_group_lda(series_by_key, bf_rows_by_key, bin_centers, out_path, title, dashed_by_key=None):
    """Plot 2x2 group LDA accuracy panels with Bayes factor evidence strips."""
    n_bf_rows = len(next(iter(bf_rows_by_key.values())))
    is_multi = n_bf_rows > 1
    fig = plt.figure(figsize=(13, 10 if is_multi else 9))
    outer = fig.add_gridspec(2, 2, hspace=0.38 if is_multi else 0.35, wspace=0.18)

    stats = {
        k: [(label, *_mean_sem(arr), color, marker) for label, arr, color, marker in entries]
        for k, entries in series_by_key.items()
    }
    lo_candidates = [float(np.min(m - s)) for entries in stats.values() for _, m, s, _, _ in entries]
    hi_candidates = [float(np.max(m + s)) for entries in stats.values() for _, m, s, _, _ in entries]
    if dashed_by_key:
        for arr in dashed_by_key.values():
            om = np.mean(arr, axis=0)
            lo_candidates.append(float(np.min(om)))
            hi_candidates.append(float(np.max(om)))
    y_lo = min(27.0, min(lo_candidates) - 1.5)
    y_hi = max(41.0, max(hi_candidates) + 2.5)
    label_y = y_hi - 0.09 * (y_hi - y_lo)
    ratios = [3.6, 1.4] if is_multi else [4, 1]

    for idx, (key, panel_title) in enumerate(DECODING_PANELS):
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=ratios, hspace=0.06)
        ax = fig.add_subplot(inner[0])
        ax_bf = fig.add_subplot(inner[1], sharex=ax)

        add_phase_shading(ax, label_y=label_y)
        ax.axhline(CHANCE_PCT, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
        if dashed_by_key and key in dashed_by_key:
            ax.plot(
                bin_centers,
                np.mean(dashed_by_key[key], axis=0),
                "--",
                color="#616161",
                lw=1.4,
                alpha=0.85,
                label="Original Zugvoegel",
            )
        for label, mean, sem, color, marker in stats[key]:
            ax.fill_between(bin_centers, mean - sem, mean + sem, color=color, alpha=0.18 if is_multi else 0.22)
            ax.plot(bin_centers, mean, f"{marker}-", color=color, lw=2.0, ms=4.0, label=label)

        ax.set_title(panel_title)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(0.0, 5.0)
        ax.tick_params(labelbottom=False)
        ax.grid(True, alpha=0.25)
        if idx % 2 == 0:
            ax.set_ylabel("3-class accuracy (%)")
        if idx == 1:
            ax.legend(loc="lower right", fontsize=8)

        _plot_bf_strip(ax_bf, bin_centers, bf_rows_by_key[key])
        if idx // 2 == 1:
            ax_bf.set_xlabel("Time in trial (s)")

    fig.suptitle(title, fontsize=11.5, y=0.98)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare_team(results, out_dir):
    """Compare both team decoders for the same pairs and time windows."""
    archive = config.get_group_deriv_dir().parent / "archive_lda_v1" / "group" / "group_results.npz"
    if not archive.exists():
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
    subsets = (
        ("all", np.ones(len(pairs), bool)),
        ("development", development),
        ("evaluation", ~development),
    )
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
                rows.append(
                    dict(
                        subset=name,
                        target=key,
                        phase=phase,
                        n_pairs=n,
                        original_pct=a.mean(),
                        updated_pct=b.mean(),
                        change_pp=delta.mean(),
                        low_pp=low,
                        high_pp=high,
                        pairs_improved=(delta > 0).sum(),
                        bf10_difference=bayes_factor_1sample(delta, two_sided=True),
                    )
                )
    pd.DataFrame(rows).to_csv(out_dir / "group_lda_change.csv", index=False, float_format="%.9g")
    return previous


def summarize_lda(players, roles, results, folder, muscle=False):
    key = "muscle" if muscle else "lda"
    bin_centers = config.get_bin_centers()
    n_subj = len(players)
    n_pairs = n_subj // 2
    for target, _ in DECODING_PANELS:
        results[f"{key}_all_{target}"] = np.array([p[target + "_mean"] for p in players], float)

    old = {} if muscle else compare_team(results, folder)
    peaks = {}
    all_series, all_bf = {}, {}
    wl_series, wl_bf = {}, {}

    for target, _ in DECODING_PANELS:
        curves = results[f"{key}_all_{target}"]
        winners = curves[roles == "Winner"]
        losers = curves[roles == "Loser"]
        bf = compute_bf_timecourse(curves, CHANCE_PCT)
        bf_w = compute_bf_timecourse(winners, CHANCE_PCT)
        bf_l = compute_bf_timecourse(losers, CHANCE_PCT)
        paired = compute_bf_timecourse(winners - losers, two_sided=True)

        results[f"{key}_bf_all_{target}"] = bf
        if not muscle:
            results[f"lda_win_{target}"] = winners
            results[f"lda_lose_{target}"] = losers
            results[f"lda_bf_win_{target}"] = bf_w
            results[f"lda_bf_lose_{target}"] = bf_l
            results[f"lda_bf_diff_{target}"] = paired

        peaks[target] = describe(curves, bf)
        all_series[target] = [(f"Mean +/- SEM (n={n_subj})", curves, "#1565c0", "o")]
        all_bf[target] = [("BF > ch.", bf)]
        wl_series[target] = [
            (f"Winners (n={len(winners)})", winners, "#1f77b4", "o"),
            (f"Losers (n={len(losers)})", losers, "#2ca02c", "s"),
        ]
        wl_bf[target] = [("W > ch.", bf_w), ("L > ch.", bf_l), ("W != L", paired)]

    suffix = "muscle_lda" if muscle else "lda"
    all_prefix = "Group muscle-IC control LDA decoding" if muscle else "Group separable LDA decoding"
    wl_prefix = "Group Winner vs. Loser muscle-IC LDA decoding" if muscle else "Group Winner vs. Loser separable LDA decoding"
    note = "blue BF >= 3/10 for H1, orange BF <= 1/3 or 1/10 for H0"

    plot_group_lda(
        all_series,
        all_bf,
        bin_centers,
        folder / f"group_all_{suffix}.png",
        f"{all_prefix} (n={n_subj} players, {n_pairs} pairs; {note})",
        dashed_by_key=old if old else None,
    )
    n_decided = len(next(iter(wl_series.values()))[0][1])
    if n_decided:
        plot_group_lda(
            wl_series,
            wl_bf,
            bin_centers,
            folder / f"group_winner_vs_loser_{suffix}.png",
            f"{wl_prefix} ({n_decided} pairs; {note})",
        )
    return peaks, bool(old)


def plot_group_rsa(players, roles, results, folder):
    """Plot grand-average RSA timecourses with BF strips, Winner vs. Loser RSA, and group RDMs."""
    bin_centers = config.get_bin_centers()
    model_names = [str(m) for m in players[0]["model_names"]]
    colors = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}
    n_subj = len(players)
    n_pairs = n_subj // 2
    peaks = {}

    fig = plt.figure(figsize=(13.5, 6.2))
    outer = fig.add_gridspec(1, 2, wspace=0.16)
    for col, (tag, trial) in enumerate((("curr", "current"), ("prev", "previous"))):
        scores = np.array([p[f"{tag}_rsa_scores"] for p in players], float)
        winners = scores[roles == "Winner"]
        losers = scores[roles == "Loser"]
        results[f"rsa_all_{tag}"] = scores
        results[f"rsa_win_{tag}"] = winners
        results[f"rsa_lose_{tag}"] = losers
        peaks[trial] = {}

        inner = outer[0, col].subgridspec(2, 1, height_ratios=[3.6, 1.4], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        ax_bf = fig.add_subplot(inner[1], sharex=ax)

        add_phase_shading(ax)
        ax.axhline(0.0, color="black", ls=":", lw=1.0)
        bf_rows = []
        for i, name in enumerate(model_names):
            curves = scores[:, i, :]
            mean, sem = _mean_sem(curves)
            bf = compute_bf_timecourse(curves, mu0=0.0, two_sided=False)
            peaks[trial][name] = describe(curves, bf, metric="rho")
            bf_rows.append((name.split()[0], bf))
            ax.fill_between(bin_centers, mean - sem, mean + sem, color=colors[name], alpha=0.18)
            ax.plot(bin_centers, mean, "o-", lw=2.0, ms=4.0, color=colors[name], label=name)

        ax.set_title(f"{trial.capitalize()} trial 9x9 RSA (n={n_subj})")
        ax.tick_params(labelbottom=False)
        ax.grid(True, alpha=0.25)
        if col == 0:
            ax.set_ylabel("RSA correlation (Spearman rho)")
            ax.legend(loc="upper left", fontsize=8.5)
        _plot_bf_strip(ax_bf, bin_centers, bf_rows)
        ax_bf.set_xlabel("Time in trial (s)")

    fig.suptitle(
        f"Group time-resolved 9x9 RSA (n={n_subj} players; blue BF >= 3/10 for H1, orange BF <= 1/3 or 1/10 for H0)",
        fontsize=11.5,
        y=0.98,
    )
    fig.savefig(folder / "group_all_rsa_timecourse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Tie-safe Winner vs. Loser RSA plot
    if len(results["rsa_win_curr"]):
        fig, axes = plt.subplots(2, len(model_names), figsize=(14, 7.2), sharex=True, sharey=True)
        for row_idx, (row_lbl, w_arr, l_arr) in enumerate(
            (
                ("Current trial", results["rsa_win_curr"], results["rsa_lose_curr"]),
                ("Previous trial", results["rsa_win_prev"], results["rsa_lose_prev"]),
            )
        ):
            for col_idx, name in enumerate(model_names):
                ax = axes[row_idx, col_idx]
                add_phase_shading(ax)
                ax.axhline(0.0, color="black", ls=":", lw=1.0)
                w_mean, w_sem = _mean_sem(w_arr[:, col_idx, :])
                l_mean, l_sem = _mean_sem(l_arr[:, col_idx, :])
                ax.fill_between(bin_centers, w_mean - w_sem, w_mean + w_sem, color="#1f77b4", alpha=0.18)
                ax.plot(bin_centers, w_mean, "o-", color="#1f77b4", lw=2.0, ms=3.8, label=f"Winners (n={len(w_arr)})")
                ax.fill_between(bin_centers, l_mean - l_sem, l_mean + l_sem, color="#2ca02c", alpha=0.18)
                ax.plot(bin_centers, l_mean, "s-", color="#2ca02c", lw=2.0, ms=3.8, label=f"Losers (n={len(l_arr)})")
                ax.set_title(f"{row_lbl}: {name}")
                ax.grid(True, alpha=0.25)
                if row_idx == 1:
                    ax.set_xlabel("Time in trial (s)")
                if col_idx == 0:
                    ax.set_ylabel("Spearman rho")
        axes[0, -1].legend(loc="upper right", fontsize=8)
        fig.suptitle(f"Group Winner vs. Loser 9x9 RSA ({len(results['rsa_win_curr'])} decided pairs of {n_pairs})", fontsize=12.5)
        fig.tight_layout()
        fig.savefig(folder / "group_winner_vs_loser_rsa.png", dpi=150)
        plt.close(fig)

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
    return dict(
        lda_pairs=list(pairs),
        player_order=list(config.PLAYERS),
        roles=roles,
        ties=ties,
        muscle_pairs=muscle,
        strict_pairs=strict,
        rsa_pairs=similarity,
        muscle_selection=selections,
    )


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
    print(f"[group] Aggregating {len(pairs)} pairs ({len(players)} players) ...")
    sample = sample_info(pairs)
    results = dict(
        pairs=pairs,
        bin_centers=config.get_bin_centers(),
        player_order=config.PLAYERS,
        roles=roles,
        lda_pairs=pairs,
    )
    peaks, comparison = summarize_lda(players, roles, results, folder)
    summary = dict(
        n_pairs=len(pairs),
        n_players=len(players),
        pairs_included=pairs,
        bf_prior=dict(distribution="cauchy", rscale=round(float(BF_RSCALE), 4), lower_bound=BF_LOWER),
        scalp_lda_all=peaks,
        ties=sample["ties"],
        decoder=lda.METHOD,
        has_lda_comparison=comparison,
    )
    for name in ("muscle_pairs", "strict_pairs", "rsa_pairs"):
        results[name] = summary[name] = sample[name]
    pairs, players, roles = load_pairs(sample["muscle_pairs"], "muscle_lda_decoding")
    if pairs:
        summary["muscle_lda_n_pairs"] = len(pairs)
        summary["muscle_lda_all"], _ = summarize_lda(players, roles, results, folder, muscle=True)
    pairs, players, roles = load_pairs(sample["rsa_pairs"], "rsa_results")
    if pairs:
        summary["rsa_n_pairs"] = len(pairs)
        summary["same_rsa_states"] = all(np.array_equal(players[0]["states"], p["states"]) for p in players)
        summary["rsa_all"] = plot_group_rsa(players, roles, results, folder)

    save_npz(folder / "group_results.npz", **results)
    save_json(sample, folder / "group_samples.json")
    save_json(summary, folder / "group_summary.json")
    print(f"[group] Saved group figures and summary to {folder}")
    return summary
