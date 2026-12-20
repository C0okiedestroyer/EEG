import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import cauchy, nct, t as student_t

import config
from pipeline import decode, lda
from pipeline.decode import DECODING_PANELS
from pipeline.rsa import plot_rdm_grid
from pipeline.utils import add_phase_shading, load_events, save_json, summarize_match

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


def load_lda_cohort(pair_ids, npz_suffix="lda_decoding"):
    """Load per-player LDA curves across completed pairs and split into Winners and Losers."""
    all_curves = {k: [] for k, _ in DECODING_PANELS}
    winners = {k: [] for k, _ in DECODING_PANELS}
    losers = {k: [] for k, _ in DECODING_PANELS}
    loaded_pairs = []

    for pair_id in pair_ids:
        p1_npz = config.get_player_deriv_dir(pair_id, "player1") / f"{pair_id}_player1_{npz_suffix}.npz"
        p2_npz = config.get_player_deriv_dir(pair_id, "player2") / f"{pair_id}_player2_{npz_suffix}.npz"
        if not (p1_npz.exists() and p2_npz.exists()):
            continue

        roles = summarize_match(load_events(pair_id))["roles"]
        loaded_pairs.append(pair_id)
        with np.load(p1_npz) as d1, np.load(p2_npz) as d2:
            by_player = {"player1": d1, "player2": d2}
            for key, _ in DECODING_PANELS:
                for player in config.PLAYERS:
                    curve = by_player[player][f"{key}_mean"].astype(float)
                    all_curves[key].append(curve)
                    if roles[player] == "Winner":
                        winners[key].append(curve)
                    elif roles[player] == "Loser":
                        losers[key].append(curve)

    return {
        "pairs": loaded_pairs,
        "all": {k: np.asarray(v, dtype=float) for k, v in all_curves.items()},
        "winners": {k: np.asarray(v, dtype=float) for k, v in winners.items()},
        "losers": {k: np.asarray(v, dtype=float) for k, v in losers.items()},
    }


def load_rsa_cohort(pair_ids):
    """Load per-player RSA timecourses and 9x9 neural RDMs across completed pairs."""
    all_curr, all_prev = [], []
    win_curr, lose_curr = [], []
    win_prev, lose_prev = [], []
    curr_rdms = []
    states_ref = None
    model_names = None
    loaded_pairs = []

    for pair_id in pair_ids:
        p1_npz = config.get_player_deriv_dir(pair_id, "player1") / f"{pair_id}_player1_rsa_results.npz"
        p2_npz = config.get_player_deriv_dir(pair_id, "player2") / f"{pair_id}_player2_rsa_results.npz"
        if not (p1_npz.exists() and p2_npz.exists()):
            continue

        roles = summarize_match(load_events(pair_id))["roles"]
        loaded_pairs.append(pair_id)
        with np.load(p1_npz) as d1, np.load(p2_npz) as d2:
            for player, d in (("player1", d1), ("player2", d2)):
                curr = d["curr_rsa_scores"].astype(float)
                prev = d["prev_rsa_scores"].astype(float)
                all_curr.append(curr)
                all_prev.append(prev)
                if model_names is None:
                    model_names = [str(m) for m in d["model_names"]]
                states = [str(s) for s in d["states"]]
                if len(states) == 9:
                    if states_ref is None:
                        states_ref = states
                    if states == states_ref:
                        curr_rdms.append(d["curr_neural_rdms"].astype(float))
                if roles[player] == "Winner":
                    win_curr.append(curr)
                    win_prev.append(prev)
                elif roles[player] == "Loser":
                    lose_curr.append(curr)
                    lose_prev.append(prev)

    return {
        "pairs": loaded_pairs,
        "model_names": model_names or [],
        "states": states_ref or [],
        "all_curr": np.asarray(all_curr, dtype=float),
        "all_prev": np.asarray(all_prev, dtype=float),
        "win_curr": np.asarray(win_curr, dtype=float),
        "lose_curr": np.asarray(lose_curr, dtype=float),
        "win_prev": np.asarray(win_prev, dtype=float),
        "lose_prev": np.asarray(lose_prev, dtype=float),
        "curr_rdms": np.asarray(curr_rdms, dtype=float),
    }


def _mean_sem(arr):
    """Compute mean and standard error across the first axis."""
    mean = np.mean(arr, axis=0)
    sem = np.std(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean)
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
    for row_idx, (_, bf_vals) in enumerate(bf_rows):
        y_pos = n_rows - 1 - row_idx
        ax.scatter(bin_centers, np.full_like(bin_centers, y_pos, dtype=float), c=_bf_dot_colors(bf_vals), s=28, edgecolors="none", zorder=4)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([lbl for lbl, _ in reversed(bf_rows)], fontsize=7.5)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.set_xlim(0.0, 5.0)
    ax.grid(axis="x", alpha=0.25)


def plot_group_all_lda(cohort, bin_centers, out_path, title_prefix="Group regularized LDA decoding"):
    """Plot grand-average 3-class LDA accuracy and directional Bayes factors across all participants."""
    n_subj = len(cohort["pairs"]) * 2
    fig = plt.figure(figsize=(13, 9))
    outer = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.18)

    stats = {k: _mean_sem(cohort["all"][k]) for k, _ in DECODING_PANELS}
    y_lo = min(27.0, min(float(np.min(m - s)) for m, s in stats.values()) - 1.5)
    y_hi = max(41.0, max(float(np.max(m + s)) for m, s in stats.values()) + 2.5)
    label_y = y_hi - 0.09 * (y_hi - y_lo)

    bf_out = {}
    for idx, (key, title) in enumerate(DECODING_PANELS):
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        ax_bf = fig.add_subplot(inner[1], sharex=ax)

        curves = cohort["all"][key]
        mean, sem = stats[key]
        bf = compute_bf_timecourse(curves, mu0=CHANCE_PCT, two_sided=False)
        bf_out[key] = bf

        add_phase_shading(ax, label_y=label_y)
        ax.axhline(CHANCE_PCT, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
        ax.fill_between(bin_centers, mean - sem, mean + sem, color="#1565c0", alpha=0.22)
        ax.plot(bin_centers, mean, "o-", color="#1565c0", lw=2.0, ms=4.0, label=f"Mean +/- SEM (n={n_subj})")
        ax.set_title(title)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(0.0, 5.0)
        ax.tick_params(labelbottom=False)
        ax.grid(True, alpha=0.25)
        if idx % 2 == 0:
            ax.set_ylabel("3-class accuracy (%)")
        if idx == 1:
            ax.legend(loc="lower right", fontsize=8)

        _plot_bf_strip(ax_bf, bin_centers, [("BF > ch.", bf)])
        if idx // 2 == 1:
            ax_bf.set_xlabel("Time in trial (s)")

    fig.suptitle(
        f"{title_prefix} (n={n_subj} players, {len(cohort['pairs'])} pairs; blue BF >= 3/10 for H1, orange BF <= 1/3 or 1/10 for H0)",
        fontsize=11.5,
        y=0.98,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return bf_out


def plot_group_winner_vs_loser_lda(cohort, bin_centers, out_path, title_prefix="Group Winner vs. Loser LDA decoding"):
    """Plot Winner vs. Loser grand-average LDA accuracy and group Bayes factors."""
    n_pairs = len(cohort["pairs"])
    fig = plt.figure(figsize=(13, 10))
    outer = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.18)

    w_stats = {k: _mean_sem(cohort["winners"][k]) for k, _ in DECODING_PANELS}
    l_stats = {k: _mean_sem(cohort["losers"][k]) for k, _ in DECODING_PANELS}
    all_stats = list(w_stats.values()) + list(l_stats.values())
    y_lo = min(27.0, min(float(np.min(m - s)) for m, s in all_stats) - 1.5)
    y_hi = max(41.0, max(float(np.max(m + s)) for m, s in all_stats) + 2.5)
    label_y = y_hi - 0.09 * (y_hi - y_lo)

    bf_out = {}
    for idx, (key, title) in enumerate(DECODING_PANELS):
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=[3.6, 1.4], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        ax_bf = fig.add_subplot(inner[1], sharex=ax)

        w_curves = cohort["winners"][key]
        l_curves = cohort["losers"][key]
        w_mean, w_sem = w_stats[key]
        l_mean, l_sem = l_stats[key]

        bf_w = compute_bf_timecourse(w_curves, mu0=CHANCE_PCT, two_sided=False)
        bf_l = compute_bf_timecourse(l_curves, mu0=CHANCE_PCT, two_sided=False)
        bf_diff = compute_bf_timecourse(w_curves - l_curves, mu0=0.0, two_sided=True)
        bf_out[key] = {"winners": bf_w, "losers": bf_l, "diff": bf_diff}

        add_phase_shading(ax, label_y=label_y)
        ax.axhline(CHANCE_PCT, color="black", ls=":", lw=1.1, label="Chance (33.3%)")
        ax.fill_between(bin_centers, w_mean - w_sem, w_mean + w_sem, color="#1f77b4", alpha=0.18)
        ax.plot(bin_centers, w_mean, "o-", color="#1f77b4", lw=2.0, ms=4.0, label=f"Winners (n={len(w_curves)})")
        ax.fill_between(bin_centers, l_mean - l_sem, l_mean + l_sem, color="#2ca02c", alpha=0.18)
        ax.plot(bin_centers, l_mean, "s-", color="#2ca02c", lw=2.0, ms=4.0, label=f"Losers (n={len(l_curves)})")
        ax.set_title(title)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(0.0, 5.0)
        ax.tick_params(labelbottom=False)
        ax.grid(True, alpha=0.25)
        if idx % 2 == 0:
            ax.set_ylabel("3-class accuracy (%)")
        if idx == 1:
            ax.legend(loc="lower right", fontsize=8)

        _plot_bf_strip(ax_bf, bin_centers, [("W > ch.", bf_w), ("L > ch.", bf_l), ("W != L", bf_diff)])
        if idx // 2 == 1:
            ax_bf.set_xlabel("Time in trial (s)")

    fig.suptitle(
        f"{title_prefix} ({n_pairs} pairs; blue BF >= 3/10 for H1, orange BF <= 1/3 or 1/10 for H0)",
        fontsize=11.5,
        y=0.98,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return bf_out


def plot_group_rsa(rsa_cohort, bin_centers, out_dir):
    """Plot grand-average RSA timecourses, Winner vs. Loser RSA, and group 9x9 RDMs."""
    model_names = rsa_cohort["model_names"]
    colors = {"Own Move": "#1565c0", "Opponent Move": "#c62828", "Game Outcome": "#2e7d32"}
    n_subj = len(rsa_cohort["all_curr"])

    # 1. All-participant grand average RSA timecourses with Bayes factors
    fig = plt.figure(figsize=(13.5, 6.2))
    outer = fig.add_gridspec(1, 2, wspace=0.16)
    bf_summary = {}

    for col, (tag, arr, title) in enumerate(
        (
            ("curr", rsa_cohort["all_curr"], f"Current trial 9x9 RSA (n={n_subj})"),
            ("prev", rsa_cohort["all_prev"], f"Previous trial 9x9 RSA (n={n_subj})"),
        )
    ):
        inner = outer[0, col].subgridspec(2, 1, height_ratios=[3.6, 1.4], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        ax_bf = fig.add_subplot(inner[1], sharex=ax)

        add_phase_shading(ax)
        ax.axhline(0.0, color="black", ls=":", lw=1.0)
        bf_rows = []
        bf_summary[tag] = {}
        for m_idx, name in enumerate(model_names):
            curves = arr[:, m_idx, :]
            mean, sem = _mean_sem(curves)
            bf = compute_bf_timecourse(curves, mu0=0.0, two_sided=False)
            bf_rows.append((name.split()[0], bf))
            bf_summary[tag][name] = bf
            ax.fill_between(bin_centers, mean - sem, mean + sem, color=colors[name], alpha=0.18)
            ax.plot(bin_centers, mean, "o-", lw=2.0, ms=4.0, color=colors[name], label=name)

        ax.set_title(title)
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
    fig.savefig(out_dir / "group_all_rsa_timecourse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Winner vs. Loser RSA comparison (Current and Previous trial per model)
    fig, axes = plt.subplots(2, len(model_names), figsize=(14, 7.2), sharex=True, sharey=True)
    for row_idx, (row_lbl, w_arr, l_arr) in enumerate(
        (
            ("Current trial", rsa_cohort["win_curr"], rsa_cohort["lose_curr"]),
            ("Previous trial", rsa_cohort["win_prev"], rsa_cohort["lose_prev"]),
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
    fig.suptitle(f"Group Winner vs. Loser 9x9 RSA ({len(rsa_cohort['pairs'])} pairs)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_dir / "group_winner_vs_loser_rsa.png", dpi=150)
    plt.close(fig)

    # 3. Grand-average 9x9 neural RDMs
    states = rsa_cohort["states"]
    if states and len(rsa_cohort["curr_rdms"]) > 0:
        plot_rdm_grid(
            states,
            rsa_cohort["curr_rdms"].mean(axis=0),
            f"Group theoretical vs. empirical 9x9 RDMs (n={len(rsa_cohort['curr_rdms'])} players)",
            out_dir / "group_all_rsa_rdms.png",
            neural_prefix="Group Neural RDM",
        )

    return bf_summary


def _summarize_group_lda(cohort, bf_all, bin_centers):
    """Build a compact JSON summary of group peak accuracy and BF10 counts per target."""
    out = {}
    for key, _ in DECODING_PANELS:
        mean, _ = _mean_sem(cohort["all"][key])
        peak_idx = int(np.argmax(mean))
        bf = bf_all[key]
        out[key] = {
            "peak_pct": round(float(mean[peak_idx]), 2),
            "peak_time_s": round(float(bin_centers[peak_idx]), 3),
            "n_bins_bf_ge_3": int(np.sum(np.isfinite(bf) & (bf >= 3.0))),
            "n_bins_bf_ge_10": int(np.sum(np.isfinite(bf) & (bf >= 10.0))),
        }
    return out


def _compare_team(cohort, out_dir):
    """Compare the active Step 3 with the saved pre-upgrade curves by original pair ID."""
    archive = out_dir.parent / "archive_lda_v1" / "group" / "group_results.npz"
    if not archive.exists():
        return False
    pairs = cohort["pairs"]
    times = config.get_bin_centers()
    with np.load(archive) as old:
        if not set(pairs).issubset(old["pairs"]) or not np.array_equal(old["bin_centers"], times):
            return False
        indices = [old["pairs"].tolist().index(p) for p in pairs]
        previous = {k: old[f"lda_all_{k}"].reshape(-1, 2, len(times))[indices].mean(1)
                    for k, _ in DECODING_PANELS}
    development = np.isin(pairs, config.ALL_VALID_PAIRS[1::2])
    subsets = (("all", np.ones(len(pairs), bool)), ("development", development),
               ("evaluation", ~development))
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, DECODING_PANELS):
        before = previous[key]
        after = cohort["all"][key].reshape(-1, 2, len(times)).mean(1)
        ax.axvspan(2, 4, color="#f0f3f6")
        ax.axhline(CHANCE_PCT, color="#64748b", ls=":", lw=1.2)
        for curves, name, color in ((before, "Original Zugvoegel", "#677589"),
                                    (after, "Separable LDA", "#00776e")):
            mean, sem = _mean_sem(curves)
            ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=.12, linewidth=0)
            ax.plot(times, mean, "o-", color=color, ms=3, lw=2, label=name)
        ax.set(title=title, xlim=(0, 5), xticks=range(6))
        ax.grid(axis="y", alpha=.17)
        for name, mask in subsets:
            n = int(mask.sum())
            if not n:
                continue
            for phase, lo, hi in (("Decision", 0, 2), ("Response", 2, 4), ("Feedback", 4, 5)):
                window = (times >= lo) & (times < hi)
                a = before[mask][:, window].mean(1)
                b = after[mask][:, window].mean(1)
                delta = b - a
                half = student_t.ppf(.975, n - 1) * delta.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                rows.append(dict(subset=name, target=key, phase=phase, n_pairs=n,
                                 original_pct=a.mean(), updated_pct=b.mean(), change_pp=delta.mean(),
                                 low_pp=delta.mean()-half, high_pp=delta.mean()+half,
                                 pairs_improved=(delta > 0).sum(),
                                 bf10_difference=bayes_factor_1sample(delta, two_sided=True)))
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Time from decision onset (s)")
    fig.suptitle(f"Zugvoegel LDA   |   {len(pairs)} pairs, stratified 10-fold CV", fontsize=15)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .94),
               frameon=False, ncol=2)
    fig.text(.5, .025, "Decision 0–2 s     /     Response 2–4 s (shaded)     /     Feedback 4–5 s"
             "        •        Bands show ±1 SEM across pairs. Dotted line marks chance.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .9))
    fig.savefig(out_dir / "group_lda_change.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out_dir / "group_lda_change.csv", index=False, float_format="%.9g")
    return True


def run(pair_ids=config.ALL_VALID_PAIRS):
    """Aggregate LDA, muscle-IC LDA, and RSA across all completed pairs with Bayes factors."""
    out_dir = config.get_group_deriv_dir(create=True)
    bin_centers = config.get_bin_centers()

    lda_cohort = load_lda_cohort(pair_ids, npz_suffix="lda_decoding")
    if not lda_cohort["pairs"]:
        raise FileNotFoundError("No completed LDA decoding files found for the requested pairs.")
    if not config.AUTHOR_MODE:
        for pair in lda_cohort["pairs"]:
            for player in config.PLAYERS:
                if not decode._is_cached(config.get_player_deriv_dir(pair, player), pair, player):
                    raise ValueError(f"Stale Step 3 for {pair}/{player}. Rerun Step 3 before aggregation.")

    print(f"[group] Aggregating {len(lda_cohort['pairs'])} pairs ({len(lda_cohort['pairs']) * 2} players) ...")
    title = "Group regularized LDA decoding" if config.AUTHOR_MODE else "Zugvoegel separable LDA"
    bf_lda_all = plot_group_all_lda(lda_cohort, bin_centers, out_dir / "group_all_lda.png", title)
    bf_lda_wl = plot_group_winner_vs_loser_lda(lda_cohort, bin_centers, out_dir / "group_winner_vs_loser_lda.png")

    summary = {
        "n_pairs": len(lda_cohort["pairs"]),
        "n_players": len(lda_cohort["pairs"]) * 2,
        "pairs_included": lda_cohort["pairs"],
        "bf_prior": {"distribution": "cauchy", "rscale": round(float(BF_RSCALE), 4), "lower_bound": BF_LOWER},
        "scalp_lda_all": _summarize_group_lda(lda_cohort, bf_lda_all, bin_centers),
    }
    if not config.AUTHOR_MODE:
        summary["decoder"] = lda.METHOD
        summary["has_lda_comparison"] = _compare_team(lda_cohort, out_dir)

    npz_payload = {
        "bin_centers": bin_centers,
        "pairs": np.array(lda_cohort["pairs"]),
        **{f"lda_all_{k}": lda_cohort["all"][k] for k, _ in DECODING_PANELS},
        **{f"lda_win_{k}": lda_cohort["winners"][k] for k, _ in DECODING_PANELS},
        **{f"lda_lose_{k}": lda_cohort["losers"][k] for k, _ in DECODING_PANELS},
        **{f"lda_bf_all_{k}": bf_lda_all[k] for k, _ in DECODING_PANELS},
        **{f"lda_bf_win_{k}": bf_lda_wl[k]["winners"] for k, _ in DECODING_PANELS},
        **{f"lda_bf_lose_{k}": bf_lda_wl[k]["losers"] for k, _ in DECODING_PANELS},
        **{f"lda_bf_diff_{k}": bf_lda_wl[k]["diff"] for k, _ in DECODING_PANELS},
    }

    muscle_cohort = load_lda_cohort(pair_ids, npz_suffix="muscle_lda_decoding")
    if muscle_cohort["pairs"]:
        bf_mus_all = plot_group_all_lda(
            muscle_cohort, bin_centers, out_dir / "group_all_muscle_lda.png",
            title_prefix="Group muscle-IC control LDA decoding",
        )
        plot_group_winner_vs_loser_lda(
            muscle_cohort, bin_centers, out_dir / "group_winner_vs_loser_muscle_lda.png",
            title_prefix="Group Winner vs. Loser muscle-IC LDA decoding",
        )
        summary["muscle_lda_n_pairs"] = len(muscle_cohort["pairs"])
        summary["muscle_lda_all"] = _summarize_group_lda(muscle_cohort, bf_mus_all, bin_centers)
        for k, _ in DECODING_PANELS:
            npz_payload[f"muscle_all_{k}"] = muscle_cohort["all"][k]
            npz_payload[f"muscle_bf_all_{k}"] = bf_mus_all[k]

    rsa_cohort = load_rsa_cohort(pair_ids)
    if rsa_cohort["pairs"]:
        bf_rsa = plot_group_rsa(rsa_cohort, bin_centers, out_dir)
        summary["rsa_n_pairs"] = len(rsa_cohort["pairs"])
        summary["rsa_all"] = {}
        for tag, arr in (("current", rsa_cohort["all_curr"]), ("previous", rsa_cohort["all_prev"])):
            summary["rsa_all"][tag] = {}
            for m_idx, name in enumerate(rsa_cohort["model_names"]):
                mean, _ = _mean_sem(arr[:, m_idx, :])
                peak_idx = int(np.argmax(mean))
                bf = bf_rsa[tag[:4]][name]
                summary["rsa_all"][tag][name] = {
                    "peak_rho": round(float(mean[peak_idx]), 3),
                    "peak_time_s": round(float(bin_centers[peak_idx]), 3),
                    "n_bins_bf_ge_3": int(np.sum(np.isfinite(bf) & (bf >= 3.0))),
                    "n_bins_bf_ge_10": int(np.sum(np.isfinite(bf) & (bf >= 10.0))),
                }
        npz_payload["rsa_all_curr"] = rsa_cohort["all_curr"]
        npz_payload["rsa_all_prev"] = rsa_cohort["all_prev"]
        npz_payload["rsa_win_curr"] = rsa_cohort["win_curr"]
        npz_payload["rsa_lose_curr"] = rsa_cohort["lose_curr"]
        npz_payload["rsa_win_prev"] = rsa_cohort["win_prev"]
        npz_payload["rsa_lose_prev"] = rsa_cohort["lose_prev"]

    np.savez_compressed(out_dir / "group_results.npz", **npz_payload)
    save_json(summary, out_dir / "group_summary.json")
    print(f"[group] Saved group figures and summary to {out_dir}")
    return summary
