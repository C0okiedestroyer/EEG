import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.stats import cauchy, nct, t as student_t

import config
from pipeline import last_result, rsa
from pipeline.decode import DECODING_PANELS, LDA_VERSIONS
from pipeline.utils import add_phase_shading, load_events, save_json, save_npz, summarize_match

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


def load_per_player(pair_ids, suffix):
    """Load one result file per player for analyses that do not split pairs into Winners and Losers."""
    paths = [config.get_player_deriv_dir(p, q) / f"{p}_{q}_{suffix}.npz" for p in pair_ids for q in config.PLAYERS]
    return [dict(np.load(path)) for path in paths]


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
    for row_idx, (label, bf_vals) in enumerate(bf_rows):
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


def plot_group_rsa(rsa_results, out_path):
    """Plot what makes two kinds of round alike over time, next to the three model RDMs."""
    names = [str(name) for name in rsa_results[0]["model_names"]]
    colors = ("#1565c0", "#c62828", "#2e7d32")
    centers = config.get_bin_centers()
    scores = np.array([r["scores"] for r in rsa_results])

    fig = plt.figure(figsize=(13, 7.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 3.2], wspace=0.2)
    left = grid[0].subgridspec(3, 1, hspace=0.5)
    for idx, (name, model) in enumerate(rsa.build_model_rdms().items()):
        ax = fig.add_subplot(left[idx])
        square = np.zeros((len(rsa.STATES), len(rsa.STATES)))
        for (i, j), value in zip(rsa.STATE_PAIRS, model):
            square[i, j] = square[j, i] = value
        ax.imshow(square, cmap="Greys_r")
        ax.set_xticks(range(len(rsa.STATES)), rsa.STATES, rotation=90, fontsize=7)
        ax.set_yticks(range(len(rsa.STATES)), rsa.STATES, fontsize=7)
        ax.set_title(f"Model: {name} (black = same)", fontsize=9, color=colors[idx])

    right = grid[1].subgridspec(2, 1, height_ratios=[3.6, 1], hspace=0.06)
    ax = fig.add_subplot(right[0])
    ax_bf = fig.add_subplot(right[1], sharex=ax)
    add_phase_shading(ax)
    ax.axhline(0.0, color="black", ls=":", lw=1.0)
    bf_rows = []
    for idx, name in enumerate(names):
        mean, sem = _mean_sem(scores[:, idx])
        ax.fill_between(centers, mean - sem, mean + sem, color=colors[idx], alpha=0.18)
        ax.plot(centers, mean, "o-", lw=2.0, ms=4.0, color=colors[idx], label=f"Same {name.lower()}")
        bf_rows.append((name.split()[0], compute_bf_timecourse(scores[:, idx])))
    ax.set_ylabel("Extra pattern correlation\ncompared with rounds that share nothing")
    ax.tick_params(labelbottom=False)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)
    _plot_bf_strip(ax_bf, centers, bf_rows)
    ax_bf.set_xlabel("Time in trial (s)")
    fig.suptitle(
        f"Group RSA (n={len(scores)} players; blue BF >= 3/10 for H1, orange BF <= 1/3 or 1/10 for H0)", fontsize=11.5, y=0.96
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dict(zip(names, (bf for _, bf in bf_rows))), scores


def plot_group_last_result(results, out_path):
    """Plot win against loss decoding from the result on screen to the end of the next decision."""
    centers = (np.arange(last_result.N_BINS) + 0.5) * config.BIN_WIDTH_SEC
    real = np.array([r["accuracy"] for r in results], dtype=float)
    shuffled = np.array([r["accuracy_shuffled"] for r in results], dtype=float)
    bf = compute_bf_timecourse(real, mu0=last_result.CHANCE)

    fig, (ax, ax_bf) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[5, 1], gridspec_kw={"hspace": 0.06})
    for axis in (ax, ax_bf):
        axis.axvspan(0, 1, color="#f3e5f5")
        axis.axvspan(1, 3, color="#fff3e0")
        axis.grid(alpha=0.25)
    ax.axhline(last_result.CHANCE, color="black", ls=":", lw=1.1, label="Chance (50%)")
    for curves, color, label in ((real, "#1565c0", "Win or loss"), (shuffled, "#757575", "Shuffled labels")):
        mean, sem = _mean_sem(curves)
        ax.fill_between(centers, mean - sem, mean + sem, color=color, alpha=0.2)
        ax.plot(centers, mean, "o-", color=color, lw=2.0, ms=4.0, label=label)
    for x, text in ((0.5, "Feedback"), (2.0, "Next decision")):
        ax.text(x, 0.96, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    ax.set_ylabel("2-class accuracy (%)")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9), fontsize=9)
    ax_bf.scatter(centers, np.zeros(len(centers)), c=_bf_dot_colors(bf), s=28)
    ax_bf.set_yticks([0], ["BF > ch."], fontsize=8)
    ax_bf.set_xlim(0, 3)
    ax_bf.set_xlabel("Time since the result appeared (s)")
    fig.suptitle(f"Did the player win or lose? Draws left out, tested on held-out blocks (n={len(real)} players)", fontsize=11.5)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return bf, real


def _summarize_group_lda(cohort, bf_all, bin_centers):
    """Build a compact JSON summary of group peak accuracy and BF10 counts per target."""
    out = {}
    for key, _ in DECODING_PANELS:
        mean, _ = _mean_sem(cohort["all"][key])
        peak_idx = int(np.argmax(mean))
        bf = bf_all[key]
        phase_means = {
            "decision_pct": mean[: config.N_BINS_DECISION],
            "response_pct": mean[config.N_BINS_DECISION : -config.N_BINS_FEEDBACK],
            "feedback_pct": mean[-config.N_BINS_FEEDBACK :],
        }
        out[key] = {
            **{phase: round(float(values.mean()), 2) for phase, values in phase_means.items()},
            "peak_pct": round(float(mean[peak_idx]), 2),
            "peak_time_s": round(float(bin_centers[peak_idx]), 3),
            "n_bins_bf_ge_3": int(np.sum(np.isfinite(bf) & (bf >= 3.0))),
            "n_bins_bf_ge_10": int(np.sum(np.isfinite(bf) & (bf >= 10.0))),
        }
    return out


def run(pair_ids=config.ALL_VALID_PAIRS):
    """Average every analysis across players, add Bayes factors, and save the group figures and numbers."""
    out_dir = config.get_group_deriv_dir(create=True)
    bin_centers = config.get_bin_centers()
    summary = {"pairs": list(pair_ids), "n_players": 2 * len(pair_ids), "lda": {}}
    arrays = {"bin_centers": bin_centers, "pairs": np.array(pair_ids)}

    versions = [(suffix, label) for suffix, label, *_ in LDA_VERSIONS] + [("muscle_lda_decoding", "muscle components only")]
    for suffix, label in versions:
        cohort = load_lda_cohort(pair_ids, npz_suffix=suffix)
        bf_all = plot_group_all_lda(cohort, bin_centers, out_dir / f"group_{suffix}.png", f"Group LDA decoding, {label}")
        summary["lda"][label] = {"n_pairs": len(cohort["pairs"]), **_summarize_group_lda(cohort, bf_all, bin_centers)}
        for key, _ in DECODING_PANELS:
            arrays[f"{suffix}/{key}"] = cohort["all"][key]
            arrays[f"{suffix}/{key}_bf"] = bf_all[key]
        if suffix == "lda_decoding":
            plot_group_winner_vs_loser_lda(cohort, bin_centers, out_dir / "group_winner_vs_loser_lda.png")

    bf_rsa, scores = plot_group_rsa(load_per_player(pair_ids, "rsa"), out_dir / "group_rsa.png")
    summary["rsa"] = {
        name: {
            "peak": round(float(scores[:, idx].mean(axis=0).max()), 3),
            "peak_time_s": float(bin_centers[scores[:, idx].mean(axis=0).argmax()]),
            "n_bins_bf_ge_10": int((bf >= 10).sum()),
        }
        for idx, (name, bf) in enumerate(bf_rsa.items())
    }
    arrays["rsa/scores"] = scores

    results = load_per_player(pair_ids, "last_result")
    bf, accuracy = plot_group_last_result(results, out_dir / "group_last_result.png")
    decision = accuracy[:, config.N_BINS_FEEDBACK :].mean(axis=1)
    summary["last_result"] = {
        "feedback_pct": round(float(accuracy[:, : config.N_BINS_FEEDBACK].mean()), 2),
        "next_decision_pct": round(float(decision.mean()), 2),
        "next_decision_bf": float(f"{bayes_factor_1sample(decision, last_result.CHANCE):.3g}"),
        "n_wins": int(sum(r["n_wins"] for r in results)),
        "n_losses": int(sum(r["n_losses"] for r in results)),
    }
    arrays["last_result/accuracy"] = accuracy
    arrays["last_result/bf"] = bf

    save_npz(out_dir / "group_results.npz", **arrays)
    save_json(summary, out_dir / "group_summary.json")
    print(f"[group] Saved group figures and summary to {out_dir}")
    return summary
