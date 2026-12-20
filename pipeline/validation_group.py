"""Report phase means and paired contrasts using the dyad as the sampling unit."""

import config
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from pipeline import features, group, validation as v
from pipeline.group import CHANCE_PCT, bayes_factor_1sample
from pipeline.utils import load_events, summarize_match

PHASES = {"Decision": slice(0, 8), "Response": slice(8, 16), "Feedback": slice(16, 20)}
LABELS = {"own_resp": "Own move", "opp_resp": "Opponent move",
          "own_prev_resp": "Previous own move", "opp_prev_resp": "Previous opponent move",
          "prev_outcome": "Previous outcome"}


def load_cohort(pair_ids):
    records, signs = [], []
    for pair in pair_ids:
        roles = summarize_match(load_events(pair))["roles"]
        signs.append({"Winner": 1, "Loser": -1, "Tie": np.nan}[roles["player1"]])
        for player in config.PLAYERS:
            with np.load(v.result_path(pair, player)) as data:
                record = {k: data[k] for k in data if k not in ("rows", "folds", "bin_centers")
                          and not k.startswith("counts_")}
            # Keep the original sub-bin results separate from the active Step 3.
            team = config.DERIV_ROOT / "zugvoegel"
            for folder, name in ((team / "archive_lda_v1", "team_v1"),
                                 (config.DERIV_ROOT / "moerel_author", "author_mode"),
                                 (team, "team"), (team, "team_muscle")):
                suffix = "muscle_lda_decoding" if name == "team_muscle" else "lda_decoding"
                path = folder / pair / player / f"{pair}_{player}_{suffix}.npz"
                if path.exists():
                    with np.load(path) as data:
                        if name in ("team", "team_muscle") and "own_resp_blocked" not in data:
                            continue
                        for target in v.MOVES:
                            record[f"{name}_{target}"] = data[f"{target}_mean"].astype(float)
                            if f"{target}_blocked" in data:
                                record[f"{name}_blocked_{target}"] = data[f"{target}_blocked"].astype(float)
            records.append(record)

    curves = {}
    for key in sorted(set().union(*records)):
        template = next(r[key] for r in records if key in r)
        values = [r.get(key, np.full_like(template, np.nan)) for r in records]
        curves[key] = np.stack(values).reshape(len(pair_ids), 2, -1)
    return curves, np.asarray(signs)


def phase_table(curves, signs):
    """Report accuracy vs chance and two-sided paired differences vs zero."""
    rows = []

    def add(target, window, method, values, unit="%", reference=CHANCE_PCT):
        values = values[np.isfinite(values)]
        n = len(values)
        if not n:
            return
        mean = values.mean()
        half = t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        bf = bayes_factor_1sample(values, mu0=reference, two_sided=(unit != "%"))
        rows.append(dict(target=target, window=window, measure=method, unit=unit,
                         n_pairs=n, n_above_reference=int((values > reference).sum()),
                         mean=mean, low=mean-half, high=mean+half, bf10=bf))

    for target in (*v.MOVES, "prev_outcome"):
        # A missing muscle control excludes its whole pair, never just one member.
        methods = {k.removesuffix("_" + target): a for k, a in curves.items()
                   if k.endswith("_" + target)}
        pair = {key: a.mean(axis=1) for key, a in methods.items()}
        for name, a in pair.items():
            if name == "baseline":
                add(target, "Baseline", name, a[:, 0])
                continue
            unit = "score" if name in ("margin", "post", "subtracted") else "%"
            for phase, sl in PHASES.items():
                if a.shape[1] >= sl.stop:
                    add(target, phase, name, a[:, sl].mean(1), unit, 0 if unit == "score" else CHANCE_PCT)

        if target in v.MOVES:
            for a, b in (("team", "team_v1"), ("team", "stratified"),
                         ("team_blocked", "direct"), ("team_blocked", "split"), ("team_blocked", "pooled"),
                         ("stratified", "team_v1"), ("mixed", "pooled"), ("direct", "split"),
                         ("pooled", "direct"), ("pooled", "split")):
                if a in pair and b in pair:
                    for phase, sl in PHASES.items():
                        diff = (pair[a][:, sl] - pair[b][:, sl]).mean(1)
                        add(target, phase, f"{a} - {b}", diff, "pp", 0)
            for name in ("pooled", "muscle", "team", "team_muscle", "team_blocked", "team_muscle_blocked"):
                if name in pair:
                    add(target, "Before feedback", name, pair[name][:, :16].mean(1))

        if target in v.HISTORY:
            if "subtracted" in pair:
                add(target, "Decision", "subtracted - post",
                    (pair["subtracted"] - pair["post"]).mean(1), "score", 0)
            for window, sl in (("Decision", slice(0, 8)), ("First second", slice(0, 4)),
                               ("Second second", slice(4, 8))):
                for name in ("direct", "uncorrected"):
                    if window != "Decision":
                        add(target, window, name, pair[name][:, sl].mean(1))
                diff = (pair["direct"][:, sl] - pair["uncorrected"][:, sl]).mean(1)
                add(target, window, "direct - uncorrected", diff, "pp", 0)
            for name in ("team", "team_v1", "team_blocked", "paper", "pooled", "direct", "uncorrected"):
                if name in methods:
                    a = methods[name][:, :, :8].mean(axis=-1)
                    add(target, "Decision", name + " winner - loser",
                        signs * (a[:, 0] - a[:, 1]), "pp", 0)
    return pd.DataFrame(rows)


def _line(ax, x, pair_curves, label, color, style="-"):
    valid = pair_curves[np.isfinite(pair_curves).all(axis=1)]
    if not len(valid):
        return
    mean = valid.mean(0)
    ax.plot(x, mean, style, color=color, lw=2, label=label)
    if len(valid) > 1:
        sem = valid.std(0, ddof=1) / np.sqrt(len(valid))
        ax.fill_between(x, mean-sem, mean+sem, color=color, alpha=.10, linewidth=0)


def paper_replication(curves, signs, pair_ids, path):
    """Keep the original player-level, binwise analysis separate from paired validation."""
    times = config.get_bin_centers()
    cohort = {"pairs": pair_ids, "all": {}, "winners": {}, "losers": {}}
    pairs = np.flatnonzero(np.isfinite(signs))
    winner = (signs[pairs] < 0).astype(int)
    if not len(pairs):
        return
    for key in v.MOVES:
        a = curves[f"paper_{key}"]
        cohort["all"][key] = a.reshape(-1, len(times))
        cohort["winners"][key] = a[pairs, winner]
        cohort["losers"][key] = a[pairs, 1 - winner]
    bf = group.plot_group_all_lda(cohort, times, path / "paper_all.png", "Paper-style reconstruction")
    roles = group.plot_group_winner_vs_loser_lda(
        cohort, times, path / "paper_roles.png", "Paper-style reconstruction by match result")
    tables = []
    for key in v.MOVES:
        tables.append(pd.DataFrame({
            "target": key, "time_s": times, "mean_pct": cohort["all"][key].mean(0),
            "bf10": bf[key], "winner_pct": cohort["winners"][key].mean(0),
            "loser_pct": cohort["losers"][key].mean(0),
            **{f"bf10_{role}": values for role, values in roles[key].items()},
        }))
    pd.concat(tables).to_csv(path / "paper_bins.csv", index=False, float_format="%.9g")


def plot_results(curves, path):
    times = config.get_bin_centers()
    n = len(curves["pooled_own_resp"])
    active = "team_blocked_own_resp" in curves
    model = "team_blocked" if active else "pooled"
    control = "team_muscle_blocked" if active else "muscle"
    colors = {"split": "#64748b", "direct": "#ad5b13", model: "#006b65", control: "#904c8a"}
    names = {"split": "Unfiltered 250 ms", "direct": "Clean 250 ms",
             model: "Separable LDA" if active else "Clean pooled LDA", control: "Muscle ICs"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for ax, target in zip(axes.flat, v.MOVES):
        ax.axhline(CHANCE_PCT, color="#64748b", ls=":", lw=1.2)
        ax.axvspan(2, 4, color="#f0f3f6")
        for method, name in names.items():
            key = f"{method}_{target}"
            if key in curves:
                a = curves[key].mean(1)
                if method == control:
                    name += f" ({np.isfinite(a[:, 0]).sum()} pairs)"
                _line(ax, times, a, name, colors[method], "--" if method == control else "-")
        ax.set(title=LABELS[target], xlim=(0, 5), xticks=range(6))
        ax.grid(axis="y", alpha=.15)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Time from decision onset (s)")
    fig.suptitle(f"Does decoding generalize to held-out blocks?   |   {n} pairs", fontsize=15)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .938),
               frameon=False, ncol=4)
    fig.text(.5, .025, "Decision 0–2 s     /     Response 2–4 s (shaded)     /     Feedback 4–5 s"
             "        •        Bands show ±1 SEM across pairs. Dotted line marks chance.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .9))
    fig.savefig(path / "held_out_blocks.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex="col", sharey="row")
    for i, target in enumerate(v.HISTORY):
        top, bottom = axes[:, i]
        top.set_title(LABELS[target], pad=10)
        top.axhline(CHANCE_PCT, color="#64748b", ls=":", lw=1.2)
        bottom.axhline(0, color="#64748b", ls=":", lw=1.2)
        for ax in (top, bottom):
            ax.set(xticks=[0, .5, 1, 1.5, 2], xlim=(0, 2))
            ax.grid(axis="y", alpha=.15)
        for key, label, color in (("direct", "With subtraction", "#006b65"),
                                  ("uncorrected", "Without subtraction", "#ad5b13")):
            _line(top, times[:8], curves[f"{key}_{target}"][:, :, :8].mean(1), label, color)
        base = curves[f"baseline_{target}"].mean()
        top.text(.97, .94, f"Baseline alone   {base:.2f}%", transform=top.transAxes,
                 fontsize=9, ha="right", va="top", bbox=dict(fc="white", ec="none", alpha=.85))
        for key, label, color in (("margin", "Total", "#006b65"), ("post", "Decision", "#ad5b13"),
                                  ("subtracted", "Subtracted baseline", "#68449b")):
            _line(bottom, times[:8], curves[f"{key}_{target}"].mean(1), label, color)
        bottom.set_xlabel("Time from decision onset (s)")
    axes[0, 0].set_ylabel("Refitted LDA accuracy (%)")
    axes[1, 0].set_ylabel("Fixed LDA score margin")
    fig.suptitle(f"How much previous-game information comes from the baseline?   |   {n} pairs", fontsize=15)
    for row, y in enumerate((.943, .505)):
        fig.legend(*axes[row, 0].get_legend_handles_labels(), frameon=False, loc="upper center",
                   bbox_to_anchor=(.5, y), ncol=3)
    fig.subplots_adjust(left=.085, right=.985, bottom=.125, top=.827, hspace=.51, wspace=.12)
    fig.text(.5, .025, "Each panel uses the same held-out blocks. Total score = Decision contribution"
             " + contribution of subtracting the baseline. Bands show ±1 SEM across pairs.",
             ha="center", fontsize=9)
    fig.savefig(path / "feedback_carryover.png", dpi=150)
    plt.close(fig)


def summarize(pair_ids=config.ALL_VALID_PAIRS):
    if not pair_ids or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Provide unique pair IDs.")
    curves, signs = load_cohort(pair_ids)
    table = phase_table(curves, signs)
    path = features.output_dir()
    np.savez_compressed(path / "curves.npz", pairs=pair_ids, bin_centers=config.get_bin_centers(),
                        winner_sign=signs, **curves)
    table.to_csv(path / "phase_summary.csv", index=False, float_format="%.9g")
    paper_replication(curves, signs, pair_ids, path)
    plot_results(curves, path)
    print(f"[validation] Saved {len(pair_ids)} pairs to {path}")
    return table
