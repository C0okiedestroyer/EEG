"""Sanity check figures across all players, drawn from the results that checks.py saved."""

import matplotlib.pyplot as plt
import mne
import numpy as np

import config
from pipeline import decode
from pipeline.checks import SHUFFLE_TARGETS
from pipeline.group import CHANCE_PCT
from pipeline.utils import add_phase_shading, load_json, save_json


def _load_all(pair_ids, suffix):
    """Load one result file per player, in the order player 1 and player 2 of every pair."""
    players = [(pair_id, player) for pair_id in pair_ids for player in config.PLAYERS]
    files = [config.get_player_deriv_dir(p, q) / f"{p}_{q}_{suffix}.npz" for p, q in players]
    return players, [dict(np.load(path)) for path in files]


def _plot_mean(ax, x, curves, color, label):
    """Draw the mean across players with one standard error."""
    mean, sem = curves.mean(axis=0), curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
    ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
    ax.plot(x, mean, color=color, lw=1.8, label=label)


def plot_shuffled(pair_ids, out_path):
    """Compare every LDA version with the same LDA on shuffled moves, which has to stay at chance."""
    _, checks = _load_all(pair_ids, "checks")
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True, sharey=True)
    for col, (suffix, version, *_) in enumerate(decode.LDA_VERSIONS):
        _, real = _load_all(pair_ids, suffix)
        for ax, (key, title) in zip(axes[:, col], zip(SHUFFLE_TARGETS, ("Own move", "Opponent move"))):
            add_phase_shading(ax)
            ax.axhline(CHANCE_PCT, color="black", ls=":", lw=1)
            shuffled = np.array([c[f"shuffled/{version}/{key}"] for c in checks])
            _plot_mean(ax, config.get_bin_centers(), np.array([r[f"{key}_mean"] for r in real]), "#1565c0", "Real moves")
            _plot_mean(ax, config.get_bin_centers(), shuffled, "#757575", "Shuffled moves")
            ax.set_title(f"{title}, {version}", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Time in trial (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("3-class accuracy (%)")
    axes[0, 0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"Does the LDA stay at chance without real information? (n={len(checks)} players)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cleaning_effect(pair_ids, out_path):
    """Compare the LDA on our cleaned data with the same LDA on data prepared as in the paper."""
    _, checks = _load_all(pair_ids, "checks")
    _, real = _load_all(pair_ids, "lda_decoding")
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, decode.DECODING_PANELS):
        add_phase_shading(ax)
        ax.axhline(CHANCE_PCT, color="black", ls=":", lw=1)
        _plot_mean(ax, config.get_bin_centers(), np.array([c[f"uncleaned/{key}"] for c in checks]), "#e65100", "As in the paper")
        _plot_mean(ax, config.get_bin_centers(), np.array([r[f"{key}_mean"] for r in real]), "#1565c0", "With notch and eye ICA")
        ax.set_title(title)
        ax.set_xlabel("Time in trial (s)")
    axes[0].set_ylabel("3-class accuracy (%)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"What does our cleaning change? (n={len(checks)} players)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_erps(pair_ids, out_path):
    """Draw the average response to each phase at two electrodes and as scalp maps."""
    players, checks = _load_all(pair_ids, "checks")
    first = config.get_player_deriv_dir(*players[0]) / f"{'_'.join(players[0])}_clean_raw.fif"
    info = mne.pick_info(mne.io.read_info(first, verbose="ERROR"), np.arange(64))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for col, phase in enumerate(("decision", "response", "feedback")):
        times = checks[0][f"times/{phase}"]
        erps = np.array([c[f"erp/{phase}"] for c in checks])
        ax = axes[0, col]
        for channel, color in (("Oz", "#1565c0"), ("Pz", "#c62828")):
            _plot_mean(ax, times, erps[:, info.ch_names.index(channel)], color, channel)
        ax.axvline(0, color="gray", ls=":")
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_title(phase.capitalize())
        ax.set_xlabel("Time from phase onset (s)")
        # The map shows the moment of the strongest response in the first half second.
        mean = erps.mean(axis=0)
        early = (times > 0) & (times <= 0.5)
        peak = np.flatnonzero(early)[mean.std(axis=0)[early].argmax()]
        im, _ = mne.viz.plot_topomap(mean[:, peak], info, axes=axes[1, col], show=False)
        fig.colorbar(im, ax=axes[1, col], shrink=0.7, label="uV")
        axes[1, col].set_title(f"{times[peak] * 1000:.0f} ms after {phase} onset")
    axes[0, 0].set_ylabel("Amplitude (uV)")
    axes[0, 0].legend()
    fig.suptitle(f"Average ERPs, baseline -200 to 0 ms (n={len(checks)} players)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eye_components(pair_ids, out_path):
    """Draw every component we removed, so all of them can be checked for the typical blink pattern."""
    maps = []
    for pair_id in pair_ids:
        for player in config.PLAYERS:
            p_dir = config.get_player_deriv_dir(pair_id, player)
            ica = mne.preprocessing.read_ica(p_dir / f"{pair_id}_{player}-ica.fif", verbose="ERROR")
            for idx in load_json(p_dir / f"{pair_id}_{player}_ica_exclude.json")["exclude"]:
                maps.append((f"{pair_id[4:]}/{player[-1]} IC{idx}", ica.get_components()[:, idx], ica.info))
    n_cols = 14
    n_rows = int(np.ceil(len(maps) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.2, n_rows * 1.35), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, values, info) in zip(axes.flat, maps):
        # The sign of an ICA component is arbitrary. We flip the maps so the strongest channel is positive.
        mne.viz.plot_topomap(values * np.sign(values[np.abs(values).argmax()]), info, axes=ax, show=False, contours=0)
        ax.set_title(title, fontsize=7)
    fig.suptitle(f"All {len(maps)} removed eye components (pair/player)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize_noise(pair_ids, out_path):
    """Draw blink size before and after the ICA and how well ERPs from odd and even rounds agree."""
    players, checks = _load_all(pair_ids, "checks")
    info = mne.channels.make_standard_montage("biosemi64").ch_names
    before, after, all_channels = (
        np.array([np.median(c[key]) for c in checks]) for key in ("blink_range_before", "blink_range_after", "range_after")
    )
    oz, agreement = info.index("Oz"), {}
    for phase in ("decision", "response", "feedback"):
        window = (checks[0][f"times/{phase}"] >= 0) & (checks[0][f"times/{phase}"] <= 0.5)
        agreement[phase] = np.array(
            [np.corrcoef(c[f"erp_odd/{phase}"][oz, window], c[f"erp_even/{phase}"][oz, window])[0, 1] for c in checks]
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot([0, 1], np.array([before, after]), color="#90a4ae", lw=0.8, alpha=0.7)
    axes[0].boxplot([before, after, all_channels], positions=[0, 1, 2], widths=0.25, showfliers=True)
    axes[0].set_xticks([0, 1, 2], ["Fp1/Fp2\nbefore ICA", "Fp1/Fp2\nafter ICA", "All channels\nafter ICA"])
    axes[0].set_ylabel("Typical range within 2 s (uV)")
    axes[0].set_title("Size of blinks and remaining signal")
    axes[1].boxplot(list(agreement.values()), widths=0.4)
    axes[1].set_xticks([1, 2, 3], [name.capitalize() for name in agreement])
    axes[1].set_ylabel("Correlation at Oz")
    axes[1].set_title("Do ERPs from odd and even rounds agree?")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"How noisy are the data? (one value per player, n={len(checks)})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {
        "blink_range_uv_before": round(float(np.median(before)), 1),
        "blink_range_uv_after": round(float(np.median(after)), 1),
        "all_channels_range_uv_after": round(float(np.median(all_channels)), 1),
        "rounds_above_150_uv_pct": round(float(np.mean([(c["max_range_after"] > 150).mean() for c in checks]) * 100), 1),
        "odd_even_erp_correlation": {phase: round(float(np.median(r)), 2) for phase, r in agreement.items()},
        "players_with_correlation_below_0.5": sorted(
            {"/".join(players[i]) for r in agreement.values() for i in np.flatnonzero(r < 0.5)}
        ),
    }


def run(pair_ids=config.ALL_VALID_PAIRS):
    """Draw all sanity check figures and save the noise measures."""
    out_dir = config.get_group_deriv_dir(create=True)
    plot_shuffled(pair_ids, out_dir / "check_shuffled_moves.png")
    plot_cleaning_effect(pair_ids, out_dir / "check_cleaning_effect.png")
    plot_erps(pair_ids, out_dir / "check_erps.png")
    plot_eye_components(pair_ids, out_dir / "check_eye_components.png")
    noise = summarize_noise(pair_ids, out_dir / "check_noise.png")
    save_json(noise, out_dir / "check_noise.json")
    return noise
