import html
import json

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config
from pipeline import decode, rsa
from pipeline.utils import cache_reason, load_events, load_json, power_to_db_uv, summarize_match


def _json_to_html(title, data):
    """Format a JSON-serializable object as an HTML heading and code block."""
    pretty = html.escape(json.dumps(data, indent=2))
    return (
        f"<h4>{html.escape(title)}</h4>"
        f"<pre style='background:#f6f8fa;padding:10px;border-radius:6px;'>{pretty}</pre>"
    )


def excluded_components(folder, stem):
    """The JSON may have been edited after ICLabel suggested blink components."""
    indices = load_json(folder / f"{stem}_ica_exclude.json")["exclude"]
    labels = pd.read_csv(folder / f"{stem}_ica_labels.csv").set_index("component")
    names = [f"ICA{i:03d}" for i in indices]
    if not set(names) <= set(labels.index):
        raise ValueError(f"Missing labels for an excluded component in {stem}")
    return labels.loc[names, ["predicted_label", "probability"]].reset_index()


def build_pair_summary(pair_id):
    """Build a summary table of QC, LDA, and RSA peaks for both players."""
    match = summarize_match(load_events(pair_id))
    rows = []
    for player in config.PLAYERS:
        split_dir = config.get_split_player_dir(pair_id, player)
        p_dir = config.get_player_deriv_dir(pair_id, player)
        qc1 = load_json(split_dir / "01_split_qc.json")
        qc2_path = p_dir / "02_ica_qc.json"
        qc3 = load_json(p_dir / "03_decode_qc.json")
        qc4_path = p_dir / "04_rsa_qc.json"

        qc2 = load_json(qc2_path) if (not config.AUTHOR_MODE and qc2_path.exists()) else None
        qc4 = load_json(qc4_path) if (not config.AUTHOR_MODE and qc4_path.exists()) else None

        own_lda = qc3["peak_accuracy_pct"]["own_resp"]
        opp_lda = qc3["peak_accuracy_pct"]["opp_resp"]
        muscle_own = qc3.get("muscle_peak_accuracy_pct", {}).get("own_resp")
        own_rsa = qc4["current_trial_summary"]["Own Move"] if qc4 else None

        wins = match["p1_wins"] if player == "player1" else match["p2_wins"]
        rows.append(
            {
                "Player": player,
                "Match Role": f"{match['roles'][player]} ({wins} wins)",
                "BioSemi Box": qc1["biosemi_box"],
                "Bads Fixed": (
                    ", ".join(qc2["bads_interpolated_before_car"]) or "None"
                    if qc2 is not None
                    else (", ".join(qc1["bads_from_participants_tsv"]) or "None")
                ),
                "Eye ICs Removed": str(qc2["excluded_eye_components"]) if qc2 is not None else "N/A",
                "Peak Own LDA": f"{own_lda['peak_pct']}% at {own_lda['peak_time_s']} s",
                "Peak Opp LDA": f"{opp_lda['peak_pct']}% at {opp_lda['peak_time_s']} s",
                "Peak Muscle LDA": f"{muscle_own['peak_pct']}% at {muscle_own['peak_time_s']} s" if muscle_own else "N/A",
                "Peak Own RSA (rho)": f"{own_rsa['peak_rho']} at {own_rsa['peak_time_s']} s" if own_rsa else "N/A",
                "HTML Report": str(p_dir / f"{pair_id}_{player}_report.html"),
            }
        )
    return pd.DataFrame(rows)


def report_inputs(pair, player):
    folder = config.get_player_deriv_dir(pair, player)
    issue = decode.cache_issue(pair, player)
    if issue:
        raise ValueError(issue)
    inputs = [config.get_split_player_dir(pair, player) / "01_split_qc.json", folder / "03_decode_qc.json"]
    if not config.AUTHOR_MODE:
        inputs += [
            folder / "02_ica_qc.json",
            folder / f"{pair}_{player}_ica_exclude.json",
            folder / f"{pair}_{player}_ica_labels.csv",
        ]
        if (folder / "04_rsa_qc.json").exists() or (folder / f"{pair}_{player}_rsa_results.npz").exists():
            issue = rsa.cache_issue(pair, player)
            if issue:
                raise ValueError(f"Run RSA first. {issue}")
            inputs.append(folder / "04_rsa_qc.json")
    return inputs


def is_cached(pair_id, player):
    folder = config.get_player_deriv_dir(pair_id, player)
    try:
        inputs = report_inputs(pair_id, player)
    except ValueError:
        return False
    path = folder / f"{pair_id}_{player}_report.html"
    if cache_reason(inputs, [path]):
        return False
    # Older reports showed only the first 15 labels.
    return config.AUTHOR_MODE or "Excluded components and ICLabel probabilities" in path.read_text("utf8")


def run(pair_id, player, force=False):
    """Put the player's quality checks and plots in an HTML report."""
    split_dir = config.get_split_player_dir(pair_id, player)
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    fig_dir = config.get_fig_dir(pair_id, player)
    out_html = p_dir / f"{pair_id}_{player}_report.html"
    if not force and is_cached(pair_id, player):
        print(f"[report] Skipping {pair_id}/{player} (cached).")
        return out_html

    report_inputs(pair_id, player)
    print(f"[report] Building HTML report for {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        mode = "Moerel paper reconstruction" if config.AUTHOR_MODE else "Team Zugvoegel"
        rep = mne.Report(title=f"{mode} RPS EEG report ({pair_id}, {player})")

        json_sections = (
            (split_dir / "01_split_qc.json", "01 Split QC", "01_Split"),
            (p_dir / "02_ica_qc.json", "02 ICA QC", "02_ICA"),
            (p_dir / "03_decode_qc.json", "03 LDA summary", "03_ERPs_and_LDA"),
            (p_dir / "04_rsa_qc.json", "04 RSA summary", "04_Extended_RSA"),
        )
        for path, title, section in json_sections:
            if path.exists():
                rep.add_html(_json_to_html(title, load_json(path)), title=title, section=section)

        split_fig = config.get_split_pair_dir(pair_id) / f"{pair_id}_01_split_qc.png"
        if split_fig.exists():
            rep.add_image(split_fig, title="Channel split and PSD", section="01_Split")

        if not config.AUTHOR_MODE:
            excluded = excluded_components(p_dir, f"{pair_id}_{player}")
            table = "No components excluded." if excluded.empty else excluded.to_html(index=False)
            rep.add_html(table, title="Excluded components and ICLabel probabilities", section="02_ICA")

        figure_sections = (
            ("02_psd_before_after_ica.png", "PSD before vs. after eye ICA", "02_ICA"),
            ("02_ica_components_top20.png", "JAMICA top 20 components", "02_ICA"),
            ("02_ica_channels_before_after.png", "Stacked channels before vs. after ICA", "02_ICA"),
            ("03_erps_Oz.png", "Phase-locked ERPs at Oz", "03_ERPs_and_LDA"),
            ("03_response_topomaps.png", "Response scalp topographies", "03_ERPs_and_LDA"),
            ("03_lda_decoding.png", "Regularized LDA decoding", "03_ERPs_and_LDA"),
            ("03_muscle_lda_decoding.png", "Muscle-IC control LDA decoding", "03_ERPs_and_LDA"),
            ("04_rsa_timecourse.png", "Time-resolved RSA", "04_Extended_RSA"),
            ("04_rsa_rdms.png", "Model and neural RDMs", "04_Extended_RSA"),
        )
        for fname, title, section in figure_sections:
            fpath = fig_dir / fname
            if fpath.exists():
                rep.add_image(fpath, title=title, section=section)

        if not config.AUTHOR_MODE:
            for name in excluded.component:
                ic_idx = int(name.removeprefix("ICA"))
                prop_fig = fig_dir / f"02_ica_properties_IC{int(ic_idx):03d}.png"
                if prop_fig.exists():
                    rep.add_image(prop_fig, title=f"Excluded component {prop_fig.stem}", section="02_ICA")

        rep.save(out_html, overwrite=True, open_browser=False)

    print(f"[report] Saved {out_html}")
    return out_html


def find_blink_window(raw_before, raw_after, events_df):
    """Pick the 5 s trial window where eye-ICA removed the strongest frontal blink."""
    sfreq = float(raw_before.info["sfreq"])
    n_win = int(round(5.0 * sfreq))
    frontal = [ch for ch in ("Fp1", "Fp2", "AF7", "AF8", "Fpz") if ch in raw_before.ch_names]
    data_b = raw_before.get_data(picks=frontal) * 1e6
    data_a = raw_after.get_data(picks=frontal) * 1e6

    best_score, best_onset, best_trial = -1.0, float(events_df["onset"].iloc[5]), 6
    for row in events_df.itertuples(index=False):
        s0 = int(round(float(row.onset) * sfreq))
        s1 = s0 + n_win
        if s0 < 0 or s1 > raw_before.n_times:
            continue
        seg_b = data_b[:, s0:s1] - np.median(data_b[:, s0:s1], axis=1, keepdims=True)
        seg_a = data_a[:, s0:s1] - np.median(data_a[:, s0:s1], axis=1, keepdims=True)
        if np.percentile(np.abs(seg_a), 99) >= 180.0:
            continue
        score = float(np.abs(seg_b - seg_a).mean())
        if score > best_score:
            best_score = score
            best_onset = float(row.onset)
            best_trial = int(row.trial_num)
    return best_onset, best_trial


def plot_channel_overlay(pair_id, player, raw_before, raw_after, excluded, events_df, out_path):
    """Plot stacked frontal, Cz, and Oz traces before and after ICA in one 5 s window."""
    overlay_channels = (
        "Fp1", "AF7", "AF3", "F1", "F3", "F7",
        "Fpz", "Fp2", "AF8", "AF4", "F2", "F4", "F8",
        "Cz", "Oz",
    )
    picks = [ch for ch in overlay_channels if ch in raw_before.ch_names]
    sfreq = float(raw_before.info["sfreq"])

    if excluded:
        tmin_s, trial_num = find_blink_window(raw_before, raw_after, events_df)
    else:
        tmin_s = float(events_df["onset"].iloc[5])
        trial_num = int(events_df["trial_num"].iloc[5])

    s0 = int(round(tmin_s * sfreq))
    s1 = min(s0 + int(round(5.0 * sfreq)), raw_before.n_times)
    times = np.arange(s1 - s0) / sfreq

    before_uv = raw_before.get_data(picks=picks, start=s0, stop=s1) * 1e6
    after_uv = raw_after.get_data(picks=picks, start=s0, stop=s1) * 1e6
    before_uv -= np.median(before_uv, axis=1, keepdims=True)
    after_uv -= np.median(after_uv, axis=1, keepdims=True)

    y_offsets = np.arange(len(picks) - 1, -1, -1) * 100.0

    fig, ax = plt.subplots(figsize=(12, 7.5))
    for i, y0 in enumerate(y_offsets):
        ax.plot(times, before_uv[i] + y0, color="#141b4d", lw=0.95, label="Before ICA (CAR)" if i == 0 else None)
        ax.plot(times, after_uv[i] + y0, color="#e53935", lw=0.95, alpha=0.9, label=f"After JAMICA (excluded {excluded})" if i == 0 else None)

    ax.set_yticks(y_offsets)
    ax.set_yticklabels(picks, fontsize=9)
    ax.set_xlim(0.0, times[-1])
    ax.set_xlabel("Time in window (s)")
    ax.set_ylabel("EEG channel (100 uV spacing)")
    ax.grid(axis="x", color="gray", ls=":", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False)
    fig.suptitle(f"{pair_id} {player} before vs. after JAMICA (trial {trial_num}, {tmin_s:.1f} to {tmin_s + 5.0:.1f} s)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_ica_diagnostics(pair_id, player, raw_before, raw_after, raw_ica, ica, excluded, events_df):
    """Save PSD, component topographies, excluded-IC properties, and channel overlay plots."""
    fig_dir = config.get_fig_dir(pair_id, player, create=True)

    tmin = max(0.0, float(events_df["onset"].min()) - 2.0)
    tmax = min(float(raw_before.times[-1]), float(events_df["onset"].max()) + 6.0)
    psd_b = raw_before.compute_psd(fmin=0.5, fmax=60.0, tmin=tmin, tmax=tmax, verbose=False)
    psd_a = raw_after.compute_psd(fmin=0.5, fmax=60.0, tmin=tmin, tmax=tmax, verbose=False)
    pb_data, freqs = psd_b.get_data(return_freqs=True)
    pa_data, _ = psd_a.get_data(return_freqs=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(freqs, power_to_db_uv(pb_data.mean(axis=0)), label="Before ICA (CAR)", lw=1.8)
    ax.plot(freqs, power_to_db_uv(pa_data.mean(axis=0)), label=f"After JAMICA (excluded {excluded})", lw=1.8)
    ax.axvline(config.LINE_FREQ, color="gray", ls="--", lw=1.0, alpha=0.6, label=f"{int(config.LINE_FREQ)} Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean power (dB re 1 uV^2/Hz)")
    ax.set_title(f"{pair_id} {player} PSD before vs. after eye ICA")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_psd_before_after_ica.png", dpi=150)
    plt.close(fig)

    figs_comp = ica.plot_components(picks=list(range(min(20, ica.n_components_))), show=False)
    fig_comp = figs_comp[0] if isinstance(figs_comp, list) else figs_comp
    fig_comp.savefig(fig_dir / "02_ica_components_top20.png", dpi=150)
    plt.close(fig_comp)

    for old_fig in fig_dir.glob("02_ica_properties_IC*.png"):
        old_fig.unlink()

    if excluded:
        for ic_idx, pfig in zip(excluded, ica.plot_properties(raw_ica, picks=excluded, show=False)):
            pfig.savefig(fig_dir / f"02_ica_properties_IC{ic_idx:03d}.png", dpi=150)
            plt.close(pfig)

    plot_channel_overlay(pair_id, player, raw_before, raw_after, excluded, events_df, fig_dir / "02_ica_channels_before_after.png")
