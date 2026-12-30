import html
import json

import matplotlib.pyplot as plt
import mne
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
        p_dir = config.get_player_deriv_dir(pair_id, player)
        qc1 = load_json(p_dir / "01_split_qc.json")
        qc2_path = p_dir / "02_ica_qc.json"
        qc3 = load_json(p_dir / "03_decode_qc.json")
        qc4_path = p_dir / "04_rsa_qc.json"

        qc2 = load_json(qc2_path) if qc2_path.exists() else None
        qc4 = load_json(qc4_path) if qc4_path.exists() else None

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
    inputs = [
        folder / "01_split_qc.json",
        folder / "02_ica_qc.json",
        folder / "03_decode_qc.json",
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
    return "Excluded components and ICLabel probabilities" in path.read_text("utf8")


def run(pair_id, player, force=False):
    """Put the player's quality checks and plots in an HTML report."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    fig_dir = config.get_fig_dir(pair_id, player)
    out_html = p_dir / f"{pair_id}_{player}_report.html"
    if not force and is_cached(pair_id, player):
        print(f"[report] Skipping {pair_id}/{player} (cached).")
        return out_html

    report_inputs(pair_id, player)
    print(f"[report] Building HTML report for {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        rep = mne.Report(title=f"Team Zugvoegel RPS EEG report ({pair_id}, {player})")

        json_sections = (
            (p_dir / "01_split_qc.json", "01 Split QC", "01_Split"),
            (p_dir / "02_ica_qc.json", "02 ICA QC", "02_ICA"),
            (p_dir / "03_decode_qc.json", "03 LDA summary", "03_ERPs_and_LDA"),
            (p_dir / "04_rsa_qc.json", "04 RSA summary", "04_Extended_RSA"),
        )
        for path, title, section in json_sections:
            if path.exists():
                rep.add_html(_json_to_html(title, load_json(path)), title=title, section=section)

        split_fig = config.get_pair_deriv_dir(pair_id) / f"{pair_id}_01_split_qc.png"
        if split_fig.exists():
            rep.add_image(split_fig, title="Channel split and PSD", section="01_Split")

        excluded = excluded_components(p_dir, f"{pair_id}_{player}")
        table = "No components excluded." if excluded.empty else excluded.to_html(index=False)
        rep.add_html(table, title="Excluded components and ICLabel probabilities", section="02_ICA")

        figure_sections = (
            ("02_psd_before_after_ica.png", "PSD before vs. after eye ICA", "02_ICA"),
            ("02_ica_components_top20.png", "JAMICA top 20 components", "02_ICA"),
            ("02_ica_channels_before_after.png", "EEG overlay before vs. after ICA", "02_ICA"),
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

        for name in excluded.component:
            ic_idx = int(name.removeprefix("ICA"))
            prop_fig = fig_dir / f"02_ica_properties_IC{ic_idx:03d}.png"
            if prop_fig.exists():
                rep.add_image(prop_fig, title=f"Excluded component {prop_fig.stem}", section="02_ICA")

        rep.save(out_html, overwrite=True, open_browser=False)

    print(f"[report] Saved {out_html}")
    return out_html


def save_ica_diagnostics(pair_id, player, raw_before, raw_after, raw_ica, ica, excluded, events_df):
    """Save PSD, component topographies, excluded-IC properties, and MNE overlay plots."""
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

    tmin_s = float(events_df["onset"].iloc[5])
    tmax_s = min(tmin_s + 5.0, float(raw_before.times[-1]))
    overlay_fig = ica.plot_overlay(
        raw_before, exclude=excluded, picks="eeg", start=tmin_s, stop=tmax_s, show=False, verbose=False
    )
    overlay_fig.savefig(fig_dir / "02_ica_channels_before_after.png", dpi=150)
    plt.close(overlay_fig)
