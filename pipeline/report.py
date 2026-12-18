import html
import json

import mne
import pandas as pd

import config
from pipeline.utils import load_events, load_json, summarize_match


def _json_to_html(title, data):
    """Format a JSON-serializable object as an HTML heading and code block."""
    pretty = html.escape(json.dumps(data, indent=2))
    return (
        f"<h4>{html.escape(title)}</h4>"
        f"<pre style='background:#f6f8fa;padding:10px;border-radius:6px;'>{pretty}</pre>"
    )


def build_pair_summary(pair_id):
    """Build a summary table of QC, LDA, and RSA peaks for both players."""
    match = summarize_match(load_events(pair_id))
    rows = []
    for player in config.PLAYERS:
        p_dir = config.get_player_deriv_dir(pair_id, player)
        qc1 = load_json(p_dir / "01_split_qc.json")
        qc2 = load_json(p_dir / "02_ica_qc.json")
        qc3 = load_json(p_dir / "03_decode_qc.json")
        qc4 = load_json(p_dir / "04_rsa_qc.json")

        own_lda = qc3["peak_accuracy_pct"]["own_resp"]
        opp_lda = qc3["peak_accuracy_pct"]["opp_resp"]
        muscle_own = qc3.get("muscle_peak_accuracy_pct", {}).get("own_resp")
        own_rsa = qc4["current_trial_summary"]["Own Move"]

        wins = match["p1_wins"] if player == "player1" else match["p2_wins"]
        rows.append(
            {
                "Player": player,
                "Match Role": f"{match['roles'][player]} ({wins} wins)",
                "BioSemi Box": qc1["biosemi_box"],
                "Bads Fixed": ", ".join(qc2["bads_interpolated_before_car"]) or "None",
                "Eye ICs Removed": str(qc2["excluded_eye_components"]),
                "Peak Own LDA": f"{own_lda['peak_pct']}% at {own_lda['peak_time_s']} s",
                "Peak Opp LDA": f"{opp_lda['peak_pct']}% at {opp_lda['peak_time_s']} s",
                "Peak Muscle LDA": f"{muscle_own['peak_pct']}% at {muscle_own['peak_time_s']} s" if muscle_own else "N/A",
                "Peak Own RSA (rho)": f"{own_rsa['peak_rho']} at {own_rsa['peak_time_s']} s",
                "HTML Report": str(p_dir / f"{pair_id}_{player}_report.html"),
            }
        )
    return pd.DataFrame(rows)


def run(pair_id, player, force=False):
    """Compile QC logs and diagnostic plots into one MNE HTML report."""
    p_dir = config.get_player_deriv_dir(pair_id, player, create=True)
    fig_dir = config.get_fig_dir(pair_id, player)
    out_html = p_dir / f"{pair_id}_{player}_report.html"

    if not force and out_html.exists():
        print(f"[report] Skipping {pair_id}/{player} (cached).")
        return out_html

    print(f"[report] Building HTML report for {pair_id}/{player} ...")
    with mne.use_log_level("WARNING"):
        rep = mne.Report(title=f"Team Zugvoegel RPS EEG report ({pair_id}, {player})")

        json_sections = (
            ("01_split_qc.json", "01 Split QC", "01_Split"),
            ("02_ica_qc.json", "02 ICA QC", "02_ICA"),
            ("03_decode_qc.json", "03 LDA summary", "03_ERPs_and_LDA"),
            ("04_rsa_qc.json", "04 RSA summary", "04_Extended_RSA"),
        )
        for fname, title, section in json_sections:
            path = p_dir / fname
            if path.exists():
                rep.add_html(_json_to_html(title, load_json(path)), title=title, section=section)

        split_fig = config.get_pair_deriv_dir(pair_id) / f"{pair_id}_01_split_qc.png"
        if split_fig.exists():
            rep.add_image(split_fig, title="Channel split and PSD", section="01_Split")

        labels_csv = p_dir / f"{pair_id}_{player}_ica_labels.csv"
        if labels_csv.exists():
            rep.add_html(
                pd.read_csv(labels_csv).head(15).to_html(index=False),
                title="ICLabel top 15 components",
                section="02_ICA",
            )

        figure_sections = (
            ("02_psd_before_after_ica.png", "PSD before vs. after eye ICA", "02_ICA"),
            ("02_ica_components_top20.png", "JAMICA top 20 components", "02_ICA"),
            ("02_ica_channels_before_after.png", "Stacked channels before vs. after ICA", "02_ICA"),
            ("03_erps_Oz.png", "Phase-locked ERPs at Oz", "03_ERPs_and_LDA"),
            ("03_response_topomaps.png", "Response scalp topographies", "03_ERPs_and_LDA"),
            ("03_lda_decoding.png", "Regularized LDA decoding", "03_ERPs_and_LDA"),
            ("03_muscle_lda_decoding.png", "Muscle-IC control LDA decoding", "03_ERPs_and_LDA"),
            ("04_rsa_timecourse.png", "Time-resolved 9x9 RSA", "04_Extended_RSA"),
            ("04_rsa_rdms.png", "Theoretical vs. empirical 9x9 RDMs", "04_Extended_RSA"),
        )
        for fname, title, section in figure_sections:
            fpath = fig_dir / fname
            if fpath.exists():
                rep.add_image(fpath, title=title, section=section)

        qc2_path = p_dir / "02_ica_qc.json"
        if qc2_path.exists():
            for ic_idx in load_json(qc2_path).get("excluded_eye_components", []):
                prop_fig = fig_dir / f"02_ica_properties_IC{int(ic_idx):03d}.png"
                if prop_fig.exists():
                    rep.add_image(prop_fig, title=f"Excluded component {prop_fig.stem}", section="02_ICA")

        rep.save(out_html, overwrite=True, open_browser=False)

    print(f"[report] Saved {out_html}")
    return out_html
