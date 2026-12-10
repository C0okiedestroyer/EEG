"""Step 05: Assemble a self-contained MNE HTML Report for visual verification.

Follows WBS 04 (MNE-BIDS-Pipeline) and WBS 06 (Van Vliet Tip 5: visualize all
intermediate results in an mne.Report for sanity checking and grading transparency).

Usage:
    python pipeline/05_build_report.py --pair sub-01 --player player2
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import mne
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.utils import load_json

mne.set_log_level("WARNING")


def _json_to_html(title: str, data: dict) -> str:
    pretty = html.escape(json.dumps(data, indent=2))
    return f"<h4>{html.escape(title)}</h4><pre style='background:#f6f8fa;padding:10px;border-radius:6px;'>{pretty}</pre>"


def run(pair_id: str, player: str) -> None:
    print(f"[Step 05] Building MNE HTML Report for {pair_id} / {player} ...")
    p_dir = config.get_player_deriv_dir(pair_id, player)
    pair_dir = config.get_pair_deriv_dir(pair_id)
    fig_dir = config.get_fig_dir(pair_id, player)

    report = mne.Report(title=f"Team Zugvoegel — RPS EEG Pipeline Report ({pair_id} / {player})")

    # 1. Step 01: Hyperscanning Split QC
    split_qc_path = p_dir / "01_split_qc.json"
    split_fig = pair_dir / f"{pair_id}_01_split_qc.png"
    if split_qc_path.exists():
        report.add_html(_json_to_html("Step 01 — Split & Signal Health QC", load_json(split_qc_path)), title="01 Split QC", section="01_Split")
    if split_fig.exists():
        report.add_image(split_fig, title="Hyperscanning Channel Split & Active PSD", section="01_Split")

    # 2. Step 02: JAMICA & ICLabel Ocular Artifact Correction
    ica_qc_path = p_dir / "02_ica_qc.json"
    labels_csv = p_dir / f"{pair_id}_{player}_ica_labels.csv"
    if ica_qc_path.exists():
        report.add_html(_json_to_html("Step 02 — JAMICA & Major Eye IC Removal QC", load_json(ica_qc_path)), title="02 ICA Parameters & QC", section="02_ICA")
    if labels_csv.exists():
        df_lbl = pd.read_csv(labels_csv).head(15)
        report.add_html(df_lbl.to_html(index=False), title="ICLabel Top-15 Component Probabilities", section="02_ICA")

    for fname, title in [
        ("02_psd_before_after_ica.png", "PSD Before vs. After Spatial Eye-ICA"),
        ("02_ica_components_top20.png", "JAMICA Top-20 Component Topographies"),
        ("02_ica_overlay.png", "Before vs. After ICA Signal Overlay"),
    ]:
        fpath = fig_dir / fname
        if fpath.exists():
            report.add_image(fpath, title=title, section="02_ICA")

    for prop_fig in sorted(fig_dir.glob("02_ica_properties_IC*.png")):
        report.add_image(prop_fig, title=f"Excluded Eye Component: {prop_fig.stem}", section="02_ICA")

    # 3. Step 03: ERPs, Topomaps & LDA Decoding
    dec_qc_path = p_dir / "03_decode_qc.json"
    if dec_qc_path.exists():
        report.add_html(_json_to_html("Step 03 — Epoching & LDA Decoding Summary", load_json(dec_qc_path)), title="03 LDA Summary", section="03_ERPs_and_LDA")
    for fname, title in [
        ("03_erps_Oz.png", "Phase-Locked ERPs at Oz"),
        ("03_response_topomaps.png", "Response-Phase Scalp Topographies"),
        ("03_lda_decoding.png", "Time-Resolved 3-Class LDA Decoding"),
    ]:
        fpath = fig_dir / fname
        if fpath.exists():
            report.add_image(fpath, title=title, section="03_ERPs_and_LDA")

    # 4. Step 04: Extended Analysis — RSA
    rsa_qc_path = p_dir / "04_rsa_qc.json"
    if rsa_qc_path.exists():
        report.add_html(_json_to_html("Step 04 — Extended 9x9 Joint-Action RSA Summary", load_json(rsa_qc_path)), title="04 RSA Summary", section="04_Extended_RSA")
    for fname, title in [
        ("04_rsa_timecourse.png", "Time-Resolved 9x9 Joint-Action RSA (mne-rsa)"),
        ("04_rsa_rdms.png", "Theoretical vs. Empirical 9x9 Neural RDMs"),
    ]:
        fpath = fig_dir / fname
        if fpath.exists():
            report.add_image(fpath, title=title, section="04_Extended_RSA")

    out_html = p_dir / f"{pair_id}_{player}_report.html"
    report.save(out_html, overwrite=True, open_browser=False)
    print(f"[Step 05] Saved interactive HTML report -> {out_html}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 05: Build MNE HTML Report for one player.")
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=["player1", "player2"])
    args = parser.parse_args()
    run(args.pair, args.player)
