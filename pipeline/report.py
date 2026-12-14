"""Step 05: Assemble self-contained MNE HTML reports and consolidated dyad summary tables.

Usage (notebook):
    from pipeline import report
    report.run("sub-01", "player2")
    df = report.build_pair_summary("sub-01")

Usage (CLI):
    python -m pipeline.report --pair sub-01 --player player2
"""

from __future__ import annotations

import argparse
import html
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mne
import pandas as pd

import config
from pipeline.utils import (
    configure_logging,
    load_json,
    load_pair_metadata,
    summarize_match,
)

logger = logging.getLogger(__name__)


def _json_to_html(title: str, data: dict[str, Any]) -> str:
    pretty = html.escape(json.dumps(data, indent=2))
    return (
        f"<h4>{html.escape(title)}</h4>"
        f"<pre style='background:#f6f8fa;padding:10px;border-radius:6px;'>{pretty}</pre>"
    )


def build_pair_summary(
    pair_id: str,
    players: Sequence[config.PlayerId] = config.PLAYERS,
) -> pd.DataFrame:
    """Build a consolidated side-by-side QC, LDA, and RSA summary table for a pair."""
    match = summarize_match(load_pair_metadata(pair_id).events_df)
    rows: list[dict[str, Any]] = []

    for player in players:
        valid_player = config.validate_player(player)
        p_dir = config.get_player_deriv_dir(pair_id, valid_player)
        qc1 = load_json(p_dir / "01_split_qc.json")
        qc2 = load_json(p_dir / "02_ica_qc.json")
        qc3 = load_json(p_dir / "03_decode_qc.json")
        qc4 = load_json(p_dir / "04_rsa_qc.json")

        own_lda = qc3["peak_accuracy_pct"]["own_resp"]
        opp_lda = qc3["peak_accuracy_pct"]["opp_resp"]
        own_rsa = qc4["current_trial_summary"]["Own Move"]

        rows.append(
            {
                "Player": valid_player,
                "Match Role": f"{match.role(valid_player)} ({match.wins(valid_player)} W)",
                "BioSemi Box": qc1["biosemi_box"],
                "Bads Fixed": ", ".join(qc2["bads_interpolated_before_car"]) or "None",
                "Eye ICs Removed": str(qc2["excluded_eye_components"]),
                "Peak Own LDA": f"{own_lda['peak_pct']}% @ {own_lda['peak_time_s']}s",
                "Peak Opp LDA": f"{opp_lda['peak_pct']}% @ {opp_lda['peak_time_s']}s",
                "Peak Own RSA (rho)": f"{own_rsa['peak_rho']} @ {own_rsa['peak_time_s']}s",
                "HTML Report": str(p_dir / f"{pair_id}_{valid_player}_report.html"),
            }
        )

    return pd.DataFrame(rows)


def run(pair_id: str, player: config.PlayerId, *, force: bool = False) -> Path:
    """Compile all JSON QC logs, ICLabel table, and diagnostic figures into one HTML report."""
    valid_player = config.validate_player(player)
    p_dir = config.get_player_deriv_dir(pair_id, valid_player)
    pair_dir = config.get_pair_deriv_dir(pair_id)
    fig_dir = config.get_fig_dir(pair_id, valid_player)
    out_html = p_dir / f"{pair_id}_{valid_player}_report.html"

    if not force and out_html.exists():
        logger.info("[Skip] Step 05 report already exists: %s", out_html)
        return out_html

    p_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Building MNE HTML Report for %s / %s ...", pair_id, valid_player)
    with mne.use_log_level("WARNING"):
        report = mne.Report(
            title=f"Team Zugvoegel — RPS EEG Pipeline Report ({pair_id} / {valid_player})"
        )

        # 1. Step 01: Hyperscanning Split QC
        split_qc_path = p_dir / "01_split_qc.json"
        split_fig = pair_dir / f"{pair_id}_01_split_qc.png"
        if split_qc_path.exists():
            report.add_html(
                _json_to_html("Step 01 — Split & Signal Health QC", load_json(split_qc_path)),
                title="01 Split QC",
                section="01_Split",
            )
        if split_fig.exists():
            report.add_image(
                split_fig, title="Hyperscanning Channel Split & Active PSD", section="01_Split"
            )

        # 2. Step 02: JAMICA & ICLabel Ocular Artifact Correction
        ica_qc_path = p_dir / "02_ica_qc.json"
        labels_csv = p_dir / f"{pair_id}_{valid_player}_ica_labels.csv"
        if ica_qc_path.exists():
            report.add_html(
                _json_to_html("Step 02 — JAMICA & Major Eye IC Removal QC", load_json(ica_qc_path)),
                title="02 ICA Parameters & QC",
                section="02_ICA",
            )
        if labels_csv.exists():
            df_lbl = pd.read_csv(labels_csv).head(15)
            report.add_html(
                df_lbl.to_html(index=False),
                title="ICLabel Top-15 Component Probabilities",
                section="02_ICA",
            )

        ica_figure_specs = (
            ("02_psd_before_after_ica.png", "PSD Before vs. After Spatial Eye-ICA"),
            ("02_ica_components_top20.png", "JAMICA Top-20 Component Topographies"),
            ("02_ica_overlay.png", "Before vs. After ICA Signal Overlay"),
            ("02_ica_channels_before_after.png", "Stacked Channels: Before (Dark) vs. After JAMICA (Red)"),
        )
        for fname, title in ica_figure_specs:
            fpath = fig_dir / fname
            if fpath.exists():
                report.add_image(fpath, title=title, section="02_ICA")

        for prop_fig in sorted(fig_dir.glob("02_ica_properties_IC*.png")):
            report.add_image(
                prop_fig, title=f"Excluded Eye Component: {prop_fig.stem}", section="02_ICA"
            )

        # 3. Step 03: ERPs, Topomaps & LDA Decoding
        dec_qc_path = p_dir / "03_decode_qc.json"
        if dec_qc_path.exists():
            report.add_html(
                _json_to_html("Step 03 — Epoching & LDA Decoding Summary", load_json(dec_qc_path)),
                title="03 LDA Summary",
                section="03_ERPs_and_LDA",
            )
        decode_figure_specs = (
            ("03_erps_Oz.png", "Phase-Locked ERPs at Oz"),
            ("03_response_topomaps.png", "Response-Phase Scalp Topographies"),
            ("03_lda_decoding.png", "Time-Resolved 3-Class LDA Decoding"),
        )
        for fname, title in decode_figure_specs:
            fpath = fig_dir / fname
            if fpath.exists():
                report.add_image(fpath, title=title, section="03_ERPs_and_LDA")

        # 4. Step 04: Extended Analysis — RSA
        rsa_qc_path = p_dir / "04_rsa_qc.json"
        if rsa_qc_path.exists():
            report.add_html(
                _json_to_html("Step 04 — Extended 9x9 Joint-Action RSA Summary", load_json(rsa_qc_path)),
                title="04 RSA Summary",
                section="04_Extended_RSA",
            )
        rsa_figure_specs = (
            ("04_rsa_timecourse.png", "Time-Resolved 9x9 Joint-Action RSA (mne-rsa)"),
            ("04_rsa_rdms.png", "Theoretical vs. Empirical 9x9 Neural RDMs"),
        )
        for fname, title in rsa_figure_specs:
            fpath = fig_dir / fname
            if fpath.exists():
                report.add_image(fpath, title=title, section="04_Extended_RSA")

        report.save(out_html, overwrite=True, open_browser=False)

    logger.info("Saved interactive HTML report -> %s", out_html)
    return out_html


def main() -> None:
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Step 05: Build MNE HTML Report for one player."
    )
    parser.add_argument("--pair", default=config.PILOT_PAIRS[0])
    parser.add_argument("--player", default="player2", choices=config.PLAYERS)
    parser.add_argument("--force", action="store_true", help="Rebuild report even if it exists")
    args = parser.parse_args()
    run(args.pair, args.player, force=args.force)


if __name__ == "__main__":
    main()
