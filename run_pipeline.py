"""Master script (Van Vliet Tip 3): orchestrate Steps 01-05 across pairs & players.

Each pipeline script runs in an isolated Python subprocess so memory is cleanly freed
between recordings and every step relies strictly on saved disk intermediates.

Examples:
    # Default: run our pipeline on both players of pilot pair sub-01 (Winner & Loser)
    python run_pipeline.py

    # Skip steps whose cached outputs already exist
    python run_pipeline.py --skip-existing

    # Run a single player only
    python run_pipeline.py --pairs sub-01 --players player2

    # Scale to all 31 valid pairs later without touching pipeline code
    python run_pipeline.py --all --skip-existing
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import config

PIPELINE_DIR = Path(__file__).resolve().parent / "pipeline"


def run_step(script_name: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(PIPELINE_DIR / script_name), *extra_args]
    print(f"\n>>> Running: {' '.join(cmd)}")
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"<<< Finished {script_name} in {time.perf_counter() - t0:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Team Zugvoegel's modular RPS EEG pipeline.")
    parser.add_argument("--pairs", nargs="+", default=config.PILOT_PAIRS, help="Pair IDs (default: sub-01)")
    parser.add_argument("--all", action="store_true", help="Run all 31 valid pairs in ds006761")
    parser.add_argument(
        "--players",
        nargs="+",
        default=config.DEFAULT_PLAYERS,
        choices=["player1", "player2"],
        help="Players to analyze per pair (default: both player1 and player2)",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip steps with existing cached output")
    args = parser.parse_args()

    pairs = config.ALL_VALID_PAIRS if args.all else args.pairs
    print(f"Master pipeline | Pairs: {pairs} | Players: {args.players}")
    print(f"BIDS root:  {config.BIDS_ROOT}")
    print(f"Deriv root: {config.DERIV_ROOT}")

    for pair_id in pairs:
        # Step 01: Pair-level split (always produces both player1 & player2 split_raw.fif)
        split_done = all(
            (config.get_player_deriv_dir(pair_id, p) / f"{pair_id}_{p}_split_raw.fif").exists()
            for p in ["player1", "player2"]
        )
        if args.skip_existing and split_done:
            print(f"\n[Skip] Step 01 already cached for {pair_id}")
        else:
            run_step("01_load_and_split.py", ["--pair", pair_id])

        # Steps 02-05: Strictly single-player scripts
        for player in args.players:
            p_dir = config.get_player_deriv_dir(pair_id, player)

            if args.skip_existing and (p_dir / f"{pair_id}_{player}_clean_raw.fif").exists():
                print(f"[Skip] Step 02 already cached for {pair_id}/{player}")
            else:
                run_step("02_preprocess_ica.py", ["--pair", pair_id, "--player", player])

            if args.skip_existing and (p_dir / f"{pair_id}_{player}_lda_decoding.npz").exists():
                print(f"[Skip] Step 03 already cached for {pair_id}/{player}")
            else:
                run_step("03_epoch_and_decode.py", ["--pair", pair_id, "--player", player])

            if args.skip_existing and (p_dir / f"{pair_id}_{player}_rsa_results.npz").exists():
                print(f"[Skip] Step 04 already cached for {pair_id}/{player}")
            else:
                run_step("04_rsa_analysis.py", ["--pair", pair_id, "--player", player])

            run_step("05_build_report.py", ["--pair", pair_id, "--player", player])

    print("\nAll pipeline steps finished cleanly!")


if __name__ == "__main__":
    main()
