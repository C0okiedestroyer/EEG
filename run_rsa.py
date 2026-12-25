"""Run the RSA and its three variants from the raw recordings.

    python run_rsa.py              all 31 pairs
    python run_rsa.py --pairs 02   a short test with one pair

Works through one pair after the other and downloads its recording first.
Start it again after an interruption. Finished steps are skipped.
"""

import argparse
import os
import time
import urllib.request

os.environ["MPLBACKEND"] = "Agg"  # Save figures without opening windows.

import config
from pipeline import group, jobs, preprocess, rsa, rsa_variants

SOURCE = "https://s3.amazonaws.com/openneuro.org/ds006761"


def download(path):
    """Continue a partial download until the file has its full size."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{SOURCE}/{path.relative_to(config.BIDS_ROOT).as_posix()}"
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as reply:
        size = int(reply.headers["Content-Length"])
    part = path.with_name(path.name + ".part")
    for attempt in range(20):
        done = part.stat().st_size if part.exists() else 0
        if done == size:
            part.rename(path)
            return
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
            with urllib.request.urlopen(request, timeout=60) as reply, part.open("ab") as file:
                while chunk := reply.read(1 << 22):
                    file.write(chunk)
        except OSError as error:
            print("  Download interrupted, trying again.", error, flush=True)
            time.sleep(10)
    raise RuntimeError(f"Could not download {path.name}. Start the script again.")


def timed(label, step, *args, **options):
    start = time.time()
    step(*args, **options)
    print(f"  {label:<22} {(time.time() - start) / 60:6.1f} min", flush=True)


def run_pair(pair):
    for path in config.get_pair_paths(pair).values():
        timed(f"Get {path.suffix}", download, path)
    timed("Split", jobs.run_step_isolated, "split", pair, False)
    for player in config.PLAYERS:
        fit = preprocess.cache_action(pair, player) == "fit"
        timed(f"ICA {player}", preprocess.run_isolated, pair, player, force=fit)
        timed(f"RSA {player}", rsa.run_isolated, pair, player)
    timed("RSA without baseline", rsa_variants.run_pairs, [pair], only_missing=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="all", help='"all" or a list such as "01,02"')
    pairs = jobs.select_pairs(parser.parse_args().pairs)
    failed = []
    for i, pair in enumerate(pairs, 1):
        print(f"{pair} ({i} of {len(pairs)})", flush=True)
        try:
            run_pair(pair)
        except Exception as error:  # Continue overnight with the other pairs.
            print(f"  {pair} failed.\n{error}", flush=True)
            failed.append(pair)
    if failed:
        raise SystemExit(f"Start the script again for the missing pairs: {', '.join(failed)}")

    folder = group.folder_for(pairs)
    folder.mkdir(parents=True, exist_ok=True)
    scores = rsa_variants.compare(pairs)
    rsa_variants.plot(scores).savefig(folder / "group_rsa_variants.png", dpi=150)
    table = rsa_variants.table(scores)
    table.to_csv(folder / "group_rsa_variants.csv")
    print(table.round(3))
    print("Saved to", folder)


if __name__ == "__main__":
    main()
