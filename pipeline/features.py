"""Compact features for matched comparisons. Never fit ICA or write to the original caches."""

from pathlib import Path

import config
import mne
import numpy as np

from pipeline import decode, preprocess, utils
from pipeline.utils import load_events, run_step_isolated


def output_dir():
    return config.DERIV_ROOT / "zugvoegel" / "validation"


def path_for(pair_id, player):
    return output_dir() / "features" / f"{pair_id}_{player}.npz"


def _inputs(pair_id, player):
    root = config.get_split_player_dir(pair_id, player)
    stem = f"{pair_id}_{player}"
    return (root / f"{stem}_split_raw.fif", root / f"{stem}_clean_raw.fif",
            root / f"{stem}-ica.fif", root / f"{stem}_ica_labels.csv",
            config.get_pair_paths(pair_id)["events_tsv"])


def _recipe():
    # Bump the format number if epoching, baseline or binning changes. Edits
    # to the classifier alone do not change the underlying EEG samples.
    return (1, config.RESAMPLE_SFREQ, config.FILTER_L_FREQ, config.FILTER_H_FREQ,
            config.DECODE_REJECT_UV, config.DECODE_SUB_BINS, config.BIN_WIDTH_SEC,
            config.N_BINS_DECISION, config.N_BINS_RESPONSE, config.N_BINS_FEEDBACK,
            config.ICLABEL_MUSCLE_PROB)


def is_current(pair_id, player):
    """Validate preprocessing inputs and settings, including the initial feature format."""
    path = path_for(pair_id, player)
    if not path.exists():
        return False
    inputs = (*_inputs(pair_id, player), Path(preprocess.__file__), Path(utils.__file__))
    if any(not p.exists() or p.stat().st_mtime > path.stat().st_mtime for p in inputs):
        return False
    original = (1, 256, 0.1, 30, 250, 4, 0.25, 8, 8, 4, 0.8)
    with np.load(path) as data:
        return np.array_equal(data.get("recipe", original), _recipe())


def _author_bins(path, events, player):
    # Some earlier split FIFs are still at 2048 Hz. Resample those channel by
    # channel from disk to avoid preloading the full high-rate recording.
    raw = mne.io.read_raw_fif(path, preload=False, verbose=False)
    if raw.info["sfreq"] == config.RESAMPLE_SFREQ:
        raw.load_data(verbose=False)
    raw, _ = preprocess.preprocess_author(raw)
    phases = decode.create_phase_epochs(raw, events, player)
    return decode.bin_all_phases(phases), phases["decision"].selection


def run(pair_id, player):
    """Build matching features and retain indices into the original events table."""
    split, clean, ica_path, labels, _ = _inputs(pair_id, player)
    events = load_events(pair_id)
    with mne.use_log_level("ERROR"):
        raw = mne.io.read_raw_fif(clean, preload=True, verbose=False)
        components = decode.get_muscle_components(labels)
        if components:
            ica = mne.preprocessing.read_ica(ica_path, verbose=False)
            phases = decode.create_phase_epochs(raw, events, player)
            sources = {key: ica.get_sources(ep) for key, ep in phases.items()}
            muscle = decode.bin_all_phases(sources, picks=components, sub_bins=config.DECODE_SUB_BINS)
            source_rows = phases["decision"].selection
            del ica, phases, sources

        raw.filter(config.FILTER_L_FREQ, config.FILTER_H_FREQ, fir_design="firwin", n_jobs=1, verbose=False)
        epochs = decode.create_trial_epochs(raw, events, player, reject_uv=config.DECODE_REJECT_UV)
        rows = epochs.selection
        # Same inclusive window as MNE apply_baseline((None, 0)). Adding this
        # vector back restores the filtered, uncorrected Decision samples.
        stop = epochs.time_as_index(0.0, use_rounding=True)[0] + 1
        baseline = epochs.get_data(copy=False)[:, :, :stop].mean(axis=-1)
        scalp = decode.bin_all_phases(decode.split_phases(epochs), sub_bins=config.DECODE_SUB_BINS)
        if components:
            if not np.array_equal(source_rows, np.arange(len(events))):
                raise ValueError("Incomplete muscle epochs, cannot index by original event row.")
            muscle = muscle[rows]
        else:
            muscle = np.empty((len(rows), 0, scalp.shape[-1]), dtype=np.float32)
        del epochs, raw

        author, author_rows = _author_bins(split, events, player)

    path = path_for(pair_id, player)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, recipe=_recipe(), scalp=scalp, baseline=baseline, rows=rows, muscle=muscle,
             components=np.asarray(components, dtype=str), author=author, author_rows=author_rows)
    tmp.replace(path)
    print(f"[features] {pair_id}/{player}   {len(rows)} retained, {len(components)} muscle ICs")


def extract(pair_ids=config.ALL_VALID_PAIRS, force=False):
    """Run sequentially, releasing MNE memory after each recording."""
    for pair_id in pair_ids:
        for player in config.PLAYERS:
            if force or not is_current(pair_id, player):
                run_step_isolated("features", pair_id, player)


if __name__ == "__main__":
    extract()
