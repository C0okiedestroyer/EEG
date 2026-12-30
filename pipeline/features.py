"""Turn each player's continuous recording into trial × channel × time arrays."""

import mne
import numpy as np
import pandas as pd

import config
from pipeline.preprocess import preprocess_author
from pipeline.utils import (
    RESP_NAMES,
    archive_reason,
    build_trial_metadata,
    cache_reason,
    save_npz,
)


def create_trial_epochs(raw, events, player, reject_uv=None):
    # Previous moves and block boundaries must be defined before dropping trials.
    meta = build_trial_metadata(events, player)
    samples = raw.first_samp + raw.time_as_index(meta.onset.to_numpy(), use_rounding=True)
    markers = np.column_stack([samples, np.zeros(len(meta), int), meta.own_resp])
    names = {name: code for code, name in RESP_NAMES.items() if code in markers[:, 2]}
    epochs = mne.Epochs(
        raw,
        markers,
        event_id=names,
        tmin=-0.2,
        tmax=5.02,
        baseline=None,
        metadata=meta,
        preload=True,
        reject_by_annotation=False,
        verbose=False,
    )

    if reject_uv is not None:
        # Use the worst channel in each trial and drop at most the worst 15%.
        peak = np.ptp(epochs.get_data(picks="eeg"), axis=-1).max(axis=1) * 1e6
        median = np.median(peak)
        mad = np.median(np.abs(peak - median))
        limit = max(reject_uv, median + 6 * 1.4826 * mad)
        worst = np.argsort(-peak)[: int(0.15 * len(epochs))]
        epochs.drop(worst[peak[worst] > limit], reason="ARTIFACT", verbose=False)
    return epochs


def split_phases(epochs):
    """Use the 200 ms before each screen as that screen's baseline."""
    phases = {}
    for name, (start, end) in config.PHASES.items():
        phase = epochs.copy().crop(None if start == 0 else start - 0.2, end)
        phase.shift_time(-start)
        phases[name.lower()] = phase.apply_baseline((None, 0), verbose=False)
    return phases


def bin_all_phases(phases, picks="eeg", sub_bins=1):
    arrays = []
    for name, count in zip(config.PHASES, config.bin_counts()):
        ep = phases[name.lower()]
        width = config.samples_per_bin(ep.info["sfreq"], sub_bins)
        start = ep.time_as_index(0, use_rounding=True)[0]
        x = ep.get_data(picks=picks)[:, :, start : start + count * width]
        if x.shape[2] != count * width:
            raise ValueError(f"{name} is too short for the requested bins.")
        arrays.append(x.reshape(len(ep), x.shape[1], count * sub_bins, width // sub_bins).mean(-1))
    return np.concatenate(arrays, axis=2).astype(np.float32)


def author_epochs(pair, player, events):
    path = config.get_split_player_dir(pair, player) / f"{pair}_{player}_split_raw.fif"
    # Resample older 2048 Hz splits from disk to keep memory use down.
    raw = mne.io.read_raw_fif(path, preload=False, verbose=False)
    if raw.info["sfreq"] == config.RESAMPLE_SFREQ:
        raw.load_data(verbose=False)
    raw, _ = preprocess_author(raw)
    return split_phases(create_trial_epochs(raw, events, player))


def get_muscle_components(path):
    labels = pd.read_csv(path)
    muscle = labels[labels.predicted_label == "muscle artifact"]
    confident = muscle[muscle.probability >= config.ICLABEL_MUSCLE_PROB]
    fallback = not muscle.empty and confident.empty
    selected = muscle if fallback else confident
    return dict(
        threshold=config.ICLABEL_MUSCLE_PROB,
        fallback=fallback,
        components=selected.component.tolist(),
        probabilities=selected.probability.tolist(),
    )


def muscle_selection(pair, player):
    folder = config.get_split_player_dir(pair, player)
    selection = get_muscle_components(folder / f"{pair}_{player}_ica_labels.csv")
    with np.load(path_for(pair, player)) as data:
        if selection["components"] != data["components"].tolist():
            raise ValueError(f"{pair}/{player} muscle selection changed. Rebuild the team features.")
    return selection


def path_for(pair, player):
    return config.DERIV_ROOT / "zugvoegel" / "validation" / "features" / f"{pair}_{player}.npz"


def paper_path(pair, player):
    folder = config.get_player_deriv_dir(pair, player, author_mode=True)
    return folder / f"{pair}_{player}_binned.npz"


PAPER_KEYS = ("author", "author_rows")
TEAM_KEYS = ("scalp", "rows", "muscle", "components", "baseline")
ORIGINAL_PAPER = (256, 0.25, 8, 8, 4)
ORIGINAL_TEAM = (1, 256, 0.1, 30, 250, 4, 0.25, 8, 8, 4, 0.8)


def recipe(paper):
    bins = (config.BIN_WIDTH_SEC, *config.bin_counts())
    if paper:
        return (config.RESAMPLE_SFREQ, *bins)
    return (
        1,
        config.RESAMPLE_SFREQ,
        config.FILTER_L_FREQ,
        config.FILTER_H_FREQ,
        config.DECODE_REJECT_UV,
        config.DECODE_SUB_BINS,
        *bins,
        config.ICLABEL_MUSCLE_PROB,
    )


def preserve_paper(pair, player):
    """Separate the two legacy arrays before a team write can replace their only copy."""
    source = path_for(pair, player)
    dest = paper_path(pair, player)
    if not source.exists():
        return
    if archive_reason(source, []):
        if not archive_reason(dest, PAPER_KEYS):
            return
        raise ValueError(f"Check {source} and restore the paper means before rebuilding team features.")
    with np.load(source) as old:
        if "author" not in old:
            return
        if not dest.exists():
            save_npz(
                dest,
                compressed=False,
                recipe=ORIGINAL_PAPER,
                copied_ns=source.stat().st_mtime_ns,
                author=old["author"],
                author_rows=old["author_rows"],
            )
        with np.load(dest) as new:
            if not all(np.array_equal(new[k], old[k]) for k in PAPER_KEYS):
                raise ValueError(f"Different paper arrays in {dest}. Keep both copies and review them.")


def feature_file(pair, player, paper):
    """Legacy files may still contain both sets of features."""
    dest = paper_path(pair, player)
    return dest if paper and dest.exists() else path_for(pair, player)


def feature_issue(pair, player, paper):
    folder = config.get_split_player_dir(pair, player)
    stem = f"{pair}_{player}"
    path = feature_file(pair, player, paper)
    inputs = [config.get_pair_paths(pair)["events_tsv"]]
    if paper:
        inputs.append(folder / f"{stem}_split_raw.fif")
        keys, original = PAPER_KEYS, ORIGINAL_PAPER
    else:
        inputs.extend(folder / f"{stem}{suffix}" for suffix in ("_clean_raw.fif", "_ica_labels.csv", "-ica.fif"))
        keys, original = TEAM_KEYS, ORIGINAL_TEAM
    reason = cache_reason(inputs, [path]) or archive_reason(path, keys)
    if reason:
        return reason
    with np.load(path) as data:
        if not np.array_equal(data.get("recipe", original), recipe(paper)):
            return f"Changed feature settings for {path.name}"
        if "copied_ns" in data and any(p.stat().st_mtime_ns > int(data["copied_ns"]) for p in inputs):
            return "Updated inputs since paper means were calculated"
    return None


def paper_data(pair, player, events=None):
    """Read the unfiltered 250 ms means. Only a pipeline run can create them."""
    reason = feature_issue(pair, player, True)
    if not reason:
        with np.load(feature_file(pair, player, True)) as data:
            return data["author"], data["author_rows"], None
    if events is None:
        raise ValueError(f"{reason}. Run LDA in paper mode to create the unfiltered means.")
    phases = author_epochs(pair, player, events)
    x = bin_all_phases(phases)
    rows = phases["decision"].selection
    save_npz(paper_path(pair, player), compressed=False, recipe=recipe(True), author=x, author_rows=rows)
    return x, rows, phases


def saved_trials(pair, player):
    """Scalp features and original event rows for a checked LDA result."""
    if config.AUTHOR_MODE:
        means, rows, _ = paper_data(pair, player)
        return means, rows
    with np.load(path_for(pair, player)) as data:
        return data["scalp"], data["rows"]


def team_data(pair, player, events, force=False):
    """Reuse the binned recording if neither its inputs nor its settings changed."""
    folder = config.get_split_player_dir(pair, player)
    stem = f"{pair}_{player}"
    clean = folder / f"{stem}_clean_raw.fif"
    labels = folder / f"{stem}_ica_labels.csv"
    model = folder / f"{stem}-ica.fif"
    cache = path_for(pair, player)
    if not force and not feature_issue(pair, player, False):
        with np.load(cache) as data:
            return {k: data[k] for k in TEAM_KEYS}, None

    preserve_paper(pair, player)
    raw = mne.io.read_raw_fif(clean, preload=True, verbose=False)
    components = get_muscle_components(labels)["components"]
    if components:
        # Keep the muscle control unfiltered and match trial IDs after EEG rejection.
        ica = mne.preprocessing.read_ica(model, verbose=False)
        unfiltered = create_trial_epochs(raw, events, player)
        source_rows = unfiltered.selection
        sources = {k: ica.get_sources(ep) for k, ep in split_phases(unfiltered).items()}
        muscle = bin_all_phases(sources, components, config.DECODE_SUB_BINS)
        del ica, unfiltered, sources

    raw.filter(config.FILTER_L_FREQ, config.FILTER_H_FREQ, n_jobs=1, verbose=False)
    epochs = create_trial_epochs(raw, events, player, config.DECODE_REJECT_UV)
    rows = epochs.selection
    baseline = epochs.get_data(copy=False)[:, :, epochs.times <= 0].mean(axis=-1)
    phases = split_phases(epochs)
    scalp = bin_all_phases(phases, sub_bins=config.DECODE_SUB_BINS)
    if components:
        keep = np.isin(source_rows, rows)
        if not np.array_equal(source_rows[keep], rows):
            raise ValueError("EEG and muscle trial IDs differ.")
        muscle = muscle[keep]
    else:
        muscle = scalp[:, :0]

    data = dict(
        scalp=scalp,
        rows=rows,
        baseline=baseline,
        muscle=muscle,
        components=np.array(components, dtype=str),
    )
    save_npz(cache, compressed=False, recipe=recipe(False), **data)
    return data, phases
