"""Compare the saved decoders and repeat Feedback decoding without muscle ICs."""

import mne
import numpy as np
import pandas as pd

import config
from pipeline import features, group, lda
from pipeline.decode import DECODING_PANELS, is_cached as lda_cached
from pipeline.utils import (
    archive_reason,
    build_trial_metadata,
    cache_reason,
    format_bf,
    load_events,
    run_step_isolated,
    save_npz,
)


def comparison_windows():
    windows = config.phase_bins()
    decision, response, feedback = windows["Decision"], windows["Response"], windows["Feedback"]
    return (
        ("own_resp", "Own · Response", response),
        ("own_resp", "Own · Feedback", feedback),
        ("opp_resp", "Opponent · Before feedback", slice(0, feedback.start)),
        ("opp_resp", "Opponent · Feedback", feedback),
        ("own_prev_resp", "Previous own · Decision", decision),
        ("opp_prev_resp", "Previous opponent · Decision", decision),
    )


def projection(ica, components):
    """Get the linear part of ICA.apply. Its constant offset cancels in baseline correction."""
    n = len(ica.ch_names)
    basis = mne.io.RawArray(np.column_stack((np.zeros(n), np.eye(n))), ica.info.copy(), verbose=False)
    excluded = [int(name.removeprefix("ICA")) for name in components]
    data = ica.apply(basis, exclude=excluded, verbose=False).get_data()
    return data[:, 1:] - data[:, :1]


def without_muscle(pair, player, data, meta):
    """Repeat Feedback decoding after removing the same ICs used in the control."""
    folder = config.get_player_deriv_dir(pair, player)
    stem = f"{pair}_{player}"
    ica = mne.preprocessing.read_ica(folder / f"{stem}-ica.fif", verbose=False)
    info = mne.io.read_info(folder / f"{stem}_clean_raw.fif", verbose=False)
    if ica.ch_names != info["ch_names"]:
        raise ValueError(f"ICA and EEG channel order differ for {stem}")
    x = projection(ica, data["components"]) @ data["scalp"]
    meta = meta.iloc[data["rows"]]
    result = {"components": data["components"]}
    for key in ("own_resp", "opp_resp"):
        y = meta[key].to_numpy()
        valid = y > 0
        blocks = meta.block_fold.to_numpy()[valid]
        for name, folds in (("primary", lda.stratified_folds(y[valid])), ("blocked", blocks)):
            result[f"{key}_{name}"] = lda.evaluate(
                x[valid], y[valid], folds, config.DECODE_SUB_BINS, bins=config.phase_bins()["Feedback"]
            )
    return result


def path_for(pair, player):
    return config.DERIV_ROOT / "zugvoegel" / "validation" / "without_muscle" / f"{pair}_{player}.npz"


def run(pair, player):
    """Repeat the muscle check from the same retained EEG trials."""
    if not lda_cached(pair, player) or not has_muscle_pair(pair):
        raise ValueError(f"Run Zugvoegel LDA for both players with muscle components in {pair} first.")
    meta = build_trial_metadata(load_events(pair), player)
    with np.load(features.path_for(pair, player)) as data:
        results = without_muscle(pair, player, data, meta)
    path = path_for(pair, player)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, **results)


def run_isolated(pair, player, force=False):
    """Run muscle-IC removal check in a fresh subprocess unless cached."""
    if not has_muscle_pair(pair):
        return
    if not force and is_cached(pair, player):
        print(f"[validation] Skipping {pair}/{player} (cached).")
        return
    run_step_isolated("validation", pair, player)


def muscle_file(pair, player):
    return config.get_player_deriv_dir(pair, player) / f"{pair}_{player}_muscle_lda_decoding.npz"


def has_muscle_pair(pair):
    return all(muscle_file(pair, p).is_file() and lda_cached(pair, p) for p in config.PLAYERS)


def is_cached(pair, player):
    if not lda_cached(pair, player):
        return False
    result = path_for(pair, player)
    folder = config.get_player_deriv_dir(pair, player)
    inputs = [muscle_file(pair, player), folder / "03_decode_qc.json"]
    keys = ("components", "own_resp_primary", "own_resp_blocked", "opp_resp_primary", "opp_resp_blocked")
    return not (cache_reason(inputs, [result]) or archive_reason(result, keys))


def table(rows, columns):
    frame = pd.DataFrame(rows, columns=columns)
    return frame.groupby(columns[0], sort=False).mean().astype(float).round(2)


def compare_lda(pair_ids):
    """Check time resolution and fold assignment separately on the same team EEG."""
    rows = []
    for pair in pair_ids:
        print(pair, end=" ", flush=True)
        events = load_events(pair)
        for player in config.PLAYERS:
            if not lda_cached(pair, player):
                raise ValueError(f"Run LDA for {pair}/{player} first.")
            with np.load(features.path_for(pair, player)) as data:
                x = data["scalp"]
                meta = build_trial_metadata(events, player).iloc[data["rows"]]
            k = config.DECODE_SUB_BINS
            means = x.astype(float).reshape(len(x), x.shape[1], -1, k).mean(-1)
            path = config.get_player_deriv_dir(pair, player) / f"{pair}_{player}_lda_decoding.npz"
            with np.load(path) as saved:
                for key, _ in DECODING_PANELS:
                    valid = meta[key].to_numpy() > 0
                    y = meta[key].to_numpy()[valid]
                    single = lda.evaluate(means[valid], y, lda.stratified_folds(y), 1)
                    mixed = lda.evaluate(x[valid], y, lda.stratified_folds(y, meta.block_fold.nunique()), k)
                    curves = (single, saved[key + "_mean"], mixed, saved[key + "_blocked"])
                    for target, label, window in comparison_windows():
                        if key == target:
                            rows.append((label, *(float(c[window].mean()) for c in curves)))
    print()
    return table(
        rows,
        ["Target", "1 mean, 10 folds", "4 slices, 10 folds", "4 slices, 6 shuffled", "4 slices, 6 blocked"],
    )


def read_lda_change(pair_ids, subset="all"):
    """Load paired accuracy changes versus the earlier Zugvoegel decoder."""
    path = group.folder_for(pair_ids) / "group_lda_change.csv"
    if not path.is_file():
        return None
    changes = pd.read_csv(path)
    part = changes[changes.subset == subset]
    if part.empty:
        return None
    df = part.set_index(["target", "phase"])[
        ["original_pct", "updated_pct", "change_pp", "low_pp", "high_pp", "pairs_improved", "n_pairs", "bf10_difference"]
    ].copy()
    df["95% CI (pp)"] = [f"{lo:+.2f} to {hi:+.2f}" for lo, hi in zip(df.low_pp, df.high_pp)]
    df["BF10"] = df["bf10_difference"].map(format_bf)
    df = df.drop(columns=["low_pp", "high_pp", "bf10_difference"])
    df.columns = ["Original %", "Updated %", "Change (pp)", "Pairs improved", "Pairs", "95% CI (pp)", "BF10"]
    df = df[["Original %", "Updated %", "Change (pp)", "95% CI (pp)", "Pairs improved", "Pairs", "BF10"]]
    df.index = pd.MultiIndex.from_tuples(
        [(dict(DECODING_PANELS).get(t, t), p) for t, p in df.index],
        names=["Target", "Phase"],
    )
    return df.round(2)


def read_muscle(pair_ids):
    """Match the scalp, muscle and removal scores within each pair before comparing rules."""
    rows = []
    feedback = config.phase_bins()["Feedback"]
    for pair in pair_ids:
        if not all(lda_cached(pair, p) for p in config.PLAYERS):
            raise ValueError(f"Check Zugvoegel LDA for both players in {pair} before comparing muscle scores.")
        if not all(muscle_file(pair, p).is_file() for p in config.PLAYERS):
            continue
        choices = [features.muscle_selection(pair, p) for p in config.PLAYERS]
        strict = not any(c["fallback"] for c in choices)
        for player, choice in zip(config.PLAYERS, choices):
            if not is_cached(pair, player):
                raise ValueError(f"Check LDA and Muscle removal for {pair}/{player}.")
            folder = config.get_player_deriv_dir(pair, player)
            scalp = folder / f"{pair}_{player}_lda_decoding.npz"
            with np.load(scalp) as eeg, np.load(muscle_file(pair, player)) as ic, np.load(path_for(pair, player)) as cleaned:
                if cleaned["components"].tolist() != choice["components"]:
                    raise ValueError(f"Repeat Muscle removal for {pair}/{player}. Component IDs changed.")
                for cv, suffix in (("Shuffled", "_mean"), ("Held-out blocks", "_blocked")):
                    method = "primary" if cv == "Shuffled" else "blocked"
                    for key, label in (("own_resp", "Own"), ("opp_resp", "Opponent")):
                        rows.append(
                            (
                                pair,
                                strict,
                                label,
                                cv,
                                eeg[key + suffix][feedback].mean(dtype=float),
                                ic[key + suffix][feedback].mean(dtype=float),
                                cleaned[key + "_" + method].mean(dtype=float),
                            )
                        )
    scores = pd.DataFrame(
        rows,
        columns=["Pair", "Strict", "Move", "Folds", "EEG", "Muscle ICs", "EEG without those ICs"],
    )
    if scores.empty:
        return None
    paired = scores.groupby(["Pair", "Strict", "Move", "Folds"], sort=False).mean().reset_index()
    result = []
    for rule, sample in (("Original", paired), ("Strict", paired[paired.Strict])):
        for (move, cv), data in sample.groupby(["Move", "Folds"], sort=False):
            bf = group.bayes_factor_1sample(data["Muscle ICs"], group.CHANCE_PCT)
            result.append(
                (
                    rule,
                    move,
                    cv,
                    len(data),
                    data.EEG.mean(),
                    data["Muscle ICs"].mean(),
                    data["EEG without those ICs"].mean(),
                    bf,
                )
            )
    columns = ["Rule", "Move", "Folds", "Pairs", "EEG", "Muscle ICs", "EEG without those ICs", "Muscle BF10"]
    return pd.DataFrame(result, columns=columns).set_index(columns[:3])


def read_moves(pair_ids):
    """Load saved phase-averaged scores for Zugvoegel and optional saved paper reconstruction."""
    recordings = [(pair, player) for pair in pair_ids for player in config.PLAYERS]
    if not all(lda_cached(p, k) for p, k in recordings):
        raise ValueError("Run LDA for the selected group first.")

    windows = comparison_windows()
    columns = {}
    paper_keys = tuple(dict.fromkeys(f"{key}_mean" for key, _, _ in windows))
    paper_paths = [
        config.DERIV_ROOT / "moerel_paper" / pair / player / f"{pair}_{player}_lda_decoding.npz"
        for pair, player in recordings
    ]
    if all(archive_reason(path, paper_keys) is None for path in paper_paths):
        paper_scores = []
        for path in paper_paths:
            with np.load(path) as data:
                paper_scores.append([data[f"{key}_mean"][window].mean() for key, _, window in windows])
        columns["Paper-style"] = np.mean(paper_scores, axis=0, dtype=float)

    scores, blocked = [], []
    for pair, player in recordings:
        folder = config.get_player_deriv_dir(pair, player)
        with np.load(folder / f"{pair}_{player}_lda_decoding.npz") as data:
            scores.append([data[f"{key}_mean"][window].mean() for key, _, window in windows])
            blocked.append([data[f"{key}_blocked"][window].mean() for key, _, window in windows])
    columns["Zugvoegel"] = np.mean(scores, axis=0, dtype=float)
    columns["Held-out blocks"] = np.mean(blocked, axis=0, dtype=float)
    labels = pd.Index([label for _, label, _ in windows], name="Target")
    return pd.DataFrame(columns, index=labels).round(2)
