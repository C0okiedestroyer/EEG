"""Follow-up to the positive muscle control. Repeat feedback decoding after ICA removal."""

import config
import mne
import numpy as np
import pandas as pd
from scipy.stats import t

from pipeline import features, lda
from pipeline.decode import make_stratified_folds
from pipeline.group import CHANCE_PCT, bayes_factor_1sample
from pipeline.utils import build_trial_metadata, load_events, run_step_isolated


def projection(ica, components):
    """Get the linear part of ICA.apply. Its constant offset cancels in baseline correction."""
    n = len(ica.ch_names)
    basis = mne.io.RawArray(np.column_stack((np.zeros(n), np.eye(n))), ica.info.copy(), verbose=False)
    excluded = [int(name.removeprefix("ICA")) for name in components]
    data = ica.apply(basis, exclude=excluded, verbose=False).get_data()
    return data[:, 1:] - data[:, :1]


def path_for(pair, player):
    return features.output_dir() / "without_muscle" / f"{pair}_{player}.npz"


def run(pair, player):
    p = config.get_split_player_dir(pair, player)
    stem = f"{pair}_{player}"
    ica = mne.preprocessing.read_ica(p / f"{stem}-ica.fif", verbose=False)
    if ica.ch_names != mne.io.read_info(p / f"{stem}_clean_raw.fif", verbose=False)["ch_names"]:
        raise ValueError(f"ICA and EEG channel order differ for {stem}")
    with np.load(features.path_for(pair, player)) as data:
        components = data["components"].tolist()
        rows = data["rows"]
        x = projection(ica, components) @ data["scalp"]
    meta = build_trial_metadata(load_events(pair), player)
    blocks = (meta.is_block_start.to_numpy().cumsum()[rows] - 1) // 2
    result = {}
    for key in ("own_resp", "opp_resp"):
        y = meta[key].to_numpy()[rows]
        valid = y > 0
        for cv, folds in (("primary", make_stratified_folds(y[valid])), ("blocked", blocks[valid])):
            result[f"{key}_{cv}"] = lda.evaluate(
                x[valid], y[valid], folds, config.DECODE_SUB_BINS, bins=slice(-config.N_BINS_FEEDBACK, None))
    np.savez(path_for(pair, player), components=components, **result)
    print(f"[muscle check] {stem}, removed {len(components)} components")


def run_all(pair_ids=config.ALL_VALID_PAIRS):
    """Use only the complete pairs for which the negative control exists."""
    folder = features.output_dir() / "without_muscle"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for pair in pair_ids:
        paths = [config.get_split_player_dir(pair, p) / f"{pair}_{p}_muscle_lda_decoding.npz"
                 for p in config.PLAYERS]
        if not all(path.exists() for path in paths):
            continue
        for player, muscle in zip(config.PLAYERS, paths):
            path = path_for(pair, player)
            src = features.path_for(pair, player)
            if not path.exists() or path.stat().st_mtime < max(src.stat().st_mtime, muscle.stat().st_mtime):
                run_step_isolated("muscle_check", pair, player)
            eeg = muscle.parent / f"{pair}_{player}_lda_decoding.npz"
            with np.load(path) as check, np.load(eeg) as scalp, np.load(muscle) as control:
                for key in ("own_resp", "opp_resp"):
                    for cv, suffix in (("primary", "mean"), ("blocked", "blocked")):
                        k = f"{key}_{suffix}"
                        records.append(dict(pair=pair, target=key, cv=cv,
                                            scalp=scalp[k][-config.N_BINS_FEEDBACK:].astype(float).mean(),
                                            muscle=control[k][-config.N_BINS_FEEDBACK:].astype(float).mean(),
                                            removed=check[f"{key}_{cv}"].mean()))
    if not records:
        return pd.DataFrame()
    by_pair = pd.DataFrame(records).groupby(["pair", "target", "cv"]).mean()
    by_pair.to_csv(features.output_dir() / "feedback_muscle_check.csv")
    summary = []
    for (key, cv), a in by_pair.groupby(level=["target", "cv"]):
        delta = a.removed - a.scalp
        half = t.ppf(.975, len(a)-1) * delta.sem() if len(a) > 1 else np.nan
        summary.append(dict(target=key, cv=cv, pairs=len(a), **a.mean().to_dict(),
                            change_pp=delta.mean(), low_pp=delta.mean()-half, high_pp=delta.mean()+half,
                            bf10_removed_vs_chance=bayes_factor_1sample(a.removed, mu0=CHANCE_PCT)))
    return pd.DataFrame(summary)
