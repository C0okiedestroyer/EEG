"""Paper-style reference, matched LDA comparisons and feedback carryover controls."""

from pathlib import Path

import config
import numpy as np

from pipeline import features
from pipeline.decode import DECODING_PANELS, make_stratified_folds
from pipeline.utils import build_trial_metadata, load_events, run_step_isolated

MOVES = tuple(key for key, _ in DECODING_PANELS)
HISTORY = ("opp_prev_resp", "own_prev_resp", "prev_outcome")
CLASSES = np.arange(1, 4)
PAPER_DRAWS = 20
RIDGE = 0.01


def block_folds(meta):
    """Assign on the complete event stream, before dropping any rows."""
    starts = np.flatnonzero(meta["is_block_start"])
    if len(meta) != 480 or not np.array_equal(starts, np.arange(0, 480, 40)):
        raise ValueError("Expected 12 original task blocks of 40 trials.")
    return (meta["is_block_start"].to_numpy().cumsum() - 1) // 2


def mix_blocks(y, folds):
    """Randomize membership within each class, preserving all six fold sizes and counts."""
    rng = np.random.default_rng([config.RANDOM_SEED, 1])
    mixed = folds.copy()
    for c in CLASSES:
        mixed[y == c] = rng.permutation(folds[y == c])
    return mixed


def previous_outcome(meta):
    """Draw, win or loss for this player. Exclude missed moves and block starts."""
    own, opp = meta["own_prev_resp"].to_numpy(), meta["opp_prev_resp"].to_numpy()
    return np.where((own > 0) & (opp > 0), 1 + (own - opp) % 3, 0)


def draws(y, n, rng):
    """Indices by class and draw. Four distinct trials per draw, reusable across draws."""
    k = config.TRIALS_PER_PSEUDOTRIAL
    result = []
    for c in CLASSES:
        idx = np.flatnonzero(y == c)
        if len(idx) < k:
            raise ValueError(f"Only {len(idx)} trials for class {c}, need {k} in this fold.")
        keys = rng.random((n, len(idx)))
        result.append(idx[np.argpartition(keys, k - 1, axis=1)[:, :k]])
    return np.stack(result)


def fit_lda(x, y):
    """Fit equal-prior LDA for one bin. Input is trials x channels x time slices.

    Estimate a separate class pattern at each slice. Pool the within-class
    residuals across slices to estimate just one spatial covariance. With one
    slice and balanced training this is CoSMoMVPA's trace-scaled ridge LDA.
    """
    _, channels, slices = x.shape
    if not 1 <= channels <= 64 or not 1 <= slices <= 4:
        raise ValueError("Use at most 64 channels and four temporal slices.")
    means = np.stack([x[y == c].mean(axis=0) for c in CLASSES])
    noise = (x - means[y - 1]).transpose(0, 2, 1).reshape(-1, channels)
    cov = noise.T @ noise / len(noise)
    scale = np.trace(cov) / channels
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate within-class variance.")
    cov += RIDGE * scale * np.eye(channels)
    rhs = means.transpose(1, 0, 2).reshape(channels, -1)
    w = np.linalg.solve(cov, rhs).reshape(channels, 3, slices).transpose(1, 0, 2)
    offset = -0.5 * (w * means).sum(axis=(1, 2))
    return w, offset


def scores(x, weights, offset):
    """Sum the slice-specific discriminant scores before making a single decision."""
    return np.einsum("ncs,kcs->nk", x, weights) + offset


def margin(decisions, y):
    """Mean correct-class score minus mean competitor score, weighting classes equally."""
    by_class = np.stack([decisions[y == c].mean(axis=0) for c in CLASSES])
    diagonal = np.trace(by_class)
    return (3 * diagonal - by_class.sum()) / 6


def cross_validate(x, y, folds, baseline=None, paper=False):
    """Decode trials x channels x bins x slices. Repeat the same draws across bins and arms."""
    if not np.array_equal(np.unique(y), CLASSES):
        raise ValueError("Expected valid move or outcome labels 1, 2, 3.")
    rng = np.random.default_rng(config.RANDOM_SEED)
    parts = np.unique(folds)
    if len(parts) < 2:
        raise ValueError("Need at least two folds.")
    if paper:
        # Draw once *within* each original fold, then keep all its averages together.
        pseudo = [x[folds == f][draws(y[folds == f], PAPER_DRAWS, rng)].mean(axis=2)
                  for f in parts]
        x = np.concatenate(pseudo).reshape(-1, *x.shape[1:])
        y = np.tile(np.repeat(CLASSES, PAPER_DRAWS), len(parts))
        folds = np.repeat(parts, len(CLASSES) * PAPER_DRAWS)

    acc = np.empty((len(parts), x.shape[2]))
    decision_bins = min(config.N_BINS_DECISION, x.shape[2])
    evidence = np.empty((len(parts), 3, decision_bins)) if baseline is not None else None
    for i, f in enumerate(parts):
        test = folds == f
        train_x, test_x = x[~test], x[test]
        train_y, test_y = y[~test], y[test]
        if not paper:
            chosen = draws(test_y, config.N_TEST_PSEUDOTRIALS, rng)
        for b in range(x.shape[2]):
            w, offset = fit_lda(train_x[:, :, b], train_y)
            z = test_x[:, :, b]
            decision = scores(z, w, offset)
            if paper:
                acc[i, b] = np.mean(decision.argmax(axis=-1) + 1 == test_y)
            else:
                pseudo = decision[chosen].mean(axis=2)
                acc[i, b] = np.mean(pseudo.argmax(axis=-1) == np.arange(3)[:, None])
            if evidence is not None and b < decision_bins:
                # A frozen decoder gives an exact decomposition on real held-out trials.
                # Only one intercept is needed. It cancels under equal class weighting.
                base = baseline[test, :, None]
                evidence[i, :, b] = (margin(decision, test_y),
                                     margin(scores(z + base, w, offset), test_y),
                                     margin(scores(-base, w, 0.0), test_y))
    result = {"accuracy": acc.mean(axis=0) * 100}
    if evidence is not None:
        np.testing.assert_allclose(evidence[:, 0], evidence[:, 1] + evidence[:, 2], atol=1e-10)
        result["margin"], result["post"], result["subtracted"] = evidence.mean(axis=0)
    return result


def result_path(pair_id, player):
    return features.output_dir() / "players" / f"{pair_id}_{player}.npz"


def evaluate(data, meta):
    """Use identical original trial IDs and draws for every blocked comparison."""
    all_folds = block_folds(meta)
    rows, ref_rows = data["rows"], data["author_rows"]
    indices = np.searchsorted(ref_rows, rows)
    if np.any(indices >= len(ref_rows)) or not np.array_equal(ref_rows[indices], rows):
        raise ValueError("Clean and reference trial IDs do not align.")
    ref = data["author"].astype(float)[..., None]
    n_bins = len(config.get_bin_centers())
    x = data["scalp"].astype(float).reshape(len(rows), 64, n_bins, config.DECODE_SUB_BINS)
    direct = x.mean(axis=-1, keepdims=True)
    muscle = data["muscle"].astype(float).reshape(len(rows), -1, n_bins, config.DECODE_SUB_BINS)
    base = data["baseline"]
    meta = meta.assign(prev_outcome=previous_outcome(meta))
    out = {"rows": rows, "folds": all_folds[rows], "bin_centers": config.get_bin_centers()}

    for target in (*MOVES, "prev_outcome"):
        labels = meta[target].to_numpy()
        valid = labels[rows] > 0
        y, folds = labels[rows][valid], all_folds[rows][valid]
        out[f"counts_{target}"] = np.array([np.bincount(y[folds == f], minlength=4)[1:]
                                           for f in range(6)])
        if out[f"counts_{target}"].min() < config.TRIALS_PER_PSEUDOTRIAL:
            raise ValueError(f"Insufficient distinct trials in a held-out fold for {target}.")

        if target in MOVES:
            # The reconstruction uses all target-valid trials without artifact rejection.
            keep = labels[ref_rows] > 0
            yr = labels[ref_rows][keep]
            out[f"paper_{target}"] = cross_validate(
                ref[keep], yr, make_stratified_folds(yr), paper=True)["accuracy"]
            out[f"stratified_{target}"] = cross_validate(
                x[valid], y, make_stratified_folds(y))["accuracy"]
            out[f"mixed_{target}"] = cross_validate(x[valid], y, mix_blocks(y, folds))["accuracy"]
            for method, signal in (("split", ref[indices]), ("pooled", x), ("muscle", muscle)):
                if signal.shape[1]:
                    out[f"{method}_{target}"] = cross_validate(signal[valid], y, folds)["accuracy"]

        history = target in HISTORY
        signal = direct[valid]
        if target == "prev_outcome":
            signal = signal[:, :, :config.N_BINS_DECISION]
        b = base[valid] if history else None
        corrected = cross_validate(signal, y, folds, baseline=b)
        out[f"direct_{target}"] = corrected.pop("accuracy")
        if history:
            for name, curve in corrected.items():
                out[f"{name}_{target}"] = curve
            uncorrected = signal[:, :, :config.N_BINS_DECISION] + b[:, :, None, None]
            out[f"uncorrected_{target}"] = cross_validate(uncorrected, y, folds)["accuracy"]
            out[f"baseline_{target}"] = cross_validate(b[:, :, None, None], y, folds)["accuracy"]
    return out


def run(pair_id, player):
    meta = build_trial_metadata(load_events(pair_id), player)
    with np.load(features.path_for(pair_id, player)) as data:
        results = evaluate(data, meta)
    path = result_path(pair_id, player)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **results)
    tmp.replace(path)
    print(f"[validation] {pair_id}/{player}")


def run_all(pair_ids=config.ALL_VALID_PAIRS, force=False):
    """Use only the cached clean/split FIFs and saved ICA. No refit or mode switch."""
    features.extract(pair_ids, force=force)
    for pair_id in pair_ids:
        for player in config.PLAYERS:
            path = result_path(pair_id, player)
            src = features.path_for(pair_id, player)
            if force or not path.exists() or path.stat().st_mtime < max(src.stat().st_mtime, Path(__file__).stat().st_mtime):
                run_step_isolated("validation", pair_id, player)
    from pipeline.validation_group import summarize
    return summarize(pair_ids)


if __name__ == "__main__":
    run_all()
