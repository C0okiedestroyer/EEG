"""One LDA prediction per 250 ms, using four 62.5 ms slices."""

import numpy as np
from sklearn.model_selection import StratifiedKFold

import config

METHOD = "separable_lda_v2"
CLASSES = (1, 2, 3)  # rock, paper, scissors


def stratified_folds(y, n_folds=None):
    if n_folds is None:
        n_folds = config.N_CV_FOLDS
    cv = StratifiedKFold(n_folds, shuffle=True, random_state=config.RANDOM_SEED)
    folds = np.empty(len(y), dtype=int)
    for i, (_, test) in enumerate(cv.split(y, y)):
        folds[test] = i
    return folds


def draw_indices(y, rng, draws=None, classes=CLASSES):
    """For each class, draw groups of four distinct test trials."""
    k = config.TRIALS_PER_PSEUDOTRIAL
    if draws is None:
        draws = config.N_TEST_PSEUDOTRIALS
    groups = []
    for c in classes:
        indices = np.flatnonzero(y == c)
        if len(indices) < k:
            raise ValueError(f"Need at least {k} trials of class {c} in each fold.")
        # Each row gives the trials a fresh random order.
        order = rng.random((draws, len(indices))).argsort(axis=1)
        groups.append(indices[order[:, :k]])
    return np.array(groups)


def fold_draws(y, folds, selected_fold):
    """Replay the same random draws as cross_validate up to the requested fold."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    for fold in np.unique(folds):
        groups = draw_indices(y[folds == fold], rng)
        if fold == selected_fold:
            return groups
    raise ValueError(f"No fold {selected_fold + 1} in this recording.")


def paper_groups(y):
    """Keep all four trials of each average inside their original fold."""
    folds = stratified_folds(y)
    rng = np.random.default_rng(config.RANDOM_SEED)
    groups = []
    for fold in range(config.N_CV_FOLDS):
        rows = np.flatnonzero(folds == fold)
        draws = draw_indices(y[rows], rng, config.PAPER_DRAWS)
        groups.append(rows[draws])
    return np.array(groups)  # fold, move, draw, trial


def paper_trials(x, groups):
    """Use the same averages for training and testing in different folds."""
    averages = np.array([x[fold].mean(axis=2) for fold in groups])
    labels = np.tile(np.repeat(CLASSES, config.PAPER_DRAWS), len(groups))
    folds = np.repeat(np.arange(len(groups)), len(CLASSES) * config.PAPER_DRAWS)
    return averages.reshape(-1, *x.shape[1:]), labels, folds


def paper_accuracy(x, y):
    """Reconstruct the paper's ten folds and 20 averages per move per fold."""
    averages, labels, folds = paper_trials(x.astype(float, copy=False), paper_groups(y))
    return cross_validate(
        averages[..., None],
        labels,
        folds,
        0.01,
        np.zeros(x.shape[2]),
        already_averaged=True,
    )


def covariance(residuals, ridge):
    """Scale to unit mean variance before adding the diagonal penalty."""
    cov = residuals.T @ residuals
    variance = cov.diagonal().mean()
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("No usable within-class variance.")
    return cov / variance + ridge * np.eye(len(cov))


def fit(x, y, temporal_ridge, spatial_ridge=None, classes=CLASSES):
    """Fit one bin. The axes of x are trials, channels and time slices."""
    if spatial_ridge is None:
        spatial_ridge = config.LDA_SPATIAL_RIDGE
    _, channels, slices = x.shape
    if not (1 <= channels <= 64 and 1 <= slices <= 4):
        raise ValueError("Expected up to 64 channels and four slices.")
    labels, index = np.unique(y, return_inverse=True)
    if not np.array_equal(labels, classes):
        raise ValueError("Each training fold needs every requested class.")

    # Remove each move's average pattern to estimate the remaining noise.
    means = np.array([x[y == c].mean(axis=0) for c in classes])
    noise = x - means[index]
    across_channels = noise.swapaxes(1, 2).reshape(-1, channels)
    spatial = covariance(across_channels, spatial_ridge)
    weights = np.linalg.solve(spatial, means)

    # A single 250 ms mean only needs the spatial step.
    if slices > 1:
        temporal = covariance(noise.reshape(-1, slices), temporal_ridge)
        weights = np.linalg.solve(temporal, weights.swapaxes(1, 2)).swapaxes(1, 2)
    offsets = -0.5 * (weights * means).sum(axis=(1, 2))
    return weights, offsets


def cross_validate(x, y, folds, spatial_ridge, penalties, already_averaged=False, classes=CLASSES):
    """Train on the other folds and score four-trial averages in the held-out fold."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    classes = np.asarray(classes)
    accuracy = []
    for fold in np.unique(folds):
        test = folds == fold
        train_x, test_x = x[~test], x[test]
        if not already_averaged:
            groups = draw_indices(y[test], rng, classes=classes)
        curve = []
        for b, penalty in enumerate(penalties):
            weights, offsets = fit(train_x[:, :, b], y[~test], penalty, spatial_ridge, classes)
            # One score per trial and move, summed over channels and time.
            scores = np.einsum("nct,kct->nk", test_x[:, :, b], weights) + offsets
            if already_averaged:
                curve.append(np.mean(classes[scores.argmax(axis=1)] == y[test]))
            else:
                # Linear scores can be averaged after scoring the four trials.
                predictions = classes[scores[groups].mean(axis=2).argmax(axis=2)]
                curve.append(np.mean(predictions == classes[:, None]))
        accuracy.append(curve)
    return 100 * np.mean(accuracy, axis=0)


def temporal_penalties():
    return np.repeat(config.LDA_TEMPORAL_RIDGE, config.bin_counts())


def evaluate(x, y, folds, sub_bins, bins=slice(None)):
    """Group the four short slices into one prediction per 250 ms bin."""
    penalties = temporal_penalties()
    x = x.reshape(len(y), x.shape[1], len(penalties), sub_bins)[:, :, bins].astype(float)
    return cross_validate(x, y, folds, config.LDA_SPATIAL_RIDGE, penalties[bins])
