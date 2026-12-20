"""Zugvoegel LDA with separate channel and within-bin noise estimates."""

import config
import numpy as np


METHOD = "separable_lda_v2"
CLASSES = np.arange(1, 4)


def _regularize(cov, ridge):
    """Normalize to mean diagonal one. The omitted scale is common to all classes."""
    scale = cov.trace() / len(cov)
    if not np.isfinite(scale) or scale <= 0 or ridge <= 0:
        raise ValueError("LDA requires finite nonzero variance and positive regularization.")
    return cov / scale + ridge * np.eye(len(cov))


def fit(x, y, temporal_ridge):
    """Fit one bin of shape (training trials, channels, time slices).

    Approximate the within-class covariance by a spatial and a temporal factor.
    Solve for the class weights along each axis without building a 256 x 256 matrix.
    """
    n, channels, slices = x.shape
    if not (1 <= channels <= 64 and 1 <= slices <= 4):
        raise ValueError("Expected 1–64 channels and 1–4 slices per bin.")
    if not np.array_equal(np.unique(y), CLASSES):
        raise ValueError("Each training fold needs all three classes.")
    means = np.stack([x[y == c].mean(0) for c in CLASSES])
    noise = x - means[y - 1]
    spatial = noise.transpose(0, 2, 1).reshape(n * slices, channels)
    temporal = noise.reshape(n * channels, slices)
    space_cov = _regularize(spatial.T @ spatial, config.LDA_SPATIAL_RIDGE)
    time_cov = _regularize(temporal.T @ temporal, temporal_ridge)

    rhs = means.transpose(1, 0, 2).reshape(channels, -1)
    w = np.linalg.solve(space_cov, rhs).reshape(channels, 3, slices)
    w = np.linalg.solve(time_cov, w.reshape(-1, slices).T).T.reshape(w.shape)
    w = w.transpose(1, 0, 2)
    return w, -0.5 * (w * means).sum(axis=(1, 2))


def draw_indices(y, rng):
    """Use distinct held-out trials within each average and equal draws per class."""
    k = config.TRIALS_PER_PSEUDOTRIAL
    result = []
    for c in CLASSES:
        idx = np.flatnonzero(y == c)
        if len(idx) < k:
            raise ValueError(f"Only {len(idx)} held-out trials of class {c}, need {k}.")
        keys = rng.random((config.N_TEST_PSEUDOTRIALS, len(idx)))
        result.append(idx[np.argpartition(keys, k - 1, axis=1)[:, :k]])
    return np.stack(result)


def evaluate(x, y, folds, sub_bins, bins=slice(None)):
    """Score one decision per 250 ms window, reusing test draws across windows."""
    n_bins = (config.N_BINS_DECISION, config.N_BINS_RESPONSE, config.N_BINS_FEEDBACK)
    penalties = np.repeat(config.LDA_TEMPORAL_RIDGE, n_bins)
    if x.shape[-1] != len(penalties) * sub_bins:
        raise ValueError("Feature time axis does not match the configured phase bins.")
    x = x.reshape(len(y), x.shape[1], len(penalties), sub_bins)[:, :, bins].astype(float, copy=False)
    penalties = penalties[bins]
    rng = np.random.default_rng(config.RANDOM_SEED)
    parts = np.unique(folds)
    if len(parts) < 2:
        raise ValueError("Need at least two folds.")
    accuracy = np.empty((len(parts), len(penalties)))
    for i, f in enumerate(parts):
        test = folds == f
        train_x, train_y = x[~test], y[~test]
        test_x = x[test]
        indices = draw_indices(y[test], rng)
        for b, ridge in enumerate(penalties):
            w, offset = fit(train_x[:, :, b], train_y, ridge)
            scores = np.einsum("ncs,kcs->nk", test_x[:, :, b], w) + offset
            # A linear score of the mean equals the mean score of its trials.
            predictions = scores[indices].mean(axis=2).argmax(axis=-1)
            accuracy[i, b] = np.mean(predictions == np.arange(3)[:, None])
    return 100 * accuracy.mean(axis=0)
