"""Run with python -m unittest discover -s tests from the repository root."""

import unittest
from unittest.mock import patch

import config
import mne
import numpy as np
import pandas as pd

from pipeline import decode, validation as v
from pipeline.utils import build_trial_metadata


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.y = np.tile(np.repeat([1, 2, 3], 12), 3)
        self.folds = np.repeat(np.arange(3), 36)

    def test_pre_rejection_history_and_blocks(self):
        i = np.arange(480)
        events = pd.DataFrame(dict(onset=i * 5 + (i // 40) * 10,
                                   player1_resp=np.full(480, 1), player2_resp=np.full(480, 3)))
        events.loc[4, "player1_resp"] = 0
        meta = build_trial_metadata(events, "player1")
        self.assertEqual(v.previous_outcome(meta)[5], 0)
        self.assertEqual(v.previous_outcome(meta)[6], 2)
        self.assertEqual(v.previous_outcome(build_trial_metadata(events, "player2"))[6], 3)
        np.testing.assert_array_equal(v.previous_outcome(meta)[::40], 0)
        # Entire missing blocks cannot move later trials into another fold.
        keep = np.r_[0:40, 81:480]
        np.testing.assert_array_equal(v.block_folds(meta)[keep], keep // 80)
        with self.assertRaises(ValueError):
            v.block_folds(meta.iloc[keep])

    def test_distinct_trials_inside_each_draw(self):
        selected = v.draws(self.y, 100, self.rng)
        self.assertEqual(selected.shape, (3, 100, 4))
        for c, indices in enumerate(selected, start=1):
            self.assertTrue(np.all(self.y[indices] == c))
            self.assertTrue(np.all(np.diff(np.sort(indices), axis=1) > 0))
        with self.assertRaises(ValueError):
            v.draws(np.repeat([1, 2, 3], 3), 20, self.rng)

    def test_mixing_preserves_fold_counts(self):
        labels = self.rng.integers(1, 4, size=473)
        folds = np.arange(len(labels)) // 80
        mixed = v.mix_blocks(labels, folds)
        self.assertFalse(np.array_equal(mixed, folds))
        np.testing.assert_array_equal(mixed, v.mix_blocks(labels, folds))
        for c in v.CLASSES:
            np.testing.assert_array_equal(np.bincount(mixed[labels == c]),
                                          np.bincount(folds[labels == c]))

    def test_paper_folds_stay_disjoint(self):
        # Encode original fold ID in a constant channel that survives averaging.
        x = self.rng.normal(size=(len(self.y), 3, 1, 1))
        x[:, 0, 0, 0] = self.folds
        train = []
        fit = v.fit_lda

        def check(data, labels):
            self.assertEqual(len(data), 2 * 3 * v.PAPER_DRAWS)
            train.append(set(data[:, 0, 0]))
            return fit(data, labels)

        with patch.object(v, "fit_lda", check):
            v.cross_validate(x, self.y, self.folds, paper=True)
        self.assertEqual(train, [{1, 2}, {0, 2}, {0, 1}])

    def test_one_slice_matches_regularized_discriminant(self):
        x = self.rng.normal(size=(len(self.y), 5))
        means = np.stack([x[self.y == c].mean(0) for c in v.CLASSES])
        noise = x - means[self.y - 1]
        cov = noise.T @ noise / len(x)
        coef = np.linalg.solve(cov + np.eye(5) * 0.01 * cov.trace() / 5, means.T)
        expected = x @ coef - 0.5 * (coef.T * means).sum(1)
        w, bias = v.fit_lda(x[..., None], self.y)
        np.testing.assert_allclose(v.scores(x[..., None], w, bias), expected, atol=1e-12)

    def test_temporal_reversal_and_size_limit(self):
        x = self.rng.normal(size=(len(self.y), 64, 1, 4))
        x[np.arange(len(x)), self.y - 1, 0, :] += [6, 6, -6, -6]
        with patch("numpy.linalg.solve", wraps=np.linalg.solve) as solve:
            result = v.cross_validate(x, self.y, self.folds)
            self.assertTrue(all(call.args[0].shape == (64, 64) for call in solve.call_args_list))
        self.assertGreater(result["accuracy"][0], 95)
        with self.assertRaises(ValueError):
            v.fit_lda(x.reshape(len(x), 256, 1), self.y)

    def test_baseline_alone_can_create_decision_decoding(self):
        # Each class has exactly the same post-onset observations within each fold.
        post = np.tile(self.rng.normal(size=(12, 3, 2, 1)), (9, 1, 1, 1))
        base = np.eye(3)[self.y - 1] * 5
        corrected = post - base[:, :, None, None]
        result = v.cross_validate(corrected, self.y, self.folds, baseline=base)
        self.assertGreater(result["accuracy"].min(), 95)
        np.testing.assert_allclose(result["post"], 0, atol=1e-12)
        np.testing.assert_allclose(result["margin"], result["subtracted"])

    def test_recover_filtered_samples_at_decision_onset(self):
        sf = int(config.RESAMPLE_SFREQ)
        data = self.rng.normal(size=(2, 7 * sf)) * 1e-6
        raw = mne.io.RawArray(data, mne.create_info(["C3", "C4"], sf, "eeg"), verbose=False)
        events = pd.DataFrame(dict(onset=[1.0], player1_resp=[1], player2_resp=[3]))
        full = decode.create_trial_epochs(raw, events, "player1")
        stop = full.time_as_index(0.0, use_rounding=True)[0] + 1
        baseline = full.get_data(copy=False)[:, :, :stop].mean(-1)
        phases = decode.split_phases(full)
        x = decode.bin_all_phases(phases, sub_bins=4)
        expected = data[:, sf:3 * sf].reshape(2, 32, 16).mean(-1)
        np.testing.assert_allclose(x[0, :, :32] + baseline[0, :, None], expected, atol=1e-12)

    def test_group_uses_complete_pairs_and_signed_winner_differences(self):
        from pipeline.validation_group import phase_table

        a = np.broadcast_to(np.array([[36, 34], [33, 37], [35, 36]])[:, :, None], (3, 2, 20))
        curves = {f"{method}_{target}": a for target in v.MOVES
                  for method in ("direct", "pooled", "split", "stratified")}
        for target in v.HISTORY:
            curves[f"direct_{target}"] = a
            curves[f"uncorrected_{target}"] = a[:, :, :8] - 1
        muscle = a.astype(float)
        muscle[1, 0] = np.nan
        curves["muscle_own_resp"] = muscle
        with patch("pipeline.validation_group.bayes_factor_1sample", return_value=1):
            table = phase_table(curves, np.array([1, -1, 1]))
        data = table[table.window == "Decision"].set_index(["target", "measure"])
        self.assertEqual(data.loc[("own_resp", "muscle"), "n_pairs"], 2)
        self.assertAlmostEqual(data.loc[("own_resp", "muscle"), "mean"], 35.25)
        self.assertAlmostEqual(data.loc[("opp_prev_resp", "pooled winner - loser"), "mean"], 5 / 3)
        self.assertAlmostEqual(data.loc[("prev_outcome", "direct - uncorrected"), "mean"], 1)


if __name__ == "__main__":
    unittest.main()
