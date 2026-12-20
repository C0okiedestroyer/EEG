"""Checks for the decoder used by the main Zugvoegel pipeline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
import numpy as np

from pipeline import decode, lda


class TeamLDATests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.y = np.tile(np.repeat([1, 2, 3], 8), 3)
        self.folds = np.repeat(np.arange(3), 24)

    def test_weights_match_small_explicit_covariance(self):
        # A six-dimensional example checks axis order and class offsets independently.
        x = self.rng.normal(size=(len(self.y), 3, 2))
        means = np.stack([x[self.y == c].mean(0) for c in (1, 2, 3)])
        noise = x - means[self.y - 1]
        s = sum(r @ r.T for r in noise)
        t = sum(r.T @ r for r in noise)
        cov = np.kron(s / np.diag(s).mean() + config.LDA_SPATIAL_RIDGE * np.eye(3),
                      t / np.diag(t).mean() + .1 * np.eye(2))
        m = means.reshape(3, 6)
        expected = np.linalg.solve(cov, m.T).T
        w, offset = lda.fit(x, self.y, .1)
        np.testing.assert_allclose(w.reshape(3, 6), expected)
        np.testing.assert_allclose(offset, -.5 * np.sum(expected * m, axis=1))

    def test_hardware_limit_and_singular_reference(self):
        x = self.rng.normal(size=(len(self.y), 64, 4))
        x -= x.mean(axis=1, keepdims=True)
        with patch("numpy.linalg.solve", wraps=np.linalg.solve) as solve:
            w, _ = lda.fit(x, self.y, 1)
            self.assertTrue(np.isfinite(w).all())
            self.assertEqual([call.args[0].shape for call in solve.call_args_list], [(64, 64), (4, 4)])
        with self.assertRaises(ValueError):
            lda.fit(x.reshape(len(x), -1, 1), self.y, .1)

    def test_phase_penalties_and_training_only(self):
        x = self.rng.normal(size=(len(self.y), 3, 80))
        x[:, 0, :] = self.folds[:, None]
        seen = []
        fit = lda.fit

        def check(train, labels, ridge):
            seen.append((set(train[:, 0, 0]), ridge))
            return fit(train, labels, ridge)

        with patch.object(lda, "fit", check):
            curve = lda.evaluate(x, self.y, self.folds, 4)
        self.assertEqual(len(curve), 20)
        for f in range(3):
            block = seen[f*20:(f+1)*20]
            self.assertTrue(all(ids == {0, 1, 2} - {f} for ids, _ in block))
            self.assertEqual([r for _, r in block], [1.] * 16 + [.1] * 4)

    def test_same_trials_and_no_replacement_within_average(self):
        idx = lda.draw_indices(self.y, self.rng)
        self.assertEqual(idx.shape, (3, 500, 4))
        self.assertTrue((np.diff(np.sort(idx, axis=2), axis=2) > 0).all())
        self.assertTrue((self.y[idx] == np.arange(1, 4)[:, None, None]).all())
        with self.assertRaises(ValueError):
            lda.draw_indices(np.repeat([1, 2, 3], 3), self.rng)

    def test_feedback_only_matches_original_windows_and_draws(self):
        x = self.rng.normal(size=(len(self.y), 4, 80))
        full = lda.evaluate(x, self.y, self.folds, 4)
        feedback = lda.evaluate(x, self.y, self.folds, 4, bins=slice(-4, None))
        np.testing.assert_array_equal(feedback, full[-4:])

    def test_step_three_routes_team_and_author_separately(self):
        x = self.rng.normal(size=(len(self.y), 2, 80))
        labels = self.y.copy()
        labels[0] = 0
        with patch.object(lda, "evaluate", return_value=np.full(20, 40.)) as model:
            out = decode.decode_target(x, labels, sub_bins=4, block_ids=self.folds)
            self.assertEqual(out["n_trials_used"], len(labels) - 1)
            self.assertEqual(model.call_count, 2)
            np.testing.assert_array_equal(model.call_args.args[2], self.folds[1:])
            with patch.object(decode, "_eval_author_cv", return_value=np.full(20, 35.)) as author:
                ref = decode.decode_target(x[:, :, ::4], labels, author_mode=True)
                author.assert_called_once()
                self.assertEqual(model.call_count, 2)
                self.assertNotIn("blocked", ref)

    def test_old_settings_and_changed_penalties_invalidate_results(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "AUTHOR_MODE", False):
            p = Path(tmp)
            for name in ("p_a_clean_raw.fif", "p_a_ica_labels.csv", "events.tsv", "p_a_lda_decoding.npz"):
                (p / name).touch()
            qc = p / "03_decode_qc.json"
            qc.write_text(json.dumps({"lda_shrinkage": "auto"}))
            self.assertFalse(decode._is_cached(p, "p", "a"))
            qc.write_text(json.dumps(dict(decode._current_decode_settings(), n_muscle_ics=0)))
            with patch.object(config, "get_pair_paths", return_value={"events_tsv": p / "events.tsv"}):
                self.assertTrue(decode._is_cached(p, "p", "a"))
                with patch.object(config, "LDA_TEMPORAL_RIDGE", (.5, .5, .5)):
                    self.assertFalse(decode._is_cached(p, "p", "a"))
