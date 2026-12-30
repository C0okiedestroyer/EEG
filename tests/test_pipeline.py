"""Self-contained unit tests for the improved Zugvoegel EEG pipeline."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

import config
from pipeline import decode, features, group, lda, outcomes, report, utils


class SeparableLDATests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.y = np.tile(np.repeat([1, 2, 3], 8), 3)
        self.folds = np.repeat(np.arange(3), 24)

    def test_fit_matches_explicit_kronecker_covariance(self):
        x = self.rng.normal(size=(len(self.y), 3, 2))
        means = np.stack([x[self.y == c].mean(0) for c in lda.CLASSES])
        noise = x - means[self.y - 1]
        spatial = sum(r @ r.T for r in noise)
        temporal = sum(r.T @ r for r in noise)
        cov = np.kron(
            spatial / np.diag(spatial).mean() + config.LDA_SPATIAL_RIDGE * np.eye(3),
            temporal / np.diag(temporal).mean() + 0.1 * np.eye(2),
        )
        m = means.reshape(3, 6)
        expected = np.linalg.solve(cov, m.T).T
        weights, offsets = lda.fit(x, self.y, 0.1)
        np.testing.assert_allclose(weights.reshape(3, 6), expected)
        np.testing.assert_allclose(offsets, -0.5 * np.sum(expected * m, axis=1))

    def test_matrix_size_guard_64x64_and_4x4(self):
        x = self.rng.normal(size=(len(self.y), 64, 4))
        x -= x.mean(axis=1, keepdims=True)
        with patch("numpy.linalg.solve", wraps=np.linalg.solve) as solve:
            weights, _ = lda.fit(x, self.y, 1.0)
            self.assertTrue(np.isfinite(weights).all())
            self.assertEqual([c.args[0].shape for c in solve.call_args_list], [(64, 64), (4, 4)])
        with self.assertRaises(ValueError):
            lda.fit(x.reshape(len(x), 256, 1), self.y, 0.1)
        with self.assertRaises(ValueError):
            lda.fit(self.rng.normal(size=(len(self.y), 8, 5)), self.y, 0.1)

    def test_evaluate_phase_penalties_and_fold_isolation(self):
        x = self.rng.normal(size=(len(self.y), 3, 80))
        x[:, 0, :] = self.folds[:, None]
        seen = []
        orig_fit = lda.fit

        def spy(train, labels, temporal_ridge, spatial_ridge=None, classes=lda.CLASSES):
            seen.append((set(train[:, 0, 0]), temporal_ridge))
            return orig_fit(train, labels, temporal_ridge, spatial_ridge, classes)

        with patch.object(lda, "fit", spy):
            curve = lda.evaluate(x, self.y, self.folds, 4)
        self.assertEqual(len(curve), 20)
        for f in range(3):
            block = seen[f * 20 : (f + 1) * 20]
            self.assertTrue(all(ids == {0, 1, 2} - {f} for ids, _ in block))
            self.assertEqual([r for _, r in block], [1.0] * 16 + [0.1] * 4)

    def test_draw_indices_without_replacement(self):
        idx = lda.draw_indices(self.y, self.rng)
        self.assertEqual(idx.shape, (3, config.N_TEST_PSEUDOTRIALS, config.TRIALS_PER_PSEUDOTRIAL))
        self.assertTrue((np.diff(np.sort(idx, axis=2), axis=2) > 0).all())
        self.assertTrue((self.y[idx] == np.arange(1, 4)[:, None, None]).all())
        with self.assertRaises(ValueError):
            lda.draw_indices(np.repeat([1, 2, 3], 3), self.rng)


class FeatureTests(unittest.TestCase):
    def test_trial_history_preserved_before_artifact_rejection(self):
        sfreq = config.RESAMPLE_SFREQ
        n_trials = 10
        step = 6.0
        onsets = np.array([1.0 + i * step for i in range(n_trials)])
        data = np.zeros((2, int((onsets[-1] + 6.0) * sfreq)))
        # Inject a huge artifact into trial index 1 (second trial).
        s0 = int(onsets[1] * sfreq)
        data[0, s0 : s0 + int(sfreq)] = 5e-3  # 5000 uV swing
        info = mne.create_info(["C3", "C4"], sfreq, ch_types="eeg")
        raw = mne.io.RawArray(data, info, verbose=False)
        events = pd.DataFrame(
            {
                "trial_num": np.arange(1, n_trials + 1),
                "onset": onsets,
                "player1_resp": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
                "player2_resp": [3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
                "outcome": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            }
        )
        epochs = features.create_trial_epochs(raw, events, "player1", reject_uv=250.0)
        self.assertNotIn(1, epochs.selection.tolist())
        # Trial index 2 must still see trial index 1's actual moves (own=2, opp=1).
        row2 = epochs.metadata.loc[epochs.selection == 2].iloc[0]
        self.assertEqual(row2["own_prev_resp"], 2)
        self.assertEqual(row2["opp_prev_resp"], 1)

    def test_get_muscle_components_threshold_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # Case 1: confident muscle IC >= 0.80 exists -> no fallback.
            csv_strict = p / "strict.csv"
            pd.DataFrame(
                {
                    "component": ["ICA000", "ICA001", "ICA002"],
                    "predicted_label": ["muscle artifact", "muscle artifact", "brain"],
                    "probability": [0.91, 0.55, 0.99],
                }
            ).to_csv(csv_strict, index=False)
            res = features.get_muscle_components(csv_strict)
            self.assertFalse(res["fallback"])
            self.assertEqual(res["threshold"], config.ICLABEL_MUSCLE_PROB)
            self.assertEqual(res["components"], ["ICA000"])
            self.assertEqual(res["probabilities"], [0.91])

            # Case 2: only below-threshold muscle ICs -> fallback=True.
            csv_fb = p / "fallback.csv"
            pd.DataFrame(
                {
                    "component": ["ICA000", "ICA001"],
                    "predicted_label": ["muscle artifact", "muscle artifact"],
                    "probability": [0.62, 0.44],
                }
            ).to_csv(csv_fb, index=False)
            res_fb = features.get_muscle_components(csv_fb)
            self.assertTrue(res_fb["fallback"])
            self.assertEqual(res_fb["components"], ["ICA000", "ICA001"])
            self.assertEqual(res_fb["probabilities"], [0.62, 0.44])


class CacheAndArchiveTests(unittest.TestCase):
    def test_atomic_save_and_archive_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.npz"
            utils.save_npz(path, a=np.arange(10), b=np.ones((2, 3)))
            self.assertIsNone(utils.archive_reason(path, ("a", "b")))
            self.assertIn("Missing c", utils.archive_reason(path, ("a", "c")))
            self.assertFalse(path.with_suffix(".npz.tmp").exists())

            # Detect truncated/corrupt archive.
            bad = Path(tmp) / "bad.npz"
            bad.write_bytes(b"not a zip archive")
            self.assertIn("Cannot read", utils.archive_reason(bad, ("a",)))

            # Detect corrupted CRC inside a small compressed NPZ payload.
            corrupt = Path(tmp) / "corrupt.npz"
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                arr_bytes = io.BytesIO()
                np.save(arr_bytes, np.arange(50, dtype=np.float64))
                zf.writestr("a.npy", arr_bytes.getvalue())
            raw_bytes = bytearray(buf.getvalue())
            # Flip a byte inside the compressed payload area.
            raw_bytes[40] ^= 0xFF
            corrupt.write_bytes(bytes(raw_bytes))
            self.assertIsNotNone(utils.archive_reason(corrupt, ("a",)))

    def test_cache_reason_detects_changed_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.txt"
            out = Path(tmp) / "out.txt"
            qc = Path(tmp) / "qc.json"
            src.write_text("x", encoding="utf-8")
            out.write_text("y", encoding="utf-8")
            utils.save_json({"n_cv_folds": 10, "seed": 42}, qc)
            self.assertIsNone(utils.cache_reason([src], [out], qc=qc, settings={"n_cv_folds": 10, "seed": 42}))
            self.assertIn(
                "Changed n_cv_folds",
                utils.cache_reason([src], [out], qc=qc, settings={"n_cv_folds": 6, "seed": 42}),
            )


class OutcomesAndGroupTests(unittest.TestCase):
    def test_previous_outcome_and_matched_rounds(self):
        meta = pd.DataFrame(
            {
                "onset": [1.0, 7.0, 13.0, 30.0, 36.0, 42.0, 48.0],
                "own_prev_resp": [0, 1, 2, 0, 2, 1, 1],
                "opp_prev_resp": [0, 3, 2, 0, 1, 1, 3],  # idx1: R>S(2); idx2: draw(1); idx4: P>R(2); idx6: R>S(2)
                "is_block_start": [True, False, False, True, False, False, False],
                "player1_rt": [0.5, 0.4, 0.6, 100.0, 0.5, 0.5, 100.0],  # idx3 (outcome round) missing RT; idx6 (next round) missing RT
                "player2_rt": [0.5, 0.4, 0.6, 0.5, 0.5, 0.5, 0.5],
            }
        )
        meta["prev_outcome"] = outcomes.previous_outcome(meta)
        np.testing.assert_array_equal(meta["prev_outcome"].to_numpy(), [0, 2, 1, 0, 2, 1, 2])
        # 0->1: valid. 3->4: Feedback round 3 has missing RT (100 s). 5->6: Feedback round 5 valid, Decision round 6 missing RT allowed.
        matched = outcomes.matched_rounds(meta)
        np.testing.assert_array_equal(matched, [0, 5])

        # Dropping row 1 breaks consecutive indexing for 0 -> 2; transition 5 -> 6 shifts to position 4.
        dropped = meta.drop(index=1)
        np.testing.assert_array_equal(outcomes.matched_rounds(dropped), [4])

    def test_group_stats_pair_means_subset_folder_and_ties(self):
        scores = np.array([[30.0, 40.0], [34.0, 44.0], [36.0, 38.0], [38.0, 42.0]])
        np.testing.assert_allclose(group.pair_means(scores), [[32.0, 42.0], [37.0, 40.0]])
        with self.assertRaises(ValueError):
            group.pair_means(scores[:3])

        lo, hi = group.confidence_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertLess(lo, 3.0)
        self.assertGreater(hi, 3.0)
        self.assertTrue(np.isnan(group.confidence_interval([3.0])[0]))
        self.assertTrue(np.isnan(group.bayes_factor_1sample([3.0])))
        bf_high = group.bayes_factor_1sample([55.0, 57.0, 56.0, 58.0, 54.0, 59.0], mu0=50.0)
        self.assertGreater(bf_high, 10.0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "DERIV_ROOT", Path(tmp)):
            self.assertEqual(group.folder_for(config.ALL_VALID_PAIRS), Path(tmp) / "zugvoegel" / "group")
            self.assertEqual(group.folder_for(["sub-02", "sub-01"]), Path(tmp) / "zugvoegel" / "group" / "subsets" / "01_02")
            with self.assertRaises(ValueError):
                group.folder_for(["sub-10"])

        # Tied match returns Tie role for both players.
        tie_events = pd.DataFrame({"outcome": [2, 3, 1]})
        self.assertEqual(utils.summarize_match(tie_events)["roles"], {"player1": "Tie", "player2": "Tie"})


class PlotAndReportTests(unittest.TestCase):
    def test_plot_dyad_lda_without_null_keys_and_build_pair_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            bids = Path(tmp) / "bids"
            deriv = Path(tmp) / "deriv"
            pair = "sub-01"
            (bids / pair / "eeg").mkdir(parents=True)
            events = pd.DataFrame({"trial_num": [1, 2, 3], "onset": [1.0, 7.0, 13.0], "outcome": [2, 2, 3]})
            events.to_csv(bids / pair / "eeg" / f"{pair}_task-RPS_events.tsv", sep="\t", index=False)

            times = config.get_bin_centers()
            for player in config.PLAYERS:
                p_dir = deriv / "zugvoegel" / pair / player
                p_dir.mkdir(parents=True)
                arrays = {"bin_centers": times}
                for key, _ in decode.DECODING_PANELS:
                    arrays[f"{key}_mean"] = np.full(len(times), 36.0 if player == "player1" else 44.0, dtype=np.float32)
                    arrays[f"{key}_blocked"] = np.full(len(times), 34.0, dtype=np.float32)
                utils.save_npz(p_dir / f"{pair}_{player}_lda_decoding.npz", **arrays)
                utils.save_json(
                    {"biosemi_box": 2 if player == "player1" else 1, "bads_from_participants_tsv": []},
                    p_dir / "01_split_qc.json",
                )
                utils.save_json(
                    {"bads_interpolated_before_car": [], "excluded_eye_components": [0]},
                    p_dir / "02_ica_qc.json",
                )
                utils.save_json(
                    {
                        "peak_accuracy_pct": {
                            "own_resp": {"peak_pct": 40.0, "peak_time_s": 2.375},
                            "opp_resp": {"peak_pct": 44.0, "peak_time_s": 4.375},
                        },
                        "muscle_peak_accuracy_pct": {},
                    },
                    p_dir / "03_decode_qc.json",
                )
                utils.save_json(
                    {"current_trial_summary": {"Own Move": {"peak_rho": 0.08, "peak_time_s": 2.375}}},
                    p_dir / "04_rsa_qc.json",
                )

            with patch.object(config, "BIDS_ROOT", bids), patch.object(config, "DERIV_ROOT", deriv):
                out_png = decode.plot_dyad_lda_comparison(pair)
                self.assertIsNotNone(out_png)
                self.assertTrue(out_png.is_file())
                summary = report.build_pair_summary(pair)
                self.assertEqual(len(summary), 2)
                self.assertEqual(summary.loc[0, "Peak Muscle LDA"], "N/A")
                self.assertIn("44.0%", summary.loc[0, "Peak Opp LDA"])


if __name__ == "__main__":
    unittest.main()
