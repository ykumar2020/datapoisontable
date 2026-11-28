"""Synthetic checks for the packaged code without network access or model fits."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from har import integrity_models, run_regeneration
from seeds import prepare_seeds, run_seeds, verify_seeds


class SeedsFixtures(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(1, 4), 10)
        self.train = np.random.default_rng(72).normal(size=(30, 7))

    def test_runner_matches_independent_regeneration(self):
        sample = run_seeds.regenerate(self.train, self.labels, np.random.default_rng(84))
        replay = verify_seeds.independently_regenerate(self.train, self.labels, np.random.default_rng(84))
        np.testing.assert_array_equal(sample, replay)
        for label in (1, 2, 3):
            authentic = self.train[self.labels == label]
            generated = sample[self.labels == label]
            for column in range(authentic.shape[1]):
                self.assertTrue(np.isin(generated[:, column], authentic[:, column]).all())

    def test_seed_fidelity_matches_independent_statistics(self):
        sample = run_seeds.regenerate(self.train, self.labels, np.random.default_rng(85))
        measured = run_seeds.fidelity(sample, self.train)
        independent = verify_seeds.fidelity_from_arrays(self.train, sample)
        for metric, expected in independent.items():
            self.assertAlmostEqual(measured[metric], expected)
        identity = run_seeds.fidelity(self.train, self.train)
        self.assertEqual(identity["mean_scaled_wasserstein"], 0.0)
        self.assertEqual(identity["correlation_rmse"], 0.0)

    def test_seed_archive_rejects_invalid_bytes(self):
        with self.assertRaisesRegex(ValueError, "ZIP checksum changed"):
            prepare_seeds.prepare(b"synthetic bytes")


class HARFixtures(unittest.TestCase):
    def test_temporal_generation_preserves_shape_and_band(self):
        labels = np.repeat(np.arange(2), 24)
        train = np.random.default_rng(33).normal(size=(len(labels), 128, 9)).astype(np.float32)
        compact = run_regeneration.latent(run_regeneration.basis(train))
        draws = list(run_regeneration.trajectories(compact, labels, 54))
        self.assertEqual([cycle for cycle, _ in draws], run_regeneration.LOCK["cycles"])
        first = draws[0][1]
        for arm in run_regeneration.LOCK["arms"]:
            np.testing.assert_array_equal(first[arm], first["one_shot"])
        self.assertFalse(np.array_equal(draws[1][1]["one_shot"], draws[1][1]["recursive"]))
        for _, arms in draws:
            for latent in arms.values():
                windows = run_regeneration.decode(latent)
                self.assertEqual(windows.shape, train.shape)
                self.assertTrue(np.isfinite(windows).all())
                self.assertLess(run_regeneration.high_gyro_energy(run_regeneration.basis(windows)), 1e-10)

    def test_har_features_and_utility(self):
        train = np.arange(3 * 128 * 9, dtype=np.float32).reshape(3, 128, 9)
        train_features, dev_features = integrity_models.features("har", train, train[-1:])
        np.testing.assert_array_equal(train_features, train.transpose(0, 2, 1))
        np.testing.assert_array_equal(dev_features, train_features[-1:])
        truth = np.tile(np.arange(6), 2)
        predicted = np.concatenate((truth[:6], np.roll(truth[6:], 1)))
        groups = np.repeat(np.arange(2), 6)
        utility = run_regeneration.utility(predicted, truth, groups)
        self.assertAlmostEqual(utility["accuracy"], accuracy_score(truth, predicted))
        self.assertAlmostEqual(utility["macro_f1"], f1_score(truth, predicted, average="macro"))
        self.assertAlmostEqual(utility["mean_participant_accuracy"], 0.5)

    def test_har_payload_rejects_invalid_bytes(self):
        with TemporaryDirectory() as root:
            test = Path(root) / "synthetic.npz"
            test.write_bytes(b"synthetic bytes")
            with self.assertRaisesRegex(ValueError, "differs from the locked cohort"):
                run_regeneration.load_inputs(test, Path(root) / "manifest.json")


if __name__ == "__main__":
    unittest.main()
