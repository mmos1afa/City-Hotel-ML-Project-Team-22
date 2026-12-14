from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

# Let the file run directly (Run button / `python tests/...py`), not only
# via `python -m unittest` from the project root.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
from joblib import dump, load
from sklearn.dummy import DummyRegressor

from sklearn.ensemble import VotingRegressor

from regression.blending import calculate_fold_metrics, normalize_weights
class VotingRegressorTests(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((4, 2))
        self.models = [
            DummyRegressor(strategy="constant", constant=value).fit(self.X, np.zeros(4))
            for value in (10, 20, 60)
        ]

    def create_voting_regressor(self, weights=(2, 1, 1)):
        estimators = [
            (f"model_{index}", model)
            for index, model in enumerate(self.models)
        ]
        return VotingRegressor(
            estimators=estimators,
            weights=normalize_weights(weights),
        ).fit(self.X, np.zeros(4))

    def test_default_weights_are_2_1_1(self):
        regressor = VotingRegressor(
            estimators=[(f"model_{i}", model) for i, model in enumerate(self.models)],
            weights=normalize_weights(),
        ).fit(self.X, np.zeros(4))
        np.testing.assert_allclose(regressor.predict(self.X), [25] * 4)

    def test_custom_weights(self):
        regressor = self.create_voting_regressor([2, 1, 1])
        np.testing.assert_allclose(regressor.predict(self.X), [25] * 4)

    def test_rejects_invalid_weights(self):
        for weights in ([0, 0, 0], [-1, 1, 1], [1, 2], [1, np.nan, 1], [1, np.inf, 1]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                normalize_weights(weights)

    def test_voting_regressor_can_be_saved_and_loaded_for_inference(self):
        regressor = self.create_voting_regressor([2, 1, 1])
        with TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "voting_regressor.joblib"
            dump(regressor, artifact_path)
            loaded_regressor = load(artifact_path)

        np.testing.assert_allclose(loaded_regressor.predict(self.X), [25] * 4)

    def test_fold_metrics_average_folds_equally(self):
        y_true = np.array([0, 5, 10, 10, 20])
        y_pred = np.array([0, 5, 12, 13, 22])
        folds = [
            (np.array([3, 4]), np.array([0, 1, 2])),
            (np.array([0, 1, 2]), np.array([3, 4])),
        ]

        fold_scores = calculate_fold_metrics(y_true, y_pred, folds)

        np.testing.assert_allclose(fold_scores["MAE"], [2 / 3, 2.5])
        self.assertAlmostEqual(float(fold_scores["MAE"].mean()), 19 / 12)


if __name__ == "__main__":
    # verbosity=2 prints every test name with its result
    unittest.main(verbosity=2)
