from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from joblib import dump, load
from sklearn.dummy import DummyRegressor

from regression.blending import PredictionBlend, calculate_fold_metrics


class PredictionBlendTests(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((4, 2))
        self.models = [
            DummyRegressor(strategy="constant", constant=value).fit(self.X, np.zeros(4))
            for value in (10, 20, 60)
        ]

    def test_equal_average_of_fitted_models(self):
        np.testing.assert_allclose(PredictionBlend(self.models).predict(self.X), [30] * 4)

    def test_normalizes_custom_weights(self):
        blend = PredictionBlend(self.models, [2, 1, 1])
        np.testing.assert_allclose(blend.predict(self.X), [25] * 4)

    def test_zero_weight_excludes_model(self):
        blend = PredictionBlend(self.models, [1, 0, 0])
        np.testing.assert_allclose(blend.predict(self.X), [10] * 4)

    def test_rejects_invalid_weights(self):
        for weights in ([0, 0, 0], [-1, 1, 1], [1, 2], [1, np.nan, 1], [1, np.inf, 1]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                PredictionBlend(self.models, weights)

    def test_requires_three_models(self):
        with self.assertRaises(ValueError):
            PredictionBlend(self.models[:2])

    def test_blend_can_be_saved_and_loaded_for_inference(self):
        blend = PredictionBlend(self.models, [2, 1, 1])
        with TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "blend.joblib"
            dump(blend, artifact_path)
            loaded_blend = load(artifact_path)

        np.testing.assert_allclose(loaded_blend.predict(self.X), [25] * 4)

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
    unittest.main()
