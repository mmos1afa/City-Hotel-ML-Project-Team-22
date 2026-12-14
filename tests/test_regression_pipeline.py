from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd
from joblib import load

from regression.blending import train_blend
from regression.evaluation import matches
from regression.hybrid_model import train_hybrid
from regression.models import build_regression_pipeline, get_baseline_regression_models
from regression.splitting import make_split_bundle
from regression.tuning import TRIALS_PER_MODEL
from regression.workflow import BLEND_ARTIFACT, HYBRID_ARTIFACT, load_best_parameters

PARAMETERS = {
    "Random Forest": {"n_estimators": 5},
    "Gradient Boosting": {"n_estimators": 5},
    "XGBoost": {"n_estimators": 5},
}


def make_data(rows=150):
    days = np.arange(rows)
    return pd.DataFrame({
        "DaysSinceDay0": days,
        "LeadTime": days % 3,
        "Meal": np.where(days % 4 == 0, "BB", "HB"),
        "ADR": 70.0 + days + np.sin(days),
    })


class PipelineTests(unittest.TestCase):
    def test_trial_counts(self):
        self.assertEqual(TRIALS_PER_MODEL, {
            "Linear Regression": 10, "Random Forest": 30,
            "Gradient Boosting": 30, "XGBoost": 30,
        })

    def test_no_model_has_early_stopping(self):
        models = get_baseline_regression_models()
        self.assertIsNone(models["Gradient Boosting"].n_iter_no_change)
        self.assertIsNone(models["XGBoost"].early_stopping_rounds)
        self.assertFalse(models["MLP Regressor"].early_stopping)

    def test_evaluation_accepts_every_fresh_baseline_model(self):
        data = make_data(60)
        X, y = data.drop(columns="ADR"), data["ADR"]
        for name, model in get_baseline_regression_models().items():
            with self.subTest(model=name):
                if name == "MLP Regressor":
                    model.set_params(max_iter=2)
                pipeline = build_regression_pipeline(X, model).fit(X, y)
                self.assertTrue(matches(pipeline, list(X.columns), {}))
                self.assertFalse(matches(pipeline, list(X.columns)[:-1], {}))

    def test_missing_saved_parameters_are_reported(self):
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "tuning"):
            load_best_parameters(Path(directory), ("XGBoost",))

    def test_blend_and_hybrid_save_loadable_models(self):
        bundle = make_split_bundle(make_data(), "random")
        X, y, folds = bundle.X_train, bundle.y_train, bundle.cv_folds
        with TemporaryDirectory() as directory:
            path = Path(directory)
            train_blend(X, y, folds, PARAMETERS, path)
            train_hybrid(X, y, folds, PARAMETERS["XGBoost"], path)
            for artifact in (BLEND_ARTIFACT, HYBRID_ARTIFACT):
                self.assertEqual(len(load(path / artifact).predict(bundle.X_test)), len(bundle.X_test))
            forest = load(path / HYBRID_ARTIFACT).random_forest_pipeline_.named_steps["model"]
            self.assertEqual(forest.n_estimators, 100)


if __name__ == "__main__":
    unittest.main()
