from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

PROJECT_DIR = Path(__file__).resolve().parent.parent
REGRESSION_DIR = PROJECT_DIR / "regression"
for path in (PROJECT_DIR, REGRESSION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score
from xgboost import XGBRegressor

from regression.features import add_day_of_booking
from regression.models import (
    EarlyStoppingXGBRegressor,
    MAX_TREES,
    build_regression_model,
    build_regression_pipeline,
    get_regression_models,
    get_tree_count,
    suggest_regression_parameters,
)
from regression.tuning import TRIALS_PER_MODEL, cross_validate_mae


def make_data(rows=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "LeadTime": rng.integers(0, 300, rows),
        "DaysSinceDay0": rng.integers(0, 790, rows),
        "Meal": rng.choice(["BB", "HB", "SC"], rows),
    })
    y = pd.Series(
        50 + 0.1 * X["DaysSinceDay0"] - 0.05 * X["LeadTime"]
        + (X["Meal"] == "HB") * 20 + rng.normal(0, 5, rows)
    )
    return X, y


class DayofBookingTests(unittest.TestCase):
    def test_formula_rows_and_position(self):
        df = pd.DataFrame({"DaysSinceDay0": [10, 0, 500], "Adults": [2, 1, 2],
                           "LeadTime": [3, 20, 0], "ADR": [90.0, 80.0, 100.0]})
        result = add_day_of_booking(df)
        self.assertEqual(result["DayofBooking"].tolist(), [7, -20, 500])
        self.assertEqual(list(result.columns),
                         ["DaysSinceDay0", "DayofBooking", "Adults", "LeadTime", "ADR"])
        pd.testing.assert_frame_equal(result.drop(columns="DayofBooking"), df)
        self.assertNotIn("DayofBooking", df.columns)  # input not modified

    def test_existing_column_is_verified_not_overwritten(self):
        df = add_day_of_booking(pd.DataFrame({"DaysSinceDay0": [5], "LeadTime": [2]}))
        pd.testing.assert_frame_equal(add_day_of_booking(df), df)
        df.loc[0, "DayofBooking"] = 99
        with self.assertRaises(ValueError):
            add_day_of_booking(df)

    def test_missing_input_stays_missing(self):
        df = pd.DataFrame({"DaysSinceDay0": [5.0, np.nan], "LeadTime": [2.0, 1.0]})
        result = add_day_of_booking(df)
        self.assertEqual(result["DayofBooking"].iloc[0], 3)
        self.assertTrue(np.isnan(result["DayofBooking"].iloc[1]))


class SearchSpaceTests(unittest.TestCase):
    class HighestTrial:
        """Fake Optuna trial that always picks the largest allowed value."""
        def suggest_int(self, name, low, high, step=1):
            return high

        def suggest_float(self, name, low, high, log=False):
            return high

        def suggest_categorical(self, name, choices):
            return choices[-1]

    def test_tree_limit_is_700(self):
        self.assertEqual(MAX_TREES, 700)
        for model_name in ("Random Forest", "Gradient Boosting", "XGBoost"):
            parameters = suggest_regression_parameters(self.HighestTrial(), model_name)
            self.assertEqual(parameters["n_estimators"], 700, model_name)

    def test_trial_counts(self):
        self.assertEqual(TRIALS_PER_MODEL, {
            "Random Forest": 30, "Gradient Boosting": 35, "XGBoost": 35,
        })
        self.assertTrue(set(TRIALS_PER_MODEL) <= set(get_regression_models()))


class EarlyStoppingTests(unittest.TestCase):
    def test_baselines_have_no_early_stopping(self):
        models = get_regression_models()
        self.assertIsNone(models["Gradient Boosting"].n_iter_no_change)
        self.assertIs(type(models["XGBoost"]), XGBRegressor)
        self.assertEqual(models["XGBoost"].early_stopping_rounds, None)

    def test_random_forest_has_no_early_stopping(self):
        X, y = make_data()
        model = build_regression_model("Random Forest", {"n_estimators": 20})
        build_regression_pipeline(X, model).fit(X, y)
        self.assertEqual(get_tree_count(model), (20, False))

    def test_gradient_boosting_stops_before_limit(self):
        X, y = make_data()
        model = build_regression_model(
            "Gradient Boosting", {"n_estimators": 700, "learning_rate": 0.3}
        )
        self.assertEqual(
            (model.n_iter_no_change, model.validation_fraction, model.tol),
            (10, 0.1, 1e-4),
        )
        build_regression_pipeline(X, model).fit(X, y)
        trees, stopped = get_tree_count(model)
        self.assertTrue(stopped)
        self.assertLess(trees, 700)

    def test_xgboost_stops_and_predicts_with_best_iteration(self):
        X, y = make_data()
        model = build_regression_model("XGBoost", {"learning_rate": 0.3})
        self.assertIsInstance(model, EarlyStoppingXGBRegressor)
        self.assertEqual((model.n_estimators, model.early_stopping_rounds), (700, 50))
        pipeline = build_regression_pipeline(X, model).fit(X, y)
        self.assertTrue(model.stopped_early_)
        self.assertEqual(model.n_trees_, model.best_iteration_ + 1)
        self.assertEqual(model.n_trees_built_, model.best_iteration_ + 1 + 50)
        X_processed = pipeline.named_steps["preprocessor"].transform(X)
        best = model.model_.predict(X_processed, iteration_range=(0, model.n_trees_))
        last = model.model_.predict(
            X_processed, iteration_range=(0, model.n_trees_built_)
        )
        np.testing.assert_allclose(pipeline.predict(X), best)
        self.assertFalse(np.allclose(best, last))

    def test_xgboost_early_stopping_uses_only_its_training_rows(self):
        seen = []

        class Recorder(EarlyStoppingXGBRegressor):
            def fit(self, X, y):
                seen.append(len(X))
                return super().fit(X, y)

        X, y = make_data(rows=500)
        model = Recorder(n_estimators=30, learning_rate=0.3)
        pipeline = build_regression_pipeline(X, model)
        cross_validate_mae(pipeline, X, y)
        # Each fit gets only the 400-row training fold, never the outer validation fold
        self.assertEqual(seen, [400] * 5)
        fitted = build_regression_pipeline(X, clone(model)).fit(X, y)
        self.assertEqual(fitted.named_steps["model"].model_.n_features_in_,
                         fitted.named_steps["preprocessor"].transform(X).shape[1])

    def test_fold_loop_matches_cross_val_score(self):
        X, y = make_data()
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        for model in (GradientBoostingRegressor(n_estimators=20, random_state=42),
                      build_regression_model("Random Forest", {"n_estimators": 10})):
            pipeline = build_regression_pipeline(X, model)
            expected = -cross_val_score(pipeline, X, y, cv=cv,
                                        scoring="neg_mean_absolute_error").mean()
            self.assertAlmostEqual(cross_validate_mae(pipeline, X, y, cv)["mae"], expected)

    def test_saved_xgboost_pipeline_loads_in_every_script_style(self):
        X, y = make_data()
        pipeline = build_regression_pipeline(
            X, build_regression_model("XGBoost", {"n_estimators": 40})
        ).fit(X, y)
        expected = pipeline.predict(X.head(3))
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "xgboost.joblib"
            data_path = Path(directory) / "X.pkl"
            dump(pipeline, model_path)
            X.head(3).to_pickle(data_path)
            # Exercise the legacy script import and the package import.
            for setup in (
                f"sys.path.append({str(REGRESSION_DIR)!r}); import models",
                f"sys.path.insert(0, {str(PROJECT_DIR)!r}); import regression.models",
            ):
                code = (
                    f"import sys; {setup}\n"
                    "import joblib, pandas as pd\n"
                    f"m = joblib.load({str(model_path)!r})\n"
                    f"print([float(v) for v in m.predict(pd.read_pickle({str(data_path)!r}))])"
                )
                result = subprocess.run(
                    [sys.executable, "-c", code], capture_output=True, text=True,
                    cwd=directory,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                np.testing.assert_allclose(eval(result.stdout), expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
