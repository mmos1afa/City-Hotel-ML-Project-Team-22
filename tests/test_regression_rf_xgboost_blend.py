import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from joblib import hash as model_hash, load
from sklearn.dummy import DummyRegressor

from regression import evaluation, train_baseline, tuning
from regression.blend_model import RF_XGBOOST_ARTIFACT, RF_XGBOOST_MODELS, RF_XGBOOST_REPORT
from regression.blending import BlendTraining, load_blend_models, select_rf_xgboost_weights, train_blend
from regression.models import EarlyStoppingXGBRegressor, get_regression_models
from regression.splitting import compute_day_of_booking, make_split_bundle


class RFXGBoostBlendTests(unittest.TestCase):
    def setUp(self):
        days = np.arange(120)
        self.data = pd.DataFrame({
            "DaysSinceDay0": days,
            "LeadTime": days % 4,
            "Meal": np.where(days % 3 == 0, "BB", "HB"),
            "ADR": 60 + 0.4 * days + 15 * np.sin(days / 7),
        })
        self.parameters = {
            "Random Forest": {"n_estimators": 5, "max_depth": 4},
            "XGBoost": {"n_estimators": 6, "max_depth": 3, "learning_rate": 0.2},
        }

    def test_weight_grid_uses_only_validation_rows(self):
        y = np.array([1_000.0, 13.0, 13.0, 13.0, 13.0])
        folds = [(np.array([0]), np.array([1, 2])), (np.arange(3), np.array([3, 4]))]
        rf = (np.zeros(2), np.zeros(2))
        xgb = (np.full(2, 20.0), np.full(2, 20.0))
        weights, grid = select_rf_xgboost_weights(y, folds, rf, xgb)
        self.assertEqual(weights, (0.35, 0.65))
        self.assertEqual(len(grid), 21)
        self.assertEqual(grid[0]["weights"], (0, 1))
        self.assertEqual(grid[-1]["weights"], (1, 0))
        np.testing.assert_allclose([sum(row["weights"]) for row in grid], 1)
        y[0] *= -1
        self.assertEqual(select_rf_xgboost_weights(y, folds, rf, xgb), (weights, grid))

    def test_baseline_and_tuned_reuse_member_configurations(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "best_hyperparameters.json").write_text(json.dumps(self.parameters), encoding="utf-8")
            baseline, _ = load_blend_models(RF_XGBOOST_MODELS, "baseline", path, "random")
            for name in RF_XGBOOST_MODELS:
                self.assertEqual(model_hash(baseline[name]), model_hash(get_regression_models()[name]))
            for strategy in ("random", "chronological"):
                tuned, parameters = load_blend_models(RF_XGBOOST_MODELS, "tuned", path, strategy)
                self.assertEqual(parameters, self.parameters)
                for name, expected in self.parameters.items():
                    for parameter, value in expected.items():
                        self.assertEqual(tuned[name].get_params()[parameter], value)
                self.assertEqual(isinstance(tuned["XGBoost"], EarlyStoppingXGBRegressor), strategy == "random")

    def test_baseline_blend_round_trip_and_equal_weights(self):
        bundle = make_split_bundle(self.data, "random", n_splits=2)
        run = BlendTraining(bundle.X_train, bundle.y_train, bundle.cv_folds, jobs=1)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            report = train_blend(run, "baseline", path, "random")
            self.assertEqual(list(report["weights"].values()), [0.5, 0.5])
            self.assertIsNone(report["weight_candidates"])
            model = load(path / RF_XGBOOST_ARTIFACT)
            members = [estimator.predict(bundle.X_test) for _, estimator in model.estimators]
            np.testing.assert_allclose(model.predict(bundle.X_test), (members[0] + members[1]) / 2)

    def test_tuned_blend_supports_both_splits_and_ignores_test_targets(self):
        for strategy in ("random", "chronological"):
            with self.subTest(strategy=strategy), TemporaryDirectory() as directory:
                bundle = make_split_bundle(self.data, strategy, n_splits=3)
                if strategy == "chronological":
                    days = compute_day_of_booking(bundle.X_train)
                    for train, validation in bundle.cv_folds:
                        self.assertLess(days.iloc[train].max(), days.iloc[validation].min())

                path = Path(directory)
                (path / "best_hyperparameters.json").write_text(json.dumps(self.parameters), encoding="utf-8")
                run = BlendTraining(bundle.X_train, bundle.y_train, bundle.cv_folds, jobs=1)
                fold_predictions, _ = run.validate(DummyRegressor())
                for prediction, (train, _) in zip(fold_predictions, bundle.cv_folds, strict=True):
                    np.testing.assert_allclose(prediction, bundle.y_train.iloc[train].mean())
                report = train_blend(run, "tuned", path, strategy)
                modified = self.data.copy()
                held_out = modified["DaysSinceDay0"].isin(bundle.X_test["DaysSinceDay0"])
                modified.loc[held_out, "ADR"] = -1_000_000
                changed = make_split_bundle(modified, strategy, n_splits=3)
                changed_run = BlendTraining(changed.X_train, changed.y_train, changed.cv_folds, jobs=1)
                repeated = train_blend(changed_run, "tuned", path, strategy)
                self.assertEqual(report["weights"], repeated["weights"])
                np.testing.assert_allclose(
                    [row["cv_mae"] for row in report["weight_candidates"]],
                    [row["cv_mae"] for row in repeated["weight_candidates"]],
                    rtol=1e-12,
                    atol=1e-12,
                )
                saved = json.loads((path / RF_XGBOOST_REPORT).read_text(encoding="utf-8"))
                self.assertEqual(saved["weights"], report["weights"])
                self.assertEqual(saved["best_hyperparameters"], self.parameters)
                self.assertAlmostEqual(
                    saved["blend"]["MAE"]["mean"], min(row["cv_mae"] for row in saved["weight_candidates"])
                )
                model = load(path / RF_XGBOOST_ARTIFACT)
                members = np.column_stack([estimator.predict(bundle.X_test) for _, estimator in model.estimators])
                np.testing.assert_allclose(model.predict(bundle.X_test), members @ model.weights)

    def test_active_commands_list_blend_and_omit_retired_hybrid(self):
        for module in (train_baseline, tuning, evaluation):
            with self.subTest(module=module.__name__), patch("sys.argv", [module.__name__, "--help"]):
                with contextlib.redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit):
                    module.main()
                self.assertIn("RF + XGBoost Blend", " ".join(output.getvalue().split()))
                self.assertNotIn("Hybrid", output.getvalue())


if __name__ == "__main__":
    unittest.main()
