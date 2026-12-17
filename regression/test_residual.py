"""Fit both residual hybrids on the training split and score them on the test split.

Hybrid = tuned XGBoost prediction + Random Forest prediction of XGBoost's errors.
Run residual_tunning first: python -m regression.residual_tunning
Run: python -m regression.test_residual
"""

import sys
from pathlib import Path
import json

from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import make_test_results_table
from regression.residual_learning_baseline import (
    RESIDUAL_PARAMS_FILE,
    fit_random_forest,
    load_xgboost_hyperparameters,
    residual_directory,
    train_xgboost_and_residual_targets,
)
from regression.workflow import load_split_bundle, make_argument_parser, print_and_save_results

HYBRID_BASELINE = "Residual Hybrid Baseline"
HYBRID_TUNED = "Residual Hybrid Tuned"


def load_residual_forest_parameters(directory):
    """Read the Random Forest settings that residual_tunning.py saved."""
    path = directory / RESIDUAL_PARAMS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m regression.residual_tunning first.")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = make_argument_parser(__doc__)
    args = parser.parse_args()
    try:
        directory = residual_directory(args.split_strategy, args.dataset)
        residual_forest_parameters = load_residual_forest_parameters(directory)
        xgboost_parameters = load_xgboost_hyperparameters(args.split_strategy, args.dataset)
        data = load_split_bundle(args.split_strategy, args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    # Training split only: fit XGBoost, and get its out-of-fold errors (residuals).
    xgboost, _, residual_features, residual_targets = train_xgboost_and_residual_targets(
        data.X_train, data.y_train, xgboost_parameters, args.split_strategy
    )
    # Two Random Forests learn those errors: default settings and the residual-tuned settings.
    baseline_forest = fit_random_forest(residual_features, residual_targets)
    tuned_forest = fit_random_forest(residual_features, residual_targets, residual_forest_parameters)

    # Test split: hybrid prediction = XGBoost prediction + Random Forest correction.
    xgboost_prediction = xgboost.predict(data.X_test)
    predictions = {
        HYBRID_BASELINE: xgboost_prediction + baseline_forest.predict(data.X_test),
        HYBRID_TUNED: xgboost_prediction + tuned_forest.predict(data.X_test),
    }

    results = make_test_results_table(data.y_test, predictions)
    print(f"Residual hybrid test results on {len(data.y_test)} bookings")
    print_and_save_results(results, "residual_test_results.csv", args.split_strategy, args.dataset)

    # Saved for inference: load the XGBoost model and one forest, then add their predictions.
    dump(xgboost, directory / "residual_xgb_model.joblib", compress=3)
    dump(baseline_forest, directory / "residual_rf_baseline.joblib", compress=3)
    dump(tuned_forest, directory / "residual_rf_tuned.joblib", compress=3)


if __name__ == "__main__":
    main()
