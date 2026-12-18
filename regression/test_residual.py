"""Fit both residual hybrids on the training split and score them on the test split.

Hybrid = tuned XGBoost prediction + Random Forest prediction of XGBoost's errors.
The tuned settings are written in regression/models.py.
Run: python -m regression.test_residual
"""

import sys
from pathlib import Path

from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import make_test_results_table
from regression.models import RESIDUAL_HYBRID_TUNED_FOREST, RESIDUAL_HYBRID_TUNED_XGBOOST
from regression.residual_learning_baseline import (
    fit_random_forest,
    residual_directory,
    train_xgboost_and_residual_targets,
)
from regression.workflow import load_split_bundle, make_argument_parser, print_and_save_results

HYBRID_BASELINE = "Residual Hybrid Baseline"
HYBRID_TUNED = "Residual Hybrid Tuned"


def main():
    parser = make_argument_parser(__doc__)
    args = parser.parse_args()
    try:
        directory = residual_directory(args.split_strategy, args.dataset)
        data = load_split_bundle(args.split_strategy, args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    # Training split only: fit XGBoost, and get its out-of-fold errors (residuals).
    xgboost, _, residual_features, residual_targets = train_xgboost_and_residual_targets(
        data.X_train, data.y_train, RESIDUAL_HYBRID_TUNED_XGBOOST, args.split_strategy
    )
    # Two Random Forests learn those errors: default settings and the residual-tuned settings.
    baseline_forest = fit_random_forest(residual_features, residual_targets)
    tuned_forest = fit_random_forest(residual_features, residual_targets, RESIDUAL_HYBRID_TUNED_FOREST)

    directory.mkdir(parents=True, exist_ok=True)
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
