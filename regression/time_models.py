"""Time how long every regression model takes to train, and add it to the results table.

Each model is fitted once on the training split (40k rows) with its final settings:
baseline settings, tuned settings (regression/models.py), the blend and both residual hybrids.
The time is the fit only: no cross-validation and no Optuna search.

- Three-model Blend = fit time of tuned Random Forest + Gradient Boosting + XGBoost.
- Residual Hybrid = XGBoost stage (5 inner folds for the out-of-fold errors, then the final
  XGBoost fit) + the Random Forest that learns those errors.

Times depend on the computer. Run: python -m regression.time_models
"""

import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.models import (
    RESIDUAL_HYBRID_TUNED_FOREST,
    RESIDUAL_HYBRID_TUNED_XGBOOST,
    TUNED_PARAMETERS,
    build_regression_model,
    build_regression_pipeline,
    get_baseline_regression_models,
)
from regression.residual_learning_baseline import fit_random_forest, train_xgboost_and_residual_targets
from regression.workflow import OUTPUT_DIR, load_split_bundle

TIME_COLUMN = "Training Time (s)"
RESULTS_FILE = OUTPUT_DIR / "all_models_train_validation_test.csv"
TIMES_FILE = OUTPUT_DIR / "all_models_training_time.csv"


def timed(function, *arguments):
    start = perf_counter()
    function(*arguments)
    return perf_counter() - start


def fit_time(name, parameters, X, y):
    model = build_regression_model(name, parameters)
    return timed(lambda: build_regression_pipeline(X, model).fit(X, y))


def main():
    data = load_split_bundle("random")
    X, y = data.X_train, data.y_train
    print(f"Timing one fit of each model on {len(X)} training rows", flush=True)

    times = {}
    for name, model in get_baseline_regression_models().items():
        label = f"{name.replace(' Regressor', '')} Baseline"
        times[label] = timed(lambda: build_regression_pipeline(X, model).fit(X, y))
        print(f"{label}: {times[label]:.2f} s", flush=True)
    for name, parameters in TUNED_PARAMETERS.items():
        times[f"{name} Tuned"] = fit_time(name, parameters, X, y)
        print(f"{name} Tuned: {times[f'{name} Tuned']:.2f} s", flush=True)

    times["Three-model Blend"] = sum(times[f"{name} Tuned"] for name in ("Random Forest", "Gradient Boosting", "XGBoost"))

    start = perf_counter()
    _, _, residual_features, residual_targets = train_xgboost_and_residual_targets(
        X, y, RESIDUAL_HYBRID_TUNED_XGBOOST, "random"
    )
    xgboost_stage = perf_counter() - start
    baseline_forest = timed(fit_random_forest, residual_features, residual_targets)
    tuned_forest = timed(fit_random_forest, residual_features, residual_targets, RESIDUAL_HYBRID_TUNED_FOREST)
    times["Residual Hybrid Baseline"] = xgboost_stage + baseline_forest
    times["Residual Hybrid Tuned"] = xgboost_stage + tuned_forest
    print(f"Hybrid XGBoost stage {xgboost_stage:.2f} s, baseline forest {baseline_forest:.2f} s, "
          f"tuned forest {tuned_forest:.2f} s", flush=True)

    results = pd.read_csv(RESULTS_FILE).drop(columns=[TIME_COLUMN], errors="ignore")
    missing = set(results["Model"]) - set(times)
    if missing:
        raise ValueError(f"No timing for: {sorted(missing)}")
    results[TIME_COLUMN] = results["Model"].map(times).round(2)
    results.to_csv(RESULTS_FILE, index=False)
    results[["Model", TIME_COLUMN]].to_csv(TIMES_FILE, index=False)

    columns = ["Model", "Train MAE", "Validation MAE", "Test MAE", "Test R2", TIME_COLUMN]
    print("\n" + results[columns].round(3).to_string(index=False))
    print(f"\nSaved {RESULTS_FILE}\nSaved {TIMES_FILE}")


if __name__ == "__main__":
    main()
