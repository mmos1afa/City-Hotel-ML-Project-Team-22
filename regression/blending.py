"""Validate, train, and save a blend of three tuned regression models.

Run from the project root: python -m regression.blending
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.blend_model import normalize_weights
from regression.models import build_regression_model, build_regression_pipeline
from regression.workflow import ARTIFACT_DIR, load_training_data


BLEND_MODELS = ("Random Forest", "Gradient Boosting", "XGBoost")
# XGBoost has the best CV MAE, so it gets half the vote: RF 25%, GB 25%, XGB 50%
DEFAULT_WEIGHTS = (1, 1, 2)
CROSS_VALIDATION = KFold(n_splits=5, shuffle=True, random_state=42)
CROSS_VALIDATION_JOBS = min(CROSS_VALIDATION.n_splits, os.cpu_count() or 1)
CV_SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def calculate_fold_metrics(y_true, y_pred, folds):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        raise ValueError("Validation predictions must be finite and match target shape.")

    scores = {"MAE": [], "RMSE": [], "R2": []}
    for _, validation_indices in folds:
        actual = y_true[validation_indices]
        predicted = y_pred[validation_indices]
        scores["MAE"].append(mean_absolute_error(actual, predicted))
        scores["RMSE"].append(np.sqrt(mean_squared_error(actual, predicted)))
        scores["R2"].append(r2_score(actual, predicted))
    return {metric: np.asarray(values) for metric, values in scores.items()}


def report_metrics(model_name, fold_scores):
    summary = {
        metric: {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }
        for metric, scores in fold_scores.items()
    }

    print(f"\n===== {model_name} (5-Fold Validation) =====")
    for metric, values in summary.items():
        digits = 4 if metric == "R2" else 2
        print(
            f"{metric}: {values['mean']:.{digits}f} "
            f"+/- {values['std']:.{digits}f}"
        )
    return summary


def generate_validation_predictions(model_name, parameters, X, y, folds):
    model = build_regression_model(model_name, parameters)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    pipeline = build_regression_pipeline(X, model=model)
    # cross_val_predict returns only the out-of-fold predictions; the fitted
    # fold models are discarded inside each worker instead of being copied
    # back here (5 Random Forests are ~2 GB, which made the run fail).
    predictions = cross_val_predict(
        pipeline,
        X,
        y,
        cv=folds,
        n_jobs=CROSS_VALIDATION_JOBS,
        verbose=10,
    )
    fold_scores = calculate_fold_metrics(y, predictions, folds)
    return predictions, fold_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", nargs=3, type=float, metavar=("RF", "GB", "XGB"),
        help="Weights for Random Forest, Gradient Boosting, XGBoost "
             f"(default: {' '.join(map(str, DEFAULT_WEIGHTS))}).",
    )
    args = parser.parse_args()
    weights = normalize_weights(args.weights or DEFAULT_WEIGHTS)
    parameters_path = ARTIFACT_DIR / "tuned" / "best_hyperparameters.json"
    if not parameters_path.exists():
        parser.error("Run python -m regression.tuning first to save tuned hyperparameters.")

    with parameters_path.open(encoding="utf-8") as parameters_file:
        best_hyperparameters = json.load(parameters_file)

    missing_models = [
        name for name in BLEND_MODELS if name not in best_hyperparameters
    ]
    if missing_models:
        raise ValueError(
            "Saved best hyperparameters are missing models: "
            + ", ".join(missing_models)
        )

    X_train, y_train = load_training_data()
    folds = list(CROSS_VALIDATION.split(X_train, y_train))
    validation_predictions = []
    model_metrics = {}
    for model_name in BLEND_MODELS:
        parameters = best_hyperparameters[model_name]
        print(f"\n{model_name} best hyperparameters: {parameters}")
        print(
            f"Generating 5-fold validation predictions for {model_name} "
            f"using {CROSS_VALIDATION_JOBS} parallel jobs...",
            flush=True,
        )
        predictions, fold_scores = generate_validation_predictions(
            model_name, parameters, X_train, y_train, folds
        )
        validation_predictions.append(predictions)
        model_metrics[model_name] = report_metrics(model_name, fold_scores)

    blended_predictions = np.column_stack(validation_predictions) @ weights
    print("\nBlend weights:")
    for model_name, weight in zip(BLEND_MODELS, weights):
        print(f"{model_name}: {weight:.4f}")
    blend_fold_scores = calculate_fold_metrics(y_train, blended_predictions, folds)
    blend_metrics = report_metrics("Three-model blend", blend_fold_scores)

    tuned_artifact_dir = ARTIFACT_DIR / "tuned"
    tuned_artifact_dir.mkdir(parents=True, exist_ok=True)
    results_path = tuned_artifact_dir / "blending_validation_results.json"
    results = {
        "validation": {
            "method": "5-fold cross-validation",
            "data": "training split only",
            "n_splits": CROSS_VALIDATION.n_splits,
            "random_state": 42,
        },
        "weights": {
            name: float(weight) for name, weight in zip(BLEND_MODELS, weights)
        },
        "models": model_metrics,
        "blend": blend_metrics,
        "best_hyperparameters": {
            name: best_hyperparameters[name] for name in BLEND_MODELS
        },
    }
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved validation results to: {results_path}")

    final_estimators = []
    for model_name in BLEND_MODELS:
        print(f"Preparing final {model_name} pipeline...", flush=True)
        model = build_regression_model(
            model_name,
            best_hyperparameters[model_name],
        )
        pipeline = build_regression_pipeline(X_train, model=model)
        estimator_name = model_name.lower().replace(" ", "_")
        final_estimators.append((estimator_name, pipeline))

    voting_regressor = VotingRegressor(
        estimators=final_estimators,
        weights=weights,
    )
    print("Fitting final blend on the full training split...", flush=True)
    voting_regressor.fit(X_train, y_train)
    model_path = tuned_artifact_dir / "voting_regressor.joblib"
    dump(voting_regressor, model_path, compress=3)
    print(f"Saved trained VotingRegressor for inference to: {model_path}")


if __name__ == "__main__":
    main()
