"""Validate, train, and save a blend of three tuned regression models.

Run from the project root: python -m regression.blending
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.blend_model import normalize_weights
from regression.models import build_regression_model, build_regression_pipeline
from regression.splitting import make_split_bundle
from regression.workflow import ARTIFACT_DIR, DATASET_PATH, load_training_data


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


def _fit_fold_predict(model_name, parameters, X, y, train_idx, val_idx):
    model = build_regression_model(model_name, parameters)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    pipeline = build_regression_pipeline(X.iloc[train_idx], model=model)
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    return pipeline.predict(X.iloc[val_idx])


def generate_fold_validation_predictions(model_name, parameters, X, y, folds):
    """Generate per-fold validation predictions (supports KFold, GroupKFold, and expanding CV)."""
    fold_preds = Parallel(n_jobs=CROSS_VALIDATION_JOBS)(
        delayed(_fit_fold_predict)(model_name, parameters, X, y, train_idx, val_idx)
        for train_idx, val_idx in folds
    )
    scores = {"MAE": [], "RMSE": [], "R2": []}
    y_arr = np.asarray(y)
    for pred, (_, val_idx) in zip(fold_preds, folds):
        actual = y_arr[val_idx]
        scores["MAE"].append(mean_absolute_error(actual, pred))
        scores["RMSE"].append(np.sqrt(mean_squared_error(actual, pred)))
        scores["R2"].append(r2_score(actual, pred))
    return fold_preds, {metric: np.asarray(values) for metric, values in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", nargs=3, type=float, metavar=("RF", "GB", "XGB"),
        help="Weights for Random Forest, Gradient Boosting, XGBoost "
             f"(default: {' '.join(map(str, DEFAULT_WEIGHTS))}).",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("random", "group", "chronological"),
        default="random",
        help="Splitting strategy for CV blending (default: random).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional CSV path (defaults to workflow DATASET_PATH for random, or H2_regression_v2.csv).",
    )
    args = parser.parse_args()
    weights = normalize_weights(args.weights or DEFAULT_WEIGHTS)
    if args.split_strategy == "random" and args.dataset is None:
        tuned_artifact_dir = ARTIFACT_DIR / "tuned"
    else:
        tuned_artifact_dir = ARTIFACT_DIR / "v2" / f"tuned_{args.split_strategy}"
    parameters_path = tuned_artifact_dir / "best_hyperparameters.json"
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

    if args.split_strategy == "random" and args.dataset is None:
        X_train, y_train = load_training_data()
        folds = list(CROSS_VALIDATION.split(X_train, y_train))
    else:
        dataset_path = args.dataset or (DATASET_PATH.parent / "H2_regression_v2.csv")
        df = pd.read_csv(dataset_path)
        bundle = make_split_bundle(
            df, strategy=args.split_strategy, test_size=0.2, n_splits=5, random_state=42
        )
        X_train, y_train = bundle.X_train, bundle.y_train
        folds = bundle.cv_folds

    fold_predictions_by_model = []
    model_metrics = {}
    for model_name in BLEND_MODELS:
        parameters = best_hyperparameters[model_name]
        print(f"\n{model_name} best hyperparameters: {parameters}")
        print(
            f"Generating 5-fold ({args.split_strategy}) validation predictions for {model_name} "
            f"using {CROSS_VALIDATION_JOBS} parallel jobs...",
            flush=True,
        )
        fold_preds, fold_scores = generate_fold_validation_predictions(
            model_name, parameters, X_train, y_train, folds
        )
        fold_predictions_by_model.append(fold_preds)
        model_metrics[model_name] = report_metrics(model_name, fold_scores)

    print("\nBlend weights:")
    for model_name, weight in zip(BLEND_MODELS, weights):
        print(f"{model_name}: {weight:.4f}")
    y_arr = np.asarray(y_train)
    blend_scores = {"MAE": [], "RMSE": [], "R2": []}
    for fold_idx, (_, val_idx) in enumerate(folds):
        blended_val = np.column_stack(
            [fold_predictions_by_model[m][fold_idx] for m in range(len(BLEND_MODELS))]
        ) @ weights
        actual = y_arr[val_idx]
        blend_scores["MAE"].append(mean_absolute_error(actual, blended_val))
        blend_scores["RMSE"].append(np.sqrt(mean_squared_error(actual, blended_val)))
        blend_scores["R2"].append(r2_score(actual, blended_val))
    blend_fold_scores = {k: np.asarray(v) for k, v in blend_scores.items()}
    blend_metrics = report_metrics("Three-model blend", blend_fold_scores)

    tuned_artifact_dir.mkdir(parents=True, exist_ok=True)
    results_path = tuned_artifact_dir / "blending_validation_results.json"
    results = {
        "validation": {
            "method": f"5-fold {args.split_strategy} cross-validation",
            "data": "training split only",
            "n_splits": len(folds),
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
