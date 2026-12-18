"""Step 3: weighted blend of the tree models using Optuna's best settings.

Default weights: Random Forest 1, Gradient Boosting 1, XGBoost 2.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import dump, load

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import (
    calculate_metrics_for_each_fold,
    cross_validate_folds,
    format_scores,
    summarize_scores,
)
from regression.workflow import (
    BLEND_ARTIFACT,
    BLEND_REPORT,
    SPLIT_STRATEGIES,
    get_model_dir,
    load_best_parameters,
    load_split_bundle,
    model_artifact_filename,
)

BLEND_MODELS = ("Random Forest", "Gradient Boosting", "XGBoost")
# Weights in the order of BLEND_MODELS: Random Forest 1, Gradient Boosting 1, XGBoost 2.
DEFAULT_WEIGHTS = (1, 1, 2)


class FittedPredictionBlend:
    """Fitted ADR pipelines and their voting weights."""

    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def predict(self, X):
        predictions = np.column_stack([estimator.predict(X) for _, estimator in self.estimators])
        return np.average(predictions, axis=1, weights=self.weights)


def normalize_weights(weights=DEFAULT_WEIGHTS):
    """Convert relative votes to fractions. The default 1, 1, 2 gives 25%, 25%, 50%."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (3,)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.isfinite(weights.sum())
        or weights.sum() <= 0
    ):
        raise ValueError("Supply three finite, nonnegative weights with a positive sum.")
    return weights / weights.sum()


def calculate_fold_metrics(y_true, y_pred, folds):
    """Per-fold scores from one row-aligned array of validation predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        raise ValueError("Validation predictions must be finite and match target shape.")
    folds = list(folds)
    return calculate_metrics_for_each_fold(y_true, folds, [y_pred[validation] for _, validation in folds])


def train_blend(X, y, folds, parameters, model_dir, weights=DEFAULT_WEIGHTS):
    """Validate a weighted average of three complete price estimates.

    Parameters
    ----------
    X
        Training feature table matching the saved pipelines.
    y
        Actual training rates.
    folds
        Row positions shared across all three cross-validation runs.
    parameters
        Tuned settings keyed by model name, checked against the saved models.
    model_dir
        Folder containing the tuned pipelines and receiving the blend and its report.
    weights
        Relative votes for Random Forest, Gradient Boosting and XGBoost, in that order. The
        default gives XGBoost half the vote.

    Returns
    -------
    A report with member scores, blend scores and per-fold MAE. Validation uses fresh
    clones. The saved blend contains the original fitted pipelines.
    """
    weights = normalize_weights(weights)
    pipelines = {}
    for name in BLEND_MODELS:
        pipeline = load(model_dir / model_artifact_filename(name))
        fitted_params = pipeline.named_steps["model"].get_params()
        same_columns = list(pipeline.feature_names_in_) == list(X.columns)
        matches_run = same_columns and all(
            fitted_params[key] == value for key, value in parameters[name].items()
        )
        if not matches_run:
            raise ValueError(f"Saved {name} differs from this run. Run regression.tuning first.")
        pipelines[name] = pipeline

    predictions, members = {}, {}
    for name, pipeline in pipelines.items():
        print(f"Cross-validating {name}...", flush=True)
        predictions[name], _ = cross_validate_folds(pipeline, X, y, folds)
        model_scores = calculate_metrics_for_each_fold(y, folds, predictions[name])
        members[name] = summarize_scores(model_scores)
        print(format_scores(name, members[name]), flush=True)

    # Match the same validation fold across the three models. Each row then
    # holds one booking's three prices in the same order as the voting weights.
    blended = []
    for fold_predictions in zip(*predictions.values(), strict=True):
        prices_by_model = np.column_stack(fold_predictions)
        weighted_prices = prices_by_model @ weights
        blended.append(weighted_prices)
    fold_scores = calculate_metrics_for_each_fold(y, folds, blended)
    blend = summarize_scores(fold_scores)

    artifact = model_dir / BLEND_ARTIFACT
    dump(FittedPredictionBlend(list(pipelines.items()), tuple(weights)), artifact, compress=3)

    report = {
        "weights": dict(zip(BLEND_MODELS, weights.tolist(), strict=True)),
        "best_hyperparameters": {name: parameters[name] for name in BLEND_MODELS},
        "models": members,
        "blend": blend,
        "blend_fold_mae": fold_scores["MAE"].tolist(),
    }
    (model_dir / BLEND_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n===== Blend, {len(folds)}-fold cross-validation =====")
    print("Weights:", ", ".join(f"{name} {weight:.2f}" for name, weight in report["weights"].items()))
    for fold, mae in enumerate(report["blend_fold_mae"], start=1):
        print(f"Fold {fold} MAE: {mae:.4f}")
    print(format_scores("Blend", blend))
    print(f"Saved {artifact}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--weights", nargs=3, type=float, metavar=("RF", "GB", "XGB"), default=DEFAULT_WEIGHTS,
        help="Blend weights (default: 1 1 2).",
    )
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()

    model_dir = get_model_dir("tuned", args.split_strategy, args.dataset)
    try:
        normalize_weights(args.weights)
        parameters = load_best_parameters(model_dir, BLEND_MODELS)
    except ValueError as error:
        parser.error(str(error))
    bundle = load_split_bundle(args.split_strategy, args.dataset)
    try:
        train_blend(bundle.X_train, bundle.y_train, bundle.cv_folds, parameters, model_dir, args.weights)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    # Run through the imported module so the saved blend can be loaded elsewhere.
    from regression.blending import main

    main()
