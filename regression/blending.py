"""Step 3: weighted blend of the tree models using Optuna's best settings.

Default weights: Random Forest 2, Gradient Boosting 1, XGBoost 1.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import cross_validate_folds, format_scores, score_folds, summarize_scores
from regression.models import build_regression_model, build_regression_pipeline
from regression.workflow import (
    BLEND_ARTIFACT,
    BLEND_REPORT,
    SPLIT_STRATEGIES,
    get_model_dir,
    load_best_parameters,
    load_split_bundle,
)

BLEND_MODELS = ("Random Forest", "Gradient Boosting", "XGBoost")
DEFAULT_WEIGHTS = (2, 1, 1)


class FittedPredictionBlend:
    """Fitted ADR pipelines and their voting weights."""

    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def predict(self, X):
        predictions = np.column_stack([estimator.predict(X) for _, estimator in self.estimators])
        return np.average(predictions, axis=1, weights=self.weights)


def normalize_weights(weights=DEFAULT_WEIGHTS):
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
    return score_folds(y_true, folds, [y_pred[validation] for _, validation in folds])


def train_blend(X, y, folds, parameters, model_dir, weights=DEFAULT_WEIGHTS):
    """Cross-validate the blend, then fit it on the whole training split."""
    weights = normalize_weights(weights)
    pipelines = {
        name: build_regression_pipeline(X, build_regression_model(name, parameters[name]))
        for name in BLEND_MODELS
    }

    predictions, members = {}, {}
    for name, pipeline in pipelines.items():
        print(f"Cross-validating {name}...", flush=True)
        predictions[name], _ = cross_validate_folds(pipeline, X, y, folds)
        members[name] = summarize_scores(score_folds(y, folds, predictions[name]))
        print(format_scores(name, members[name]), flush=True)

    blended = [np.column_stack(fold) @ weights for fold in zip(*predictions.values(), strict=True)]
    fold_scores = score_folds(y, folds, blended)
    blend = summarize_scores(fold_scores)

    print("Fitting the blend on the full training split...", flush=True)
    for pipeline in pipelines.values():
        pipeline.fit(X, y)
    model_dir.mkdir(parents=True, exist_ok=True)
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
        help="Blend weights (default: 2 1 1).",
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
    train_blend(bundle.X_train, bundle.y_train, bundle.cv_folds, parameters, model_dir, args.weights)


if __name__ == "__main__":
    # Run through the imported module so the saved blend can be loaded elsewhere.
    from regression.blending import main

    main()
