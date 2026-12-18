"""Compare the baseline residual hybrid and two standalone models on training data."""

import sys
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import score_folds, summarize_scores
from regression.models import BASELINE_PARAMETERS, build_regression_model, build_regression_pipeline
from regression.splitting import (
    build_booking_group_ids,
    compute_day_of_booking,
    make_chronological_cv_folds,
)
from regression.workflow import (
    N_SPLITS,
    RANDOM_STATE,
    get_model_dir,
    load_best_parameters,
    load_split_bundle,
    make_argument_parser,
)

XGBOOST = "Tuned XGBoost"
STANDALONE_RF = "Baseline Random Forest (direct ADR)"
BASELINE_HYBRID = "Baseline residual hybrid"
TUNED_HYBRID = "Tuned residual hybrid"
RESIDUAL_PARAMS_FILE = "residual_rf_best_params.json"
CV_PROVENANCE = (
    "CV scores are conditional on the saved XGBoost settings. Project XGBoost "
    "tuning uses the training CV folds, so these scores do not independently "
    "evaluate the full XGBoost tuning process."
)


@dataclass
class ResidualFold:
    """The fixed XGBoost results for one outer fold."""

    out_of_fold_predictions: np.ndarray
    residual_features: pd.DataFrame
    residual_targets: np.ndarray
    validation_features: pd.DataFrame
    validation_xgboost: np.ndarray


def load_xgboost_hyperparameters(split_strategy, dataset):
    return load_best_parameters(get_model_dir("tuned", split_strategy, dataset), ("XGBoost",))["XGBoost"]


def residual_directory(split_strategy, dataset):
    return get_model_dir("residual_learning", split_strategy, dataset)


def make_residual_folds(features, split_strategy, n_splits=N_SPLITS, random_state=RANDOM_STATE):
    if split_strategy == "chronological":
        days = compute_day_of_booking(features)
        order = np.argsort(days.to_numpy(), kind="stable")
        folds, _ = make_chronological_cv_folds(days.iloc[order], n_splits=n_splits)
        return [(order[train], order[validation]) for train, validation in folds]
    if split_strategy == "group":
        groups = build_booking_group_ids(features)
        return GroupKFold(n_splits=n_splits).split(features, groups=groups)
    if split_strategy == "random":
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(features)
    raise ValueError(f"Unknown split strategy: {split_strategy}")


def generate_out_of_fold_xgboost_predictions(features, adr, xgboost, folds):
    """Predict each validation row with a pipeline fitted inside its own fold."""
    predictions = np.full(len(features), np.nan)
    adr = np.asarray(adr)
    for train, validation in folds:
        training_features = features.iloc[train]
        pipeline = build_regression_pipeline(training_features, clone(xgboost))
        pipeline.fit(training_features, adr[train])
        predictions[validation] = pipeline.predict(features.iloc[validation])
    return predictions


def calculate_residuals(features, adr, out_of_fold_predictions):
    # Chronological CV leaves the earliest booking history without predictions.
    covered = np.isfinite(out_of_fold_predictions)
    if not covered.any():
        raise ValueError("Residual training requires finite out-of-fold predictions.")
    return features.iloc[covered], np.asarray(adr)[covered] - out_of_fold_predictions[covered]


def fit_random_forest(features, targets, parameters=None):
    if parameters is None:
        parameters = BASELINE_PARAMETERS["Random Forest"]
    model = build_regression_model("Random Forest", parameters)
    return build_regression_pipeline(features, model).fit(features, targets)


def train_xgboost_and_residual_targets(features, adr, parameters, split_strategy):
    xgboost = build_regression_model("XGBoost", parameters)
    inner_folds = make_residual_folds(features, split_strategy)
    out_of_fold = generate_out_of_fold_xgboost_predictions(features, adr, xgboost, inner_folds)
    residual_features, residual_targets = calculate_residuals(features, adr, out_of_fold)
    final_pipeline = build_regression_pipeline(features, xgboost).fit(features, adr)
    return final_pipeline, out_of_fold, residual_features, residual_targets


def prepare_cross_validation_residuals(features, adr, folds, parameters, split_strategy):
    """Fit XGBoost once per required partition and keep the predictions in memory."""
    prepared_folds = []
    for number, (train, validation) in enumerate(folds, start=1):
        print(f"Preparing XGBoost predictions for fold {number}/{len(folds)}", flush=True)
        xgboost, out_of_fold, residual_features, residual_targets = train_xgboost_and_residual_targets(
            features.iloc[train], adr.iloc[train], parameters, split_strategy
        )
        validation_features = features.iloc[validation]
        prepared_folds.append(ResidualFold(
            out_of_fold, residual_features, residual_targets,
            validation_features, xgboost.predict(validation_features),
        ))
    return prepared_folds


def predict_hybrid_folds(prepared_folds, parameters=None):
    predictions = []
    for fold in prepared_folds:
        forest = fit_random_forest(fold.residual_features, fold.residual_targets, parameters)
        predictions.append(fold.validation_xgboost + forest.predict(fold.validation_features))
    return predictions


def cv_results(model_name, scores):
    fold_results = pd.DataFrame(scores)
    fold_results.insert(0, "Fold", range(1, len(fold_results) + 1))
    summary = summarize_scores(scores)
    summary_results = pd.DataFrame.from_dict(summary).rename(index={"mean": "Mean", "std": "Std"})
    summary_results.index.name = "Fold"
    results = pd.concat([fold_results, summary_results.reset_index()], ignore_index=True)
    results.insert(0, "Model", model_name)
    return results


def evaluate_baseline_with_cross_validation(features, adr, folds, prepared_folds):
    standalone_rf = [
        fit_random_forest(features.iloc[train], adr.iloc[train]).predict(features.iloc[validation])
        for train, validation in folds
    ]
    predictions = {
        XGBOOST: [fold.validation_xgboost for fold in prepared_folds],
        STANDALONE_RF: standalone_rf,
        BASELINE_HYBRID: predict_hybrid_folds(prepared_folds),
    }
    return pd.concat([
        cv_results(name, score_folds(adr, folds, prediction))
        for name, prediction in predictions.items()
    ], ignore_index=True)


def main():
    parser = make_argument_parser(__doc__)
    args = parser.parse_args()
    try:
        params = load_xgboost_hyperparameters(args.split_strategy, args.dataset)
        features, adr, folds = load_split_bundle(args.split_strategy, args.dataset, training_only=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    prepared = prepare_cross_validation_residuals(features, adr, folds, params, args.split_strategy)
    results = evaluate_baseline_with_cross_validation(features, adr, folds, prepared)
    print(CV_PROVENANCE)
    print(results.to_string(index=False, float_format="{:.4f}".format))
    directory = residual_directory(args.split_strategy, args.dataset)
    directory.mkdir(parents=True, exist_ok=True)
    results.to_csv(directory / "residual_baseline_results.csv", index=False)


if __name__ == "__main__":
    main()
