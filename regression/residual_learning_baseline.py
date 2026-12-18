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

from regression.metrics import calculate_metrics_for_each_fold, summarize_scores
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
    """Read the first model's settings from the matching Optuna run."""
    directory = get_model_dir("tuned", split_strategy, dataset)
    settings = load_best_parameters(directory, ("XGBoost",))
    return settings["XGBoost"]


def residual_directory(split_strategy, dataset):
    return get_model_dir("residual_learning", split_strategy, dataset)


# Inner folds generate correction targets
def make_residual_folds(features, split_strategy, n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """Use the outer split strategy again inside the training rows to generate errors."""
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
    """Compute the correction to add to each first estimate.

    Parameters
    ----------
    features
        Bookings in the same order as both price arrays.
    adr
        Actual nightly prices.
    out_of_fold_predictions
        XGBoost estimates from models that did not train on the corresponding rows. Early
        chronological rows can lack a prediction.

    Returns
    -------
    Features with finite predictions and their signed corrections. An actual rate of 120
    and a guess of 110 produce a correction of +10.
    """
    # Chronological CV leaves the earliest booking history without predictions.
    covered = np.isfinite(out_of_fold_predictions)
    if not covered.any():
        raise ValueError("Residual training requires finite out-of-fold predictions.")
    actual_rates = np.asarray(adr)[covered]
    predicted_rates = out_of_fold_predictions[covered]
    # A rate of 120 predicted as 110 needs a positive correction of 10.
    corrections = actual_rates - predicted_rates
    return features.iloc[covered], corrections


def fit_random_forest(features, targets, parameters=None):
    """Learn direct prices or signed corrections, depending on the supplied targets."""
    if parameters is None:
        parameters = BASELINE_PARAMETERS["Random Forest"]
    model = build_regression_model("Random Forest", parameters)
    return build_regression_pipeline(features, model).fit(features, targets)


def train_xgboost_and_residual_targets(features, adr, parameters, split_strategy):
    """Teach the forest from realistic XGBoost mistakes.

    Parameters
    ----------
    features
        Learning rows for the current outer fold or final training split.
    adr
        Recorded prices aligned with features.
    parameters
        Settings for the first price estimator, XGBoost.
    split_strategy
        Strategy for dividing these rows into inner folds.

    Returns
    -------
    Four items in order. The XGBoost pipeline refitted on all supplied rows, the inner
    predictions, the eligible features and the corrections for the forest.
    """
    xgboost = build_regression_model("XGBoost", parameters)
    inner_folds = make_residual_folds(features, split_strategy)
    out_of_fold_predictions = generate_out_of_fold_xgboost_predictions(features, adr, xgboost, inner_folds)
    residual_features, residual_targets = calculate_residuals(features, adr, out_of_fold_predictions)
    # Each correction above came from a model that had never seen its booking.
    # The final predictor can now learn from all available training bookings.
    final_pipeline = build_regression_pipeline(features, xgboost)
    final_pipeline.fit(features, adr)
    return final_pipeline, out_of_fold_predictions, residual_features, residual_targets


# Outer folds measure performance on unseen bookings
def prepare_cross_validation_residuals(features, adr, folds, parameters, split_strategy):
    """Cache the first model’s work so each forest trial uses identical examples.

    Parameters
    ----------
    features
        Full training table.
    adr
        Training rates aligned with features.
    folds
        Outer rounds for checking the combined prediction.
    parameters
        Fixed XGBoost settings.
    split_strategy
        Strategy used again inside each outer training fold.

    Returns
    -------
    One ResidualFold per outer round. It contains inner estimates and correction training
    data, plus the outer validation features and initial prices.
    """
    prepared_folds = []
    for number, (train, validation) in enumerate(folds, start=1):
        print(f"Preparing XGBoost predictions for fold {number}/{len(folds)}", flush=True)
        training_features = features.iloc[train]
        training_rates = adr.iloc[train]
        validation_features = features.iloc[validation]

        # Keep the outer validation bookings out of both training stages.
        xgboost, inner_predictions, residual_features, residual_targets = (
            train_xgboost_and_residual_targets(
                training_features, training_rates, parameters, split_strategy
            )
        )
        prepared_folds.append(ResidualFold(
            out_of_fold_predictions=inner_predictions,
            residual_features=residual_features,
            residual_targets=residual_targets,
            validation_features=validation_features,
            validation_xgboost=xgboost.predict(validation_features),
        ))
    return prepared_folds


def predict_hybrid_folds(prepared_folds, parameters=None):
    """Fit one correction forest per fold and add its estimates to the stored prices."""
    predictions = []
    for fold in prepared_folds:
        forest = fit_random_forest(fold.residual_features, fold.residual_targets, parameters)
        corrections = forest.predict(fold.validation_features)
        corrected_prices = fold.validation_xgboost + corrections
        predictions.append(corrected_prices)
    return predictions


# Compare standalone prices with corrected prices
def create_cross_validation_results_table(model_name, scores):
    """Build a table with one row per fold followed by the mean and standard deviation."""
    fold_results = pd.DataFrame(scores)
    fold_results.insert(0, "Fold", range(1, len(fold_results) + 1))
    summary = summarize_scores(scores)
    summary_results = pd.DataFrame.from_dict(summary).rename(index={"mean": "Mean", "std": "Std"})
    summary_results.index.name = "Fold"
    results = pd.concat([fold_results, summary_results.reset_index()], ignore_index=True)
    results.insert(0, "Model", model_name)
    return results


# Original import name used by earlier experiment scripts.
cv_results = create_cross_validation_results_table


def evaluate_baseline_with_cross_validation(features, adr, folds, prepared_folds):
    """Compare the two individual learners and the hybrid on identical bookings."""
    standalone_rf = []
    for train, validation in folds:
        forest = fit_random_forest(features.iloc[train], adr.iloc[train])
        standalone_rf.append(forest.predict(features.iloc[validation]))

    predictions = {
        XGBOOST: [fold.validation_xgboost for fold in prepared_folds],
        STANDALONE_RF: standalone_rf,
        BASELINE_HYBRID: predict_hybrid_folds(prepared_folds),
    }
    tables = []
    for model_name, fold_predictions in predictions.items():
        scores = calculate_metrics_for_each_fold(adr, folds, fold_predictions)
        tables.append(create_cross_validation_results_table(model_name, scores))
    return pd.concat(tables, ignore_index=True)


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
