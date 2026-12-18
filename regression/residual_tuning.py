"""Tune the residual Random Forest against combined ADR validation MAE."""

import sys
from pathlib import Path
import json

import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import calculate_metrics_for_each_fold
from regression.residual_learning_baseline import (
    BASELINE_HYBRID,
    CV_PROVENANCE,
    RESIDUAL_PARAMS_FILE,
    TUNED_HYBRID,
    create_cross_validation_results_table,
    load_xgboost_hyperparameters,
    predict_hybrid_folds,
    prepare_cross_validation_residuals,
    residual_directory,
)
from regression.workflow import RANDOM_STATE, load_split_bundle, make_argument_parser

DEFAULT_RESIDUAL_RF_TRIALS = 10


def suggest_random_forest_hyperparameters(trial):
    return {
        "n_estimators": trial.suggest_categorical("n_estimators", [50, 100, 150]),
        "max_depth": trial.suggest_categorical("max_depth", [6, 12]),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 1.0]),
    }


def tune_residual_random_forest(prepared_folds, validation_targets, n_trials):
    """Compare forests by the final hybrid price error while keeping XGBoost fixed.

    Parameters
    ----------
    prepared_folds
        Cached XGBoost guesses and correction data for each outer fold.
    validation_targets
        One array of actual prices per outer validation fold.
    n_trials
        Number of candidate forest settings to try.

    Returns
    -------
    An Optuna study ranked by mean validation MAE after adding the predicted corrections.
    These are model-selection scores.
    """
    def objective(trial):
        parameters = suggest_random_forest_hyperparameters(trial)
        predictions = predict_hybrid_folds(prepared_folds, parameters)
        fold_mae = [
            mean_absolute_error(actual, prediction)
            for actual, prediction in zip(validation_targets, predictions, strict=True)
        ]
        return sum(fold_mae) / len(fold_mae)

    study = optuna.create_study(
        study_name="residual_random_forest_adr_mae",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials)
    return study


def main():
    parser = make_argument_parser(__doc__)
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_RESIDUAL_RF_TRIALS,
        help="Number of Optuna trials for the residual Random Forest (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive.")
    try:
        params = load_xgboost_hyperparameters(args.split_strategy, args.dataset)
        features, adr, folds = load_split_bundle(args.split_strategy, args.dataset, training_only=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    prepared = prepare_cross_validation_residuals(features, adr, folds, params, args.split_strategy)
    validation_targets = [adr.iloc[validation] for _, validation in folds]
    study = tune_residual_random_forest(prepared, validation_targets, args.trials)

    baseline_predictions = predict_hybrid_folds(prepared)
    tuned_predictions = predict_hybrid_folds(prepared, study.best_params)
    baseline_scores = calculate_metrics_for_each_fold(adr, folds, baseline_predictions)
    tuned_scores = calculate_metrics_for_each_fold(adr, folds, tuned_predictions)
    baseline_table = create_cross_validation_results_table(BASELINE_HYBRID, baseline_scores)
    tuned_table = create_cross_validation_results_table(TUNED_HYBRID, tuned_scores)
    baseline_table["Assessment"] = "Baseline CV"
    tuned_table["Assessment"] = "Model-selection CV"
    results = pd.concat([baseline_table, tuned_table], ignore_index=True)
    print(CV_PROVENANCE)
    print("The tuned CV scores were used for model selection. Use the holdout for final evaluation.")
    print(results.to_string(index=False, float_format="{:.4f}".format))

    directory = residual_directory(args.split_strategy, args.dataset)
    directory.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(directory / "residual_optuna_trials.csv", index=False)
    results.to_csv(directory / "residual_tuning_results.csv", index=False)
    path = directory / RESIDUAL_PARAMS_FILE
    path.write_text(json.dumps(study.best_params, indent=2) + "\n", encoding="utf-8")
    print(f"Saved residual Random Forest settings to {path}", flush=True)


if __name__ == "__main__":
    main()
