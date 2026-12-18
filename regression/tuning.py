"""Step 2: tune Linear Regression and the tree models with Optuna (5-fold CV).

Writes two files to the tuned model directory:
  best_hyperparameters.json  the best settings of every model (used by later steps)
  optuna_results.csv         every trial of every model
and one fitted model per tuned model, for testing with regression.test_tuned.
"""

import argparse
import json
import sys
from pathlib import Path

import optuna
import pandas as pd
from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import (
    calculate_metrics_for_each_fold,
    cross_validate_folds,
    format_scores,
    summarize_scores,
)
from regression.models import (
    BASELINE_PARAMETERS,
    build_regression_model,
    build_regression_pipeline,
    get_regression_models,
)
from regression.workflow import (
    BEST_PARAMETERS_NAME,
    RANDOM_STATE,
    SPLIT_STRATEGIES,
    get_model_dir,
    load_split_bundle,
    model_artifact_filename,
)

TRIALS_PER_MODEL = {
    "Linear Regression": 2,
    "Random Forest": 10,
    "Gradient Boosting": 10,
    "XGBoost": 10,
}
RESULTS_NAME = "optuna_results.csv"
RANDOM_FOREST_DEPTHS = (4, 6, 8, 10)
# Only the four models in TRIALS_PER_MODEL participate in the search.
BASELINE_TRIALS = {
    name: BASELINE_PARAMETERS[name].copy() for name in TRIALS_PER_MODEL
}


# Candidate settings for each model family
def suggest_regression_parameters(trial, model_name):
    """Choose one candidate configuration within the search ranges for this model."""
    if model_name == "Linear Regression":
        return {
            "fit_intercept": trial.suggest_categorical(
                "fit_intercept", [True, False]
            ),
        }
    if model_name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=100
            ),
            "max_depth": trial.suggest_categorical(
                "max_depth", RANDOM_FOREST_DEPTHS
            ),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", 1.0]
            ),
        }
    if model_name == "Gradient Boosting":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 700, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    raise ValueError(f"Unknown regression model: {model_name}")


# Evaluate candidates and record their scores
def tune_model(model_name, X, y, folds, n_trials):
    """Choose settings by minimizing mean validation MAE across the same folds.

    Parameters
    ----------
    model_name
        One of the four names in TRIALS_PER_MODEL.
    X
        Training booking features.
    y
        Recorded training rates.
    folds
        Training and validation row positions shared across trials.
    n_trials
        Search budget for tree models. Linear Regression always evaluates both intercept
        settings.

    Returns
    -------
    An Optuna study containing the trial history and best parameters. The caller refits the
    winner on all training rows.
    """

    def objective(trial):
        parameters = suggest_regression_parameters(trial, model_name)
        model = build_regression_model(model_name, parameters)
        pipeline = build_regression_pipeline(X, model)

        predictions, _ = cross_validate_folds(pipeline, X, y, folds)
        fold_scores = calculate_metrics_for_each_fold(y, folds, predictions)
        scores = summarize_scores(fold_scores)

        # Record every metric for reporting. Only mean MAE guides the search.
        for metric, statistics in scores.items():
            for statistic, value in statistics.items():
                trial.set_user_attr(f"cv_{metric}_{statistic}", value)
        return scores["MAE"]["mean"]

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    first_trial = BASELINE_TRIALS[model_name].copy()
    if model_name == "Random Forest":
        # The baseline has depth 6. The first trial uses the deepest candidate.
        first_trial["max_depth"] = max(RANDOM_FOREST_DEPTHS)
    study.enqueue_trial(first_trial)
    if model_name == "Linear Regression":
        # Try each possible intercept setting exactly once.
        study.enqueue_trial({"fit_intercept": False})
        n_trials = TRIALS_PER_MODEL[model_name]
    study.optimize(objective, n_trials=n_trials)
    return study


def save_results(directory, model_name, study):
    """Save after each model, keeping the entries of models not tuned in this run."""
    parameters_path = directory / BEST_PARAMETERS_NAME
    saved = json.loads(parameters_path.read_text(encoding="utf-8")) if parameters_path.exists() else {}
    saved[model_name] = study.best_params
    parameters_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")

    results_path = directory / RESULTS_NAME
    trials = study.trials_dataframe()
    trials.insert(0, "model", model_name)
    if results_path.exists():
        previous = pd.read_csv(results_path)
        trials = pd.concat([previous[previous["model"] != model_name], trials], ignore_index=True)
    trials.to_csv(results_path, index=False)


def main():
    models = list(get_regression_models())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=models, default=models)
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--max-trials",
        type=int,
        help="Cap trials for each tree model. Linear Regression runs both settings.",
    )
    args = parser.parse_args()
    if args.max_trials is not None and args.max_trials < 1:
        parser.error("--max-trials must be positive.")

    bundle = load_split_bundle(args.split_strategy, args.dataset)
    directory = get_model_dir("tuned", args.split_strategy, args.dataset)
    directory.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        n_trials = TRIALS_PER_MODEL[model_name]
        if model_name != "Linear Regression" and args.max_trials is not None:
            n_trials = min(n_trials, args.max_trials)
        print(f"\nTuning {model_name} ({n_trials} trials)...", flush=True)
        study = tune_model(model_name, bundle.X_train, bundle.y_train, bundle.cv_folds, n_trials)
        save_results(directory, model_name, study)
        attributes = study.best_trial.user_attrs
        best = {
            metric: {stat: attributes[f"cv_{metric}_{stat}"] for stat in ("mean", "std")}
            for metric in ("MAE", "RMSE", "R2")
        }
        print(format_scores(model_name, best))
        print(f"Best hyperparameters: {study.best_params}", flush=True)
        best_model = build_regression_model(model_name, study.best_params)
        # Refit the winner on the complete training split for later predictions.
        pipeline = build_regression_pipeline(bundle.X_train, best_model)
        pipeline.fit(bundle.X_train, bundle.y_train)
        dump(pipeline, directory / model_artifact_filename(model_name))

    print(f"\nBest hyperparameters saved to: {directory / BEST_PARAMETERS_NAME}")
    print(f"All Optuna trials saved to:    {directory / RESULTS_NAME}")


if __name__ == "__main__":
    main()
