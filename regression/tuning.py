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

from regression.metrics import cross_validate_folds, format_scores, score_folds, summarize_scores
from regression.models import (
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
# Baseline values for every parameter Optuna varies. For XGBoost, use the
# effective booster defaults that the scikit-learn wrapper leaves unset.
BASELINE_TRIALS = {
    "Linear Regression": {"fit_intercept": True},
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 6,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
    "Gradient Boosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "subsample": 1.0,
    },
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.3,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
}


def suggest_regression_parameters(trial, model_name):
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


def tune_model(model_name, X, y, folds, n_trials):
    def objective(trial):
        model = build_regression_model(model_name, suggest_regression_parameters(trial, model_name))
        predictions, _ = cross_validate_folds(build_regression_pipeline(X, model), X, y, folds)
        scores = summarize_scores(score_folds(y, folds, predictions))
        for metric, statistics in scores.items():
            for statistic, value in statistics.items():
                trial.set_user_attr(f"cv_{metric}_{statistic}", value)
        return scores["MAE"]["mean"]

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    first_trial = BASELINE_TRIALS[model_name]
    if model_name == "Random Forest":
        first_trial = {**first_trial, "max_depth": max(RANDOM_FOREST_DEPTHS)}
    study.enqueue_trial(first_trial)
    if model_name == "Linear Regression":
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
        pipeline = build_regression_pipeline(bundle.X_train, best_model).fit(bundle.X_train, bundle.y_train)
        dump(pipeline, directory / model_artifact_filename(model_name))

    print(f"\nBest hyperparameters saved to: {directory / BEST_PARAMETERS_NAME}")
    print(f"All Optuna trials saved to:    {directory / RESULTS_NAME}")


if __name__ == "__main__":
    main()
