import argparse
import json
import sys
import time
from pathlib import Path
from joblib import Parallel, delayed, dump

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

from models import (
    build_regression_model,
    build_regression_pipeline,
    get_regression_models,
    get_tree_count,
    suggest_regression_parameters,
)
from splitting import make_split_bundle
from workflow import ARTIFACT_DIR, DATASET_PATH, get_model_artifact_path, load_training_data

N_TRIALS = 5
# Random Forest got worse after 5 trials (MAE 8.0 -> 11.35), so it gets more.
# Gradient Boosting and XGBoost search up to 700 trees, so they get more too.
TRIALS_PER_MODEL = {
    "Random Forest": 30,
    "Gradient Boosting": 35,
    "XGBoost": 35,
}
# Stop a model's search after this many seconds even if trials remain.
TIMEOUT_PER_MODEL_S = {"Random Forest": 2 * 60 * 60}
# Baseline settings tried first, so tuning can never end up worse than baseline.
BASELINE_TRIALS = {
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
}
CROSS_VALIDATION = KFold(n_splits=5, shuffle=True, random_state=42)


def _fit_and_score_fold(pipeline, X, y, train_index, validation_index):
    """Fit on one training fold and score MAE on its untouched validation fold.

    Preprocessing is fitted on the training fold only (it is inside the
    pipeline). Early stopping (GB, XGBoost) holds out part of the training
    fold, never the validation fold.
    """
    pipeline = clone(pipeline)
    start = time.perf_counter()
    pipeline.fit(X.iloc[train_index], y.iloc[train_index])
    fit_time = time.perf_counter() - start
    predictions = pipeline.predict(X.iloc[validation_index])
    mae = mean_absolute_error(y.iloc[validation_index], predictions)
    trees, stopped_early = get_tree_count(pipeline.named_steps["model"])
    return mae, trees, stopped_early, fit_time


def cross_validate_mae(pipeline, X, y, cv=CROSS_VALIDATION):
    """5-fold CV MAE plus trees used and fit time for every fold.

    Gives the same MAE as cross_val_score(scoring="neg_mean_absolute_error")
    but also reports what early stopping chose in each fold.
    """
    model = pipeline.named_steps["model"]
    # Single-threaded models (Gradient Boosting) train the folds in parallel;
    # multi-threaded ones (Random Forest, XGBoost) train them one at a time.
    fold_jobs = 1 if "n_jobs" in model.get_params() else cv.get_n_splits()
    results = Parallel(n_jobs=fold_jobs)(
        delayed(_fit_and_score_fold)(pipeline, X, y, train_index, validation_index)
        for train_index, validation_index in cv.split(X, y)
    )
    maes, trees, stopped_early, fit_times = zip(*results)
    return {
        "fold_mae": [float(value) for value in maes],
        "mae": float(np.mean(maes)),
        "fold_trees": list(trees),
        "early_stopping_folds": int(sum(stopped_early)),
        "fit_time_mean_s": float(np.mean(fit_times)),
    }


def update_json(path, model_name, value):
    """Re-read the file before writing, so other models' entries are kept."""
    saved = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    )
    saved[model_name] = value
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def main():
    all_models = list(get_regression_models())
    parser = argparse.ArgumentParser(description="Optuna tuning (TPE sampler).")
    parser.add_argument(
        "--models", nargs="+", choices=all_models, default=all_models,
        metavar="MODEL",
        help='Models to tune, e.g. --models "Random Forest" (default: all).',
    )
    parser.add_argument(
        "--split-strategy",
        choices=("random", "group", "chronological"),
        default="random",
        help="Splitting strategy for Optuna CV (default: random).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional CSV path (defaults to workflow DATASET_PATH for random, or H2_regression_v2.csv when specified).",
    )
    args = parser.parse_args()

    if args.split_strategy == "random" and args.dataset is None:
        X_train, y_train = load_training_data()
        cv_splitter = CROSS_VALIDATION
        tuned_dir = ARTIFACT_DIR / "tuned"
    else:
        dataset_path = args.dataset or (
            DATASET_PATH.parent / "H2_regression_v2.csv"
        )
        df = pd.read_csv(dataset_path)
        bundle = make_split_bundle(
            df, strategy=args.split_strategy, test_size=0.2, n_splits=5, random_state=42
        )
        X_train, y_train = bundle.X_train, bundle.y_train
        cv_splitter = bundle.cv_folds
        tuned_dir = ARTIFACT_DIR / "v2" / f"tuned_{args.split_strategy}"

    hyperparameters_path = tuned_dir / "best_hyperparameters.json"
    hyperparameters_path.parent.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        n_trials = TRIALS_PER_MODEL.get(model_name, N_TRIALS)
        print(f"\nTuning {model_name} ({n_trials} trials, split={args.split_strategy})...", flush=True)

        def objective(trial):
            parameters = suggest_regression_parameters(trial, model_name)
            model = build_regression_model(model_name, parameters)
            pipeline = build_regression_pipeline(X_train, model=model)
            scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv_splitter,
                scoring="neg_mean_absolute_error",
            )
            trial.set_user_attr("fit_time_mean_s", cv_result["fit_time_mean_s"])
            return cv_result["mae"]

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        if model_name in BASELINE_TRIALS:
            study.enqueue_trial(BASELINE_TRIALS[model_name])
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=TIMEOUT_PER_MODEL_S.get(model_name),
            show_progress_bar=True,
        )
        trials_path = tuned_dir / (
            model_name.lower().replace(" ", "_") + "_optuna_trials.csv"
        )
        study.trials_dataframe().to_csv(trials_path, index=False)
        completed_trials = [
            trial for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        print(f"Completed trials: {len(completed_trials)} (log: {trials_path})")
        # Keep the saved settings of models that are not re-tuned in this run
        update_json(hyperparameters_path, model_name, study.best_params)
        best_attrs = study.best_trial.user_attrs
        print(
            f"\n===== {model_name} (Optuna 5-Fold {args.split_strategy} CV) =====\n"
            f"Best MAE: {study.best_value:.2f}\n"
            f"Best hyperparameters: {study.best_params}\n"
            f"Trees used per fold: {best_attrs.get('fold_trees')} "
            f"(early stopping in {best_attrs.get('early_stopping_folds')}/5 folds)\n"
            f"Saved best hyperparameters to: {hyperparameters_path}"
        )
        search_time = time.perf_counter() - tuning_start

        best_model = build_regression_model(model_name, study.best_params)
        pipeline = build_regression_pipeline(X_train, model=best_model)
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        final_fit_time = time.perf_counter() - start
        final_trees, final_stopped_early = get_tree_count(
            pipeline.named_steps["model"]
        )
        print(
            f"Final model trees: {final_trees} "
            f"(early stopping triggered: {final_stopped_early})"
        )

        artifact_path = (
            get_model_artifact_path("tuned", model_name)
            if args.split_strategy == "random" and args.dataset is None
            else tuned_dir / (model_name.lower().replace(" ", "_") + ".joblib")
        )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        dump(pipeline, artifact_path)
        print(f"Saved tuned model to: {artifact_path}")

        update_json(summary_path, model_name, {
            "best_cv_mae": study.best_value,
            "best_fold_mae": best_attrs.get("fold_mae"),
            "best_hyperparameters": study.best_params,
            "completed_trials": len(completed_trials),
            "best_trial_fold_trees": best_attrs.get("fold_trees"),
            "best_trial_early_stopping_folds": best_attrs.get(
                "early_stopping_folds"
            ),
            "final_model_trees": final_trees,
            "final_model_early_stopping": bool(final_stopped_early),
            "search_time_s": search_time,
            "final_fit_time_s": final_fit_time,
            "features": list(X_train.columns),
        })


if __name__ == "__main__":
    main()