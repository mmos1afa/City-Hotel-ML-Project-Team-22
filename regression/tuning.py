import argparse
import json
import sys
import time
from pathlib import Path
from joblib import Parallel, delayed, dump

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.model_selection import KFold

from regression.blend_model import RF_XGBOOST_MODELS, RF_XGBOOST_NAME
from regression.blending import BlendTraining, summarize_scores, train_blend
from regression.evaluation import prediction_metrics
from regression.models import (
    build_regression_pipeline,
    build_tuned_regression_model,
    get_regression_models,
    get_tree_count,
    suggest_regression_parameters,
)
from regression.workflow import (
    N_SPLITS,
    RANDOM_STATE,
    SPLIT_STRATEGIES,
    get_model_dir,
    load_split_bundle,
    model_artifact_filename,
)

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
CROSS_VALIDATION = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def _fit_and_score_fold(pipeline, X, y, train_index, validation_index):
    """Fit on one training fold and score MAE on its untouched validation fold.

    Preprocessing is fitted on the training fold only (it is inside the
    pipeline). When enabled, early stopping holds out part of the training
    fold without using the outer validation fold.
    """
    pipeline = clone(pipeline)
    start = time.perf_counter()
    pipeline.fit(X.iloc[train_index], y.iloc[train_index])
    fit_time = time.perf_counter() - start
    predictions = pipeline.predict(X.iloc[validation_index])
    metrics = prediction_metrics(y.iloc[validation_index], predictions)
    trees, stopped_early = get_tree_count(pipeline.named_steps["model"])
    return metrics, trees, stopped_early, fit_time


def cross_validate_mae(pipeline, X, y, cv=CROSS_VALIDATION):
    """5-fold CV MAE plus trees used and fit time for every fold.

    Gives the same MAE as cross_val_score(scoring="neg_mean_absolute_error")
    but also reports what early stopping chose in each fold.
    """
    model = pipeline.named_steps["model"]
    # Single-threaded models (Gradient Boosting) train the folds in parallel;
    # multi-threaded ones (Random Forest, XGBoost) train them one at a time.
    folds = list(cv.split(X, y)) if hasattr(cv, "split") else cv
    fold_jobs = 1 if "n_jobs" in model.get_params() else len(folds)
    results = Parallel(n_jobs=fold_jobs)(
        delayed(_fit_and_score_fold)(pipeline, X, y, train_index, validation_index)
        for train_index, validation_index in folds
    )
    metrics, trees, stopped_early, fit_times = zip(*results)
    scores = {metric: np.array([fold[metric] for fold in metrics]) for metric in metrics[0]}
    return {
        "fold_mae": scores["MAE"].tolist(),
        "mae": float(scores["MAE"].mean()),
        "cv_metrics": summarize_scores(scores),
        "fold_trees": list(trees),
        "early_stopping_folds": int(sum(stopped_early)),
        "fit_time_mean_s": float(np.mean(fit_times)),
        "fit_time_std_s": float(np.std(fit_times)),
    }


def update_json(path, model_name, value):
    """Re-read the file before writing, so other models' entries are kept."""
    saved = read_json(path)
    saved[model_name] = value
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_tuning_summary(path, model_name, value):
    names = [*get_regression_models(), RF_XGBOOST_NAME]
    summary = {name: result for name, result in read_json(path).items() if name in names}
    summary[model_name] = value
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    all_models = list(get_regression_models())
    parser = argparse.ArgumentParser(description="Optuna tuning (TPE sampler).")
    parser.add_argument(
        "--models", nargs="+", choices=[*all_models, RF_XGBOOST_NAME], default=all_models,
        metavar="MODEL",
        help=f'Individual models to tune (default: all), or "{RF_XGBOOST_NAME}" to blend saved settings.',
    )
    parser.add_argument(
        "--split-strategy",
        choices=SPLIT_STRATEGIES,
        default="random",
        help="Splitting strategy for Optuna CV (default: random).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional CSV path (defaults to the original random dataset or H2_regression_v2.csv).",
    )
    parser.add_argument(
        "--reuse-parameters", action="store_true",
        help="Refit with the saved parameters for this dataset and split, skipping Optuna.",
    )
    parser.add_argument(
        "--max-trials", type=int,
        help="Optional cap on the number of Optuna trials per requested individual model.",
    )
    args = parser.parse_args()
    if args.max_trials is not None and args.max_trials < 1:
        parser.error("--max-trials must be positive.")
    individual_models = [name for name in args.models if name != RF_XGBOOST_NAME]
    fit_blend = RF_XGBOOST_NAME in args.models or bool(
        set(individual_models).intersection(RF_XGBOOST_MODELS)
    )

    bundle = load_split_bundle(args.split_strategy, args.dataset)
    X_train, y_train, folds = bundle.X_train, bundle.y_train, bundle.cv_folds
    tuned_dir = get_model_dir("tuned", args.split_strategy, args.dataset)

    hyperparameters_path = tuned_dir / "best_hyperparameters.json"
    summary_path = tuned_dir / "tuning_summary.json"
    tuned_dir.mkdir(parents=True, exist_ok=True)
    best_hyperparameters = read_json(hyperparameters_path)
    if args.reuse_parameters:
        missing = set(individual_models) - best_hyperparameters.keys()
        if missing:
            parser.error(f"Saved parameters missing from {hyperparameters_path}: {', '.join(sorted(missing))}.")

    for model_name in individual_models:
        if args.reuse_parameters:
            model = build_tuned_regression_model(
                model_name, best_hyperparameters[model_name], args.split_strategy
            )
            pipeline = build_regression_pipeline(X_train, model=model)
            cv = cross_validate_mae(pipeline, X_train, y_train, cv=folds)
            fit = fit_and_save(model_name, model, X_train, y_train, tuned_dir)
            previous = read_json(summary_path).get(model_name, {})
            update_tuning_summary(summary_path, model_name, {
                **previous,
                "best_hyperparameters": best_hyperparameters[model_name],
                **validation_summary(cv),
                **fit,
            })
            continue

        n_trials = TRIALS_PER_MODEL.get(model_name, N_TRIALS)
        if args.max_trials is not None:
            n_trials = min(n_trials, args.max_trials)
        print(f"\nTuning {model_name} ({n_trials} trials, split={args.split_strategy})...", flush=True)

        def objective(trial):
            parameters = suggest_regression_parameters(trial, model_name)
            model = build_tuned_regression_model(model_name, parameters, args.split_strategy)
            pipeline = build_regression_pipeline(X_train, model=model)
            cv_result = cross_validate_mae(pipeline, X_train, y_train, cv=folds)
            for key, value in cv_result.items():
                trial.set_user_attr(key, value)
            return cv_result["mae"]

        tuning_start = time.perf_counter()
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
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
            f"(early stopping in {best_attrs.get('early_stopping_folds')}/{len(folds)} folds)\n"
            f"Saved best hyperparameters to: {hyperparameters_path}"
        )
        search_time = time.perf_counter() - tuning_start

        best_model = build_tuned_regression_model(model_name, study.best_params, args.split_strategy)
        fit_summary = fit_and_save(model_name, best_model, X_train, y_train, tuned_dir)

        update_tuning_summary(summary_path, model_name, {
            **validation_summary(best_attrs),
            "best_hyperparameters": study.best_params,
            "completed_trials": len(completed_trials),
            "best_trial_fold_trees": best_attrs.get("fold_trees"),
            "best_trial_early_stopping_folds": best_attrs.get(
                "early_stopping_folds"
            ),
            "search_time_s": search_time,
            **fit_summary,
        })

    if fit_blend:
        missing = set(RF_XGBOOST_MODELS) - read_json(hyperparameters_path).keys()
        if missing:
            message = f"{RF_XGBOOST_NAME} needs saved parameters for {', '.join(sorted(missing))}."
            if RF_XGBOOST_NAME in args.models:
                parser.error(message)
            print(message)
            return
        training = BlendTraining(X_train, y_train, folds)
        report = train_blend(training, "tuned", tuned_dir, args.split_strategy, reuse_trained=True)
        update_tuning_summary(summary_path, RF_XGBOOST_NAME, {
            "cv_metrics": report["blend"],
            "cv_fit_time_mean_s": report["cv_fit_time_s"]["mean"],
            "cv_fit_time_std_s": report["cv_fit_time_s"]["std"],
            "weights": report["weights"],
            "best_hyperparameters": report["best_hyperparameters"],
            "final_fit_time_s": report["fit_time_s"],
        })


def validation_summary(cv):
    return {
        "best_cv_mae": cv["mae"],
        "best_fold_mae": cv["fold_mae"],
        "cv_metrics": cv["cv_metrics"],
        "cv_fit_time_mean_s": cv["fit_time_mean_s"],
        "cv_fit_time_std_s": cv["fit_time_std_s"],
    }


def fit_and_save(model_name, model, X_train, y_train, tuned_dir):
    pipeline = build_regression_pipeline(X_train, model=model)
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    trees, stopped_early = get_tree_count(model)
    artifact_path = tuned_dir / model_artifact_filename(model_name)
    dump(pipeline, artifact_path)
    print(f"Saved tuned model to: {artifact_path} (trees: {trees}, early stopping: {stopped_early})")
    return {
        "final_model_trees": trees,
        "final_model_early_stopping": bool(stopped_early),
        "final_fit_time_s": fit_time,
        "features": list(X_train.columns),
    }


if __name__ == "__main__":
    main()
