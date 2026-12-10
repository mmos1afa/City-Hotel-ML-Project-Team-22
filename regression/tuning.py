import argparse
import json
import sys
from pathlib import Path
from joblib import dump

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

import optuna
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

from models import (
    build_regression_model,
    build_regression_pipeline,
    get_regression_models,
    suggest_regression_parameters,
)
from splitting import make_split_bundle
from workflow import ARTIFACT_DIR, DATASET_PATH, get_model_artifact_path, load_training_data

N_TRIALS = 5
# Random Forest got worse after 5 trials (MAE 8.0 -> 11.35), so it gets more.
TRIALS_PER_MODEL = {"Random Forest": 30}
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
    # Keep the saved settings of models that are not re-tuned in this run
    best_hyperparameters = (
        json.loads(hyperparameters_path.read_text(encoding="utf-8"))
        if hyperparameters_path.exists() else {}
    )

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
            return -scores.mean()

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
        print(f"Completed trials: {len(study.trials)} (log: {trials_path})")
        best_hyperparameters[model_name] = study.best_params
        hyperparameters_path.write_text(
            json.dumps(best_hyperparameters, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"\n===== {model_name} (Optuna 5-Fold {args.split_strategy} CV) =====\n"
            f"Best MAE: {study.best_value:.2f}\n"
            f"Best hyperparameters: {study.best_params}\n"
            f"Saved best hyperparameters to: {hyperparameters_path}"
        )

        best_model = build_regression_model(model_name, study.best_params)
        pipeline = build_regression_pipeline(X_train, model=best_model)
        pipeline.fit(X_train, y_train)

        artifact_path = (
            get_model_artifact_path("tuned", model_name)
            if args.split_strategy == "random" and args.dataset is None
            else tuned_dir / (model_name.lower().replace(" ", "_") + ".joblib")
        )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        dump(pipeline, artifact_path)
        print(f"Saved tuned model to: {artifact_path}")


if __name__ == "__main__":
    main()