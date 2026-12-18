"""Step 1: 5-fold cross-validation of every model with baseline settings."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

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
from regression.models import build_regression_pipeline, get_baseline_regression_models
from regression.workflow import (
    SPLIT_STRATEGIES,
    get_baseline_report,
    get_model_dir,
    load_split_bundle,
    model_artifact_filename,
)


def main():
    models = get_baseline_regression_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--models", nargs="+", choices=list(models), default=list(models))
    args = parser.parse_args()

    bundle = load_split_bundle(args.split_strategy, args.dataset)
    X, y, folds = bundle.X_train, bundle.y_train, bundle.cv_folds
    model_dir = get_model_dir("baseline", args.split_strategy, args.dataset)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_path, data_version = get_baseline_report(args.split_strategy, args.dataset)

    rows = []
    for name in args.models:
        print(f"\nCross-validating {name} ({len(folds)}-fold, {args.split_strategy} split)...", flush=True)
        pipeline = build_regression_pipeline(X, models[name])
        predictions, times = cross_validate_folds(pipeline, X, y, folds)
        fold_scores = calculate_metrics_for_each_fold(y, folds, predictions)
        scores = summarize_scores(fold_scores)
        print(format_scores(name, scores), flush=True)

        start = perf_counter()
        pipeline.fit(X, y)
        final_fit_time = perf_counter() - start
        dump(pipeline, model_dir / model_artifact_filename(name))

        row = {
            "model": name,
            "data_version": data_version,
            "hyperparameters": json.dumps(models[name].get_params(), default=str),
            "fit_time_mean_s": times.mean(),
            "final_fit_time_s": final_fit_time,
        }
        for metric, statistics in scores.items():
            for statistic, value in statistics.items():
                row[f"cv_{metric}_{statistic}"] = value
        rows.append(row)

    # Keep earlier results for models that were not run this time.
    results = pd.DataFrame(rows)
    if results_path.exists():
        previous = pd.read_csv(results_path)
        keep = (previous["data_version"] != data_version) | (
            previous["model"].isin(list(models)) & ~previous["model"].isin(args.models)
        )
        results = pd.concat([previous.loc[keep], results], ignore_index=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    print(f"\nSaved cross-validation results to {results_path}")


if __name__ == "__main__":
    main()
