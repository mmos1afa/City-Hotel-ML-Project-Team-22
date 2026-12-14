import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from joblib import dump

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.blend_model import RF_XGBOOST_NAME
from regression.blending import BlendTraining, score_validation_folds, summarize_scores, train_blend
from regression.models import get_baseline_regression_models
from regression.workflow import (
    SPLIT_STRATEGIES,
    get_baseline_report,
    get_model_dir,
    load_split_bundle,
    model_artifact_filename,
)


def main():
    models = get_baseline_regression_models()
    model_names = [*models, RF_XGBOOST_NAME]
    parser = argparse.ArgumentParser(description="Train and cross-validate baseline regression models.")
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--models", nargs="+", choices=model_names, default=model_names)
    args = parser.parse_args()

    bundle = load_split_bundle(args.split_strategy, args.dataset)
    X, y, folds = bundle.X_train, bundle.y_train, bundle.cv_folds
    if args.split_strategy == "chronological":
        models["MLP Regressor"].set_params(early_stopping=False)

    model_dir = get_model_dir("baseline", args.split_strategy, args.dataset)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_path, data_version = get_baseline_report(args.split_strategy, args.dataset)
    training = BlendTraining(X, y, folds)

    rows = []
    for name in args.models:
        if name == RF_XGBOOST_NAME:
            report = train_blend(training, "baseline", model_dir, args.split_strategy)
            scores = report["blend"]
            cv_time = report["cv_fit_time_s"]
            fit_time = report["fit_time_s"]
            parameters = {"weights": report["weights"]}
        else:
            model = models[name]
            print(f"\n===== {name} Baseline ({len(folds)}-fold {args.split_strategy} CV) =====", flush=True)
            predictions, times = training.validate(model)
            scores = summarize_scores(score_validation_folds(y, folds, predictions))
            cv_time = summarize_scores({"fit": times})["fit"]
            pipeline, fit_time = training.fit_component(name, model, model_dir, reuse_trained=False)
            artifact = model_dir / model_artifact_filename(name)
            dump(pipeline, artifact)
            print(f"Saved {artifact}", flush=True)
            parameters = model.get_params()
        print(f"CV MAE {scores['MAE']['mean']:.4f} +/- {scores['MAE']['std']:.4f}", flush=True)
        row = {
            "model": name,
            "stage": "baseline",
            "data_version": data_version,
            "preprocessing": "numeric: median + StandardScaler; categorical: most frequent + OneHotEncoder",
            "features": ", ".join(X.columns),
            "hyperparameters": json.dumps(parameters, default=str),
            "fit_time_mean_s": cv_time["mean"],
            "fit_time_std_s": cv_time["std"],
            "final_fit_time_s": fit_time,
        }
        for metric, values in scores.items():
            for statistic, value in values.items():
                row[f"cv_{metric}_{statistic}"] = value
        rows.append(row)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    current = pd.DataFrame(rows)
    if results_path.exists():
        previous = pd.read_csv(results_path)
        same_version = previous["data_version"] == data_version
        keep = ~same_version | (previous["model"].isin(model_names) & ~previous["model"].isin(args.models))
        current = pd.concat([previous.loc[keep], current], ignore_index=True)
    current.to_csv(results_path, index=False)
    print(f"\nSaved CV results to {results_path}")


if __name__ == "__main__":
    main()
