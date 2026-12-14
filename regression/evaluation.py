import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from joblib import load
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate


SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def cross_validate_regression(pipeline, X, y, folds):
    results = cross_validate(pipeline, X, y, cv=folds, scoring=SCORING, error_score="raise")
    scores = {
        metric: results[f"test_{metric}"] * (-1 if scorer.startswith("neg_") else 1)
        for metric, scorer in SCORING.items()
    }
    return scores, results["fit_time"]


def compute_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def prediction_metrics(y_true, y_pred):
    errors = np.asarray(y_pred) - np.asarray(y_true)
    return {
        **compute_metrics(y_true, y_pred),
        "Mean Error": errors.mean(),
        "Underprediction Rate": (errors < 0).mean(),
    }


def evaluate_regression_model(model, X_val, y_val, model_name="Baseline Model"):
    """Evaluate a fitted regression pipeline on the supplied data."""
    metrics = compute_metrics(y_val, model.predict(X_val))
    metrics = {"Model": model_name, **{
        name: round(score, 4 if name == "R2" else 2) for name, score in metrics.items()
    }}
    print(f"\n===== {model_name} Evaluation Results =====")
    for name in SCORING:
        print(f"{name:5}: {metrics[name]}")
    return metrics


def validation_columns(model_dir, stage, baseline_report):
    """Read validation and timing from training reports before scoring the holdout."""
    from regression.blend_model import RF_XGBOOST_NAME, RF_XGBOOST_REPORT
    from regression.blending import THREE_MODEL_REPORT

    rows = {}
    if stage == "baseline":
        path, data_version = baseline_report
        if path.exists():
            for record in pd.read_csv(path).to_dict("records"):
                if record["data_version"] != data_version:
                    continue
                rows[record["model"]] = {
                    **{
                        f"CV {metric} {stat.title()}": record.get(f"cv_{metric}_{stat}")
                        for metric in ("MAE", "RMSE", "R2", "Mean Error", "Underprediction Rate")
                        for stat in ("mean", "std")
                    },
                    "CV Fit Time (s) Mean": record.get("fit_time_mean_s"),
                    "CV Fit Time (s) Std": record.get("fit_time_std_s"),
                    "Final Fit Time (s)": record.get("final_fit_time_s"),
                }
    else:
        path = model_dir / "tuning_summary.json"
        if path.exists():
            for name, report in json.loads(path.read_text(encoding="utf-8")).items():
                scores = report.get("cv_metrics", {})
                rows[name] = {
                    **format_cv(scores),
                    "CV Fit Time (s) Mean": report.get("cv_fit_time_mean_s"),
                    "CV Fit Time (s) Std": report.get("cv_fit_time_std_s"),
                    "Final Fit Time (s)": report.get("final_fit_time_s"),
                }

    for name, filename in ((RF_XGBOOST_NAME, RF_XGBOOST_REPORT), ("Three-model Blend", THREE_MODEL_REPORT)):
        path = model_dir / filename
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            for member, scores in report["models"].items():
                rows.setdefault(member, {}).update(format_cv(scores))
            rows[name] = {
                **format_cv(report["blend"]),
                **format_cv({"Fit Time (s)": report.get("cv_fit_time_s", {})}),
                "Final Fit Time (s)": report.get("fit_time_s"),
                **{f"{member} Weight": weight for member, weight in report["weights"].items()},
            }
    return rows


def format_cv(scores):
    return {
        f"CV {metric} {stat.title()}": value
        for metric, statistics in scores.items()
        for stat, value in statistics.items()
    }


def main():
    from regression.blend_model import RF_XGBOOST_NAME, normalize_weights
    from regression.blending import BLEND_MODELS, DEFAULT_WEIGHTS, THREE_MODEL_ARTIFACT
    from regression.models import get_regression_models
    from regression.splitting import DAY_ZERO, compute_day_of_booking
    from regression.visualization import plot_regression_comparison
    from regression.workflow import (
        OUTPUT_DIR,
        SPLIT_STRATEGIES,
        get_baseline_report,
        get_model_dir,
        get_run_dir,
        load_split_bundle,
        model_artifact_filename,
        resolve_dataset_path,
    )

    parser = argparse.ArgumentParser(description="Compare regression models on the held-out split.")
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    paired_models = [*get_regression_models(), RF_XGBOOST_NAME]
    parser.add_argument("--models", nargs="+", choices=[*paired_models, "MLP Regressor"])
    args = parser.parse_args()
    dataset = resolve_dataset_path(args.split_strategy, args.dataset)
    bundle = load_split_bundle(args.split_strategy, dataset)
    X_test, y_test = bundle.X_test, bundle.y_test

    model_paths = {}
    validation = {}
    model_dirs = {}
    for stage in ("baseline", "tuned"):
        model_dir = get_model_dir(stage, args.split_strategy, dataset)
        model_dirs[stage] = model_dir
        rows = validation_columns(model_dir, stage, get_baseline_report(args.split_strategy, dataset))
        validation.update({f"{name} {stage.title()}": row for name, row in rows.items()})
        model_names = paired_models.copy()
        if stage == "baseline" and (
            "MLP Regressor" in (args.models or ()) or (model_dir / "mlp_regressor.joblib").exists()
        ):
            model_names.append("MLP Regressor")
        for name in model_names:
            if args.models is not None and name not in args.models:
                continue
            model_paths[f"{name} {stage.title()}"] = model_dir / model_artifact_filename(name)
    missing_artifacts = [path for path in model_paths.values() if not path.exists()]
    if missing_artifacts:
        missing_paths = "\n".join(str(path) for path in missing_artifacts)
        raise FileNotFoundError(
            "Train the requested models with regression.train_baseline, regression.tuning, or regression.blending. "
            f"Missing model artifacts:\n{missing_paths}"
        )

    predictions = {name: load(path).predict(X_test) for name, path in model_paths.items()}
    if args.models is None or set(BLEND_MODELS).issubset(args.models):
        weights = normalize_weights(DEFAULT_WEIGHTS)
        for stage, label in (("baseline", "Three-model Blend (Fixed)"), ("tuned", "Three-model Blend Tuned")):
            path = model_dirs[stage] / THREE_MODEL_ARTIFACT
            predictions[label] = load(path).predict(X_test) if path.exists() else np.column_stack([
                predictions[f"{name} {stage.title()}"] for name in BLEND_MODELS
            ]) @ weights
        validation["Three-model Blend (Fixed)"] = validation.get("Three-model Blend Baseline", {})

    rows = []
    monthly_errors = {}
    booking_month = None
    if {"DaysSinceDay0", "LeadTime"}.issubset(X_test.columns):
        booking_month = (
            DAY_ZERO + pd.to_timedelta(compute_day_of_booking(X_test), unit="D")
        ).dt.to_period("M")
    for name, prediction in predictions.items():
        error = prediction - y_test.to_numpy()
        rows.append({
            "Model": name,
            **prediction_metrics(y_test, prediction),
            **validation.get(name, {}),
        })
        if booking_month is not None:
            monthly_errors[name] = pd.Series(error, index=booking_month).groupby(level=0).mean()

    results = pd.DataFrame(rows)
    results_dir = get_run_dir(OUTPUT_DIR, args.split_strategy, dataset)
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.split_strategy}_test"
    if args.models is not None:
        prefix += "_selected"
    comparison_path = results_dir / f"{prefix}_comparison.csv"
    results.to_csv(comparison_path, index=False)
    monthly = pd.DataFrame(monthly_errors).rename_axis("Booking Month")
    if not monthly.empty:
        monthly.to_csv(results_dir / f"{prefix}_monthly_mean_error.csv")
    plot_regression_comparison(results, monthly, results_dir, prefix)
    print(f"\n{args.split_strategy.title()} holdout ({len(y_test):,} bookings)")
    if args.split_strategy == "chronological":
        print(f"{bundle.metadata['test_start_date']} to {bundle.metadata['test_end_date']}")
    display = (
        "Model", "MAE", "RMSE", "R2", "Mean Error", "Underprediction Rate",
        "CV MAE Mean", "CV MAE Std", "CV Fit Time (s) Mean", "Final Fit Time (s)",
    )
    print(results.loc[:, results.columns.intersection(display, sort=False)].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))
    print(f"\nSaved test comparison to {comparison_path}")


if __name__ == "__main__":
    main()
