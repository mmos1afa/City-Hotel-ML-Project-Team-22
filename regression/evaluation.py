"""Step 5: score saved models on the test split.

  python -m regression.evaluation                     blend vs hybrid
  python -m regression.evaluation --models baseline   baseline models only
  python -m regression.evaluation --models tuned      tuned models only
  python -m regression.evaluation --models baseline tuned blend hybrid
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import load
from sklearn.ensemble import GradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.blending import BLEND_MODELS, FittedPredictionBlend
from regression.hybrid_model import XGBoostRFResidualRegressor
from regression.metrics import compute_metrics
from regression.models import get_baseline_regression_models, get_regression_models
from regression.visualization import plot_mae_comparison
from regression.workflow import (
    BLEND_ARTIFACT,
    HYBRID_ARTIFACT,
    OUTPUT_DIR,
    SPLIT_STRATEGIES,
    get_model_dir,
    get_run_dir,
    load_best_parameters,
    load_split_bundle,
    model_artifact_filename,
)

GROUPS = ("baseline", "tuned", "blend", "hybrid")


def matches(pipeline, columns, parameters):
    """True if a saved pipeline uses these features and settings, without early stopping."""
    model = pipeline.named_steps["model"]
    settings = model.get_params()
    # MLP also has n_iter_no_change, but there it is only a training-loss stop.
    early_stopped_boosting = isinstance(model, GradientBoostingRegressor) and model.n_iter_no_change
    return (
        list(pipeline.feature_names_in_) == columns
        and all(settings.get(name) == value for name, value in parameters.items())
        and not settings.get("early_stopping")
        and not settings.get("early_stopping_rounds")
        and not early_stopped_boosting
    )


def load_current(path, step, is_current):
    """Load a saved model, refusing missing files and files made by older code or settings."""
    if not path.exists():
        raise ValueError(f"{path.name} is missing. Run: python -m regression.{step}")
    try:
        model = load(path)
    except (AttributeError, ModuleNotFoundError):
        model = None
    if model is None or not is_current(model):
        raise ValueError(f"{path.name} is out of date. Run again: python -m regression.{step}")
    return model


def saved_models(group, strategy, dataset, columns):
    """Yield (display name, path, step that creates it, check) for one group."""
    if group == "baseline":
        directory = get_model_dir("baseline", strategy, dataset)
        for name in get_baseline_regression_models():
            yield (f"{name} (baseline)", directory / model_artifact_filename(name), "train_baseline",
                   lambda model: matches(model, columns, {}))
        return

    directory = get_model_dir("tuned", strategy, dataset)
    if group == "tuned":
        for name in get_regression_models():
            best = load_best_parameters(directory, (name,))[name]
            yield (f"{name} (tuned)", directory / model_artifact_filename(name), "tuning",
                   lambda model, best=best: matches(model, columns, best))
    elif group == "blend":
        best = load_best_parameters(directory, BLEND_MODELS)
        yield ("Ensemble (weighted blend)", directory / BLEND_ARTIFACT, "blending",
               lambda model: isinstance(model, FittedPredictionBlend)
               and all(matches(pipeline, columns, best[name]) for name, pipeline in model.estimators))
    else:
        best = load_best_parameters(directory, ("XGBoost",))["XGBoost"]
        yield ("Hybrid (XGBoost + RF)", directory / HYBRID_ARTIFACT, "hybrid_model",
               lambda model: isinstance(model, XGBoostRFResidualRegressor)
               and matches(model.xgboost_pipeline_, columns, best))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=GROUPS, default=["blend", "hybrid"])
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    groups = [group for group in GROUPS if group in args.models]

    bundle = load_split_bundle(args.split_strategy, args.dataset)
    columns = list(bundle.X_test.columns)
    rows, problems = [], []
    for group in groups:
        try:
            for name, path, step, is_current in saved_models(group, args.split_strategy, args.dataset, columns):
                try:
                    model = load_current(path, step, is_current)
                except ValueError as error:
                    problems.append(str(error))
                    continue
                print(f"Testing {name}...", flush=True)
                rows.append({"Model": name, "Group": group,
                             **compute_metrics(bundle.y_test, model.predict(bundle.X_test))})
        except ValueError as error:  # no saved Optuna settings yet
            problems.append(str(error))
    if problems:
        parser.error("\n  " + "\n  ".join(problems))

    results = pd.DataFrame(rows)
    label = "hybrid_vs_ensemble" if groups == ["blend", "hybrid"] else "test_" + "_".join(groups)
    results_dir = get_run_dir(OUTPUT_DIR, args.split_strategy, args.dataset)
    results_dir.mkdir(parents=True, exist_ok=True)
    table_path = results_dir / f"{args.split_strategy}_{label}.csv"
    graph_path = results_dir / f"{args.split_strategy}_{label}_mae.png"
    results.drop(columns="Group").to_csv(table_path, index=False)
    plot_mae_comparison(results, graph_path, len(bundle.y_test))

    print(f"\n{args.split_strategy.title()} test split ({len(bundle.y_test):,} bookings)")
    print(results.drop(columns="Group").to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved scores to {table_path}")
    print(f"Saved MAE graph to {graph_path}")


if __name__ == "__main__":
    main()
