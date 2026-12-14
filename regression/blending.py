"""Cross-validate and train regression blends on the training split."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib import Parallel, cpu_count, delayed, dump, hash as model_hash, load
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.blend_model import (
    FittedPredictionBlend,
    RF_XGBOOST_ARTIFACT,
    RF_XGBOOST_MODELS,
    RF_XGBOOST_NAME,
    RF_XGBOOST_REPORT,
    RF_XGBOOST_WEIGHTS,
    normalize_weights,
)
from regression.evaluation import prediction_metrics
from regression.models import (
    build_regression_pipeline,
    build_tuned_regression_model,
    get_regression_models,
)
from regression.workflow import (
    N_SPLITS,
    RANDOM_STATE,
    SPLIT_STRATEGIES,
    get_model_dir,
    load_split_bundle,
    model_artifact_filename,
)


BLEND_MODELS = ("Random Forest", "Gradient Boosting", "XGBoost")
DEFAULT_WEIGHTS = (1, 1, 2)
CROSS_VALIDATION_JOBS = min(N_SPLITS, cpu_count())
THREE_MODEL_ARTIFACT = "voting_regressor.joblib"
THREE_MODEL_REPORT = "blending_validation_results.json"


def calculate_fold_metrics(y_true, y_pred, folds):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        raise ValueError("Validation predictions must be finite and match target shape.")
    folds = list(folds)
    scores = score_validation_folds(y_true, folds, [y_pred[val] for _, val in folds])
    return {metric: scores[metric] for metric in ("MAE", "RMSE", "R2")}


def summarize_scores(fold_scores):
    return {
        metric: {"mean": float(scores.mean()), "std": float(scores.std())}
        for metric, scores in fold_scores.items()
    }


def score_validation_folds(y, folds, predictions):
    y = np.asarray(y)
    scores = [
        prediction_metrics(y[val_idx], prediction)
        for (_, val_idx), prediction in zip(folds, predictions, strict=True)
    ]
    return {metric: np.array([fold[metric] for fold in scores]) for metric in scores[0]}


def select_rf_xgboost_weights(y, folds, rf_predictions, xgb_predictions):
    """Minimize mean fold MAE over the complementary 5-percentage-point grid."""
    y = np.asarray(y)
    actual = [y[val_idx] for _, val_idx in folds]
    predictions = [
        np.column_stack((rf, xgb))
        for rf, xgb in zip(rf_predictions, xgb_predictions, strict=True)
    ]
    candidates = []
    for step in range(21):
        weights = (step / 20, (20 - step) / 20)
        mae = np.mean([
            mean_absolute_error(target, fold_pred @ weights)
            for target, fold_pred in zip(actual, predictions, strict=True)
        ])
        candidates.append({"weights": weights, "cv_mae": float(mae)})
    best = min(candidates, key=lambda row: (row["cv_mae"], abs(row["weights"][0] - 0.5)))
    return best["weights"], candidates


def _fit_fold_predict(model, X, y, train_idx, val_idx):
    pipeline = build_regression_pipeline(X.iloc[train_idx], model=clone(model))
    start = perf_counter()
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    fit_time = perf_counter() - start
    return pipeline.predict(X.iloc[val_idx]), fit_time


class BlendTraining:
    """Reuse fold predictions for identical configurations on one training split."""

    def __init__(self, X, y, folds, jobs=CROSS_VALIDATION_JOBS):
        self.X, self.y, self.folds, self.jobs = X, y, folds, jobs
        self.validation = {}
        self.fitted = {}

    def validate(self, model):
        key = model_hash(model)
        if key not in self.validation:
            fold_model = clone(model)
            if self.jobs > 1 and "n_jobs" in fold_model.get_params():
                fold_model.set_params(n_jobs=1)
            results = Parallel(n_jobs=self.jobs)(
                delayed(_fit_fold_predict)(fold_model, self.X, self.y, train_idx, val_idx)
                for train_idx, val_idx in self.folds
            )
            predictions, times = zip(*results)
            self.validation[key] = predictions, np.asarray(times)
        return self.validation[key]

    def fit_component(self, name, model, model_dir, reuse_trained):
        key = model_hash(model)
        if key not in self.fitted:
            path = model_dir / model_artifact_filename(name)
            if reuse_trained and path.exists():
                saved = load(path)
                saved_model = saved.named_steps["model"]
                if (type(saved_model) is type(model)
                        and model_hash(saved_model.get_params()) == model_hash(model.get_params())
                        and list(saved.feature_names_in_) == list(self.X.columns)):
                    self.fitted[key] = saved, None
                    return self.fitted[key]
            print(f"Fitting {name} on the full training split...", flush=True)
            pipeline = build_regression_pipeline(self.X, model=clone(model))
            start = perf_counter()
            pipeline.fit(self.X, self.y)
            self.fitted[key] = pipeline, perf_counter() - start
        return self.fitted[key]


def generate_fold_validation_predictions(model_name, parameters, X, y, folds, split_strategy="random"):
    """Generate per-fold validation predictions from the tuned configuration."""
    model = build_tuned_regression_model(model_name, parameters, split_strategy)
    predictions, _ = BlendTraining(X, y, folds).validate(model)
    scores = score_validation_folds(y, folds, predictions)
    return predictions, {metric: scores[metric] for metric in ("MAE", "RMSE", "R2")}


def generate_validation_predictions(model_name, parameters, X, y, folds):
    """Return row-aligned out-of-fold predictions for partitioning CV splits."""
    folds = list(folds)
    predictions, scores = generate_fold_validation_predictions(model_name, parameters, X, y, folds)
    positions = np.concatenate([val_idx for _, val_idx in folds])
    if not np.array_equal(np.sort(positions), np.arange(len(X))):
        raise ValueError("Validation folds must partition the training rows.")
    return np.concatenate(predictions)[np.argsort(positions)], scores


def load_blend_models(names, stage, model_dir, strategy):
    if stage == "baseline":
        models = get_regression_models()
        return {name: models[name] for name in names}, {}
    parameters_path = model_dir / "best_hyperparameters.json"
    parameters = json.loads(parameters_path.read_text(encoding="utf-8")) if parameters_path.exists() else {}
    missing = set(names) - parameters.keys()
    if missing:
        raise ValueError(f"Run regression.tuning to save settings for {', '.join(sorted(missing))} in {model_dir}.")
    return {
        name: build_tuned_regression_model(name, parameters[name], strategy)
        for name in names
    }, {name: parameters[name] for name in names}


def train_blend(training, stage, model_dir, strategy, *, rf_xgboost=True,
                weights=DEFAULT_WEIGHTS, reuse_trained=False):
    names = RF_XGBOOST_MODELS if rf_xgboost else BLEND_MODELS
    models, parameters = load_blend_models(names, stage, model_dir, strategy)
    label = RF_XGBOOST_NAME if rf_xgboost else "Three-model Blend"
    print(f"\n===== {label} {stage.title()} ({strategy} CV) =====", flush=True)
    predictions, fold_times = {}, {}
    for name, model in models.items():
        print(f"Validating {name}...", flush=True)
        predictions[name], fold_times[name] = training.validate(model)

    grid = None
    if rf_xgboost:
        weights = RF_XGBOOST_WEIGHTS
        if stage == "tuned":
            weights, grid = select_rf_xgboost_weights(training.y, training.folds, *predictions.values())
    else:
        weights = normalize_weights(weights)
    blended = [
        np.column_stack(fold_predictions) @ weights
        for fold_predictions in zip(*predictions.values(), strict=True)
    ]
    cv = summarize_scores(score_validation_folds(training.y, training.folds, blended))
    weights_by_name = {name: float(weight) for name, weight in zip(names, weights, strict=True)}
    print(f"Weights {weights_by_name}, CV MAE {cv['MAE']['mean']:.4f} +/- {cv['MAE']['std']:.4f}", flush=True)

    fitted, component_times = [], {}
    for name, model in models.items():
        pipeline, component_times[name] = training.fit_component(name, model, model_dir, reuse_trained)
        fitted.append((name, pipeline))
    reused = [name for name, seconds in component_times.items() if seconds is None]

    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / (RF_XGBOOST_ARTIFACT if rf_xgboost else THREE_MODEL_ARTIFACT)
    dump(FittedPredictionBlend(fitted, tuple(weights_by_name.values())), artifact, compress=3)
    total_fold_time = sum(fold_times.values())
    report = {
        "validation": {
            "method": f"{len(training.folds)}-fold {strategy} cross-validation",
            "data": "training split only",
            "n_splits": len(training.folds),
            "random_state": RANDOM_STATE,
        },
        "weights": weights_by_name,
        "weight_candidates": grid,
        "models": {
            name: summarize_scores({
                **score_validation_folds(training.y, training.folds, predictions[name]),
                "Fit Time (s)": fold_times[name],
            })
            for name in names
        },
        "blend": cv,
        "fit_time_s": None if reused else sum(component_times.values()),
        "component_fit_time_s": component_times,
        "cv_fit_time_s": {"mean": float(total_fold_time.mean()), "std": float(total_fold_time.std())},
        "reused_components": reused,
        "best_hyperparameters": parameters,
    }
    report_path = model_dir / (RF_XGBOOST_REPORT if rf_xgboost else THREE_MODEL_REPORT)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {artifact} and {report_path.name}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", nargs=3, type=float, metavar=("RF", "GB", "XGB"),
        help="Weights for the tuned three-model blend (default: 1 1 2).",
    )
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--stage", choices=("baseline", "tuned", "both"), default="tuned")
    parser.add_argument("--ensemble", choices=("rf-xgboost", "three", "both"), default="both")
    parser.add_argument(
        "--reuse-trained", action="store_true",
        help="Reuse matching standalone artifacts from the same dataset and split for final prediction.",
    )
    args = parser.parse_args()
    three_weights = normalize_weights(args.weights or DEFAULT_WEIGHTS)
    bundle = load_split_bundle(args.split_strategy, args.dataset)
    training = BlendTraining(bundle.X_train, bundle.y_train, bundle.cv_folds)
    stages = ("baseline", "tuned") if args.stage == "both" else (args.stage,)
    ensembles = (True, False) if args.ensemble == "both" else (args.ensemble == "rf-xgboost",)
    for rf_xgboost in ensembles:
        for stage in stages:
            directory = get_model_dir(stage, args.split_strategy, args.dataset)
            train_blend(
                training, stage, directory, args.split_strategy, rf_xgboost=rf_xgboost,
                weights=three_weights if stage == "tuned" else DEFAULT_WEIGHTS,
                reuse_trained=args.reuse_trained,
            )


if __name__ == "__main__":
    main()
