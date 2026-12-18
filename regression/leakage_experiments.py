"""Compare split strategies on the shared ADR dataset with fixed models.

Runs the random, group-aware and chronological splits using the same model inputs.

Run from project root:
    python -m regression.leakage_experiments
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump
from sklearn.base import clone
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.blending import BLEND_MODELS, DEFAULT_WEIGHTS, normalize_weights
from regression.models import build_regression_pipeline, get_regression_models
from regression.splitting import SplitBundle
from regression.workflow import ARTIFACT_DIR, DATASET_PATH, OUTPUT_DIR, get_run_dir, load_split_bundle

CV_SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _fit_and_predict_fold(base_model, X_train, y_train, train_idx, val_idx):
    """Fit pipeline on one training fold and return only validation predictions."""
    model = clone(base_model)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    pipeline = build_regression_pipeline(X_train.iloc[train_idx], model=model)
    start_time = time.perf_counter()
    pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
    fit_s = time.perf_counter() - start_time
    preds = pipeline.predict(X_train.iloc[val_idx])
    return preds, fit_s


def evaluate_fixed_models_on_bundle(
    exp_id: str,
    description: str,
    bundle: SplitBundle,
    save_blend_artifact: bool = False,
) -> list[dict]:
    """Compare four baseline models and their fixed tree blend under one split.

    Parameters
    ----------
    exp_id
        Short label for the experiment.
    description
        Readable name for the split being checked.
    bundle
        SplitBundle containing training rows, folds and held-out bookings.
    save_blend_artifact
        If true, also fit and save a voting regressor for this experiment.

    Returns
    -------
    One result record per model and one for the blend. This diagnostic includes holdout
    scores, so keep it separate from hyperparameter selection.
    """
    rows: list[dict] = []
    models = get_regression_models()
    weights = normalize_weights(DEFAULT_WEIGHTS)
    n_jobs = min(len(bundle.cv_folds), os.cpu_count() or 1)

    # Store per-fold validation predictions for the 3 blend models (handles expanding CV too)
    blend_validation_predictions: dict[str, list[np.ndarray]] = {name: [] for name in BLEND_MODELS}
    fitted_blend_estimators: list[tuple[str, object]] = []

    for model_name, model in models.items():
        start_time = time.perf_counter()
        fold_outputs = Parallel(n_jobs=n_jobs)(
            delayed(_fit_and_predict_fold)(
                model,
                bundle.X_train,
                bundle.y_train,
                train_idx,
                val_idx,
            )
            for train_idx, val_idx in bundle.cv_folds
        )
        cv_elapsed = time.perf_counter() - start_time

        mae_list, rmse_list, r2_list = [], [], []
        for (validation_predictions, _), (_, val_idx) in zip(fold_outputs, bundle.cv_folds):
            fold_metrics = compute_metrics(bundle.y_train.iloc[val_idx], validation_predictions)
            mae_list.append(fold_metrics["MAE"])
            rmse_list.append(fold_metrics["RMSE"])
            r2_list.append(fold_metrics["R2"])
            if model_name in BLEND_MODELS:
                blend_validation_predictions[model_name].append(validation_predictions)

        # Fit final model exclusively on bundle.X_train and evaluate once on bundle.X_test
        final_model = clone(model)
        final_pipeline = build_regression_pipeline(bundle.X_train, model=final_model)
        fit_start = time.perf_counter()
        final_pipeline.fit(bundle.X_train, bundle.y_train)
        fit_time = time.perf_counter() - fit_start

        if model_name in BLEND_MODELS:
            fitted_blend_estimators.append(
                (model_name.lower().replace(" ", "_"), final_pipeline)
            )

        test_pred = final_pipeline.predict(bundle.X_test)
        test_metrics = compute_metrics(bundle.y_test, test_pred)

        mae_scores = np.asarray(mae_list)
        rmse_scores = np.asarray(rmse_list)
        r2_scores = np.asarray(r2_list)

        row = {
            "experiment": exp_id,
            "description": description,
            "model": model_name,
            "cv_MAE_mean": float(mae_scores.mean()),
            "cv_MAE_std": float(mae_scores.std()),
            "cv_RMSE_mean": float(rmse_scores.mean()),
            "cv_RMSE_std": float(rmse_scores.std()),
            "cv_R2_mean": float(r2_scores.mean()),
            "cv_R2_std": float(r2_scores.std()),
            "test_MAE": test_metrics["MAE"],
            "test_RMSE": test_metrics["RMSE"],
            "test_R2": test_metrics["R2"],
            "fit_time_s": round(fit_time, 2),
            "cv_wall_time_s": round(cv_elapsed, 2),
        }
        rows.append(row)
        print(
            f"[{exp_id}] {model_name:18s} | "
            f"CV MAE={row['cv_MAE_mean']:.2f}±{row['cv_MAE_std']:.2f}, "
            f"R2={row['cv_R2_mean']:.4f} | "
            f"Test MAE={row['test_MAE']:.2f}, RMSE={row['test_RMSE']:.2f}, R2={row['test_R2']:.4f}"
        )

    # Evaluate fixed 3-model blend strictly using per-fold out-of-fold predictions
    fold_mae, fold_rmse, fold_r2 = [], [], []
    for fold_index, (_, val_idx) in enumerate(bundle.cv_folds):
        prices_by_model = np.column_stack(
            [blend_validation_predictions[name][fold_index] for name in BLEND_MODELS]
        )
        blended_val = prices_by_model @ weights
        fold_metrics = compute_metrics(bundle.y_train.iloc[val_idx], blended_val)
        fold_mae.append(fold_metrics["MAE"])
        fold_rmse.append(fold_metrics["RMSE"])
        fold_r2.append(fold_metrics["R2"])

    # Compute final test blend prediction from already-fitted training-only pipelines
    test_predictions = [pipeline.predict(bundle.X_test) for _, pipeline in fitted_blend_estimators]
    prices_by_model = np.column_stack(test_predictions)
    blended_prices = prices_by_model @ weights
    blend_test_metrics = compute_metrics(bundle.y_test, blended_prices)

    if save_blend_artifact:
        fresh_estimators = [
            (
                name.lower().replace(" ", "_"),
                build_regression_pipeline(
                    bundle.X_train,
                    model=clone(models[name]),
                ),
            )
            for name in BLEND_MODELS
        ]
        voting = VotingRegressor(estimators=fresh_estimators, weights=weights)
        voting.fit(bundle.X_train, bundle.y_train)
        artifact_dir = get_run_dir(ARTIFACT_DIR, bundle.strategy)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        dump(voting, artifact_dir / f"{exp_id.lower()}_voting_regressor.joblib", compress=3)

    blend_row = {
        "experiment": exp_id,
        "description": description,
        "model": "Three-model Blend (Fixed)",
        "cv_MAE_mean": float(np.mean(fold_mae)),
        "cv_MAE_std": float(np.std(fold_mae)),
        "cv_RMSE_mean": float(np.mean(fold_rmse)),
        "cv_RMSE_std": float(np.std(fold_rmse)),
        "cv_R2_mean": float(np.mean(fold_r2)),
        "cv_R2_std": float(np.std(fold_r2)),
        "test_MAE": blend_test_metrics["MAE"],
        "test_RMSE": blend_test_metrics["RMSE"],
        "test_R2": blend_test_metrics["R2"],
        "fit_time_s": np.nan,
        "cv_wall_time_s": np.nan,
    }
    rows.append(blend_row)
    print(
        f"[{exp_id}] {'Three-model Blend':18s} | "
        f"CV MAE={blend_row['cv_MAE_mean']:.2f}±{blend_row['cv_MAE_std']:.2f}, "
        f"R2={blend_row['cv_R2_mean']:.4f} | "
        f"Test MAE={blend_row['test_MAE']:.2f}, RMSE={blend_row['test_RMSE']:.2f}, R2={blend_row['test_R2']:.4f}"
    )
    return rows


def main():
    print(f"Using {DATASET_PATH}")
    experiment_specs = [
        ("E1", "Random split", "random"),
        ("E2", "Group-aware split", "group"),
        ("E3", "Chronological split", "chronological"),
    ]

    all_rows: list[dict] = []
    split_metadata: dict[str, dict] = {}

    for exp_id, description, strategy in experiment_specs:
        print(f"\n================ {exp_id}: {description} ================")
        bundle = load_split_bundle(strategy)
        split_metadata[exp_id] = bundle.metadata
        rows = evaluate_fixed_models_on_bundle(
            exp_id,
            description,
            bundle,
            save_blend_artifact=False,
        )
        all_rows.extend(rows)

    report_dir = OUTPUT_DIR / DATASET_PATH.stem
    report_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(all_rows)
    results_path = report_dir / "leakage_experiments_comparison.csv"
    results_df.to_csv(results_path, index=False)

    metadata_path = report_dir / "leakage_experiments_metadata.json"
    metadata_path.write_text(json.dumps(split_metadata, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved comparison CSV to: {results_path}")
    print(f"Saved split metadata JSON to: {metadata_path}")


if __name__ == "__main__":
    main()
