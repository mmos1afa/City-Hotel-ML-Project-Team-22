"""Metrics and the 5-fold cross-validation loop shared by every step."""

from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    errors = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Mean Error": float(errors.mean()),
        "Underprediction Rate": float((errors < 0).mean()),
    }


def make_test_results_table(actual, predictions):
    """One row per model with only MAE, RMSE and R2. predictions maps name -> array."""
    rows = []
    for model_name, predicted in predictions.items():
        scores = compute_metrics(actual, predicted)
        rows.append({"Model": model_name, "MAE": scores["MAE"], "RMSE": scores["RMSE"], "R2": scores["R2"]})
    return pd.DataFrame(rows)


def score_folds(y, folds, predictions):
    """One array of scores per metric, with one entry per validation fold."""
    y = np.asarray(y)
    scores = [
        compute_metrics(y[validation], prediction)
        for (_, validation), prediction in zip(folds, predictions, strict=True)
    ]
    return {name: np.array([fold[name] for fold in scores]) for name in scores[0]}


def summarize_scores(fold_scores):
    return {
        name: {"mean": float(scores.mean()), "std": float(scores.std())}
        for name, scores in fold_scores.items()
    }


def _fit_fold(estimator, X, y, train, validation):
    estimator = clone(estimator)
    start = perf_counter()
    estimator.fit(X.iloc[train], y.iloc[train])
    fit_time = perf_counter() - start
    return estimator.predict(X.iloc[validation]), fit_time


def cross_validate_folds(estimator, X, y, folds, jobs=None):
    """Fit a fresh copy on each training fold and predict its validation fold.

    Preprocessing is inside the estimator, so it only sees the training fold.
    Multi-threaded models (those with an ``n_jobs`` setting) train the folds one
    at a time; single-threaded ones (Gradient Boosting, MLP) train them in
    parallel. Returns (predictions per fold, fit time per fold).
    """
    if jobs is None:
        multithreaded = any(
            name.endswith("n_jobs") and value not in (None, 1)
            for name, value in estimator.get_params().items()
        )
        jobs = 1 if multithreaded else len(folds)
    results = Parallel(n_jobs=jobs)(
        delayed(_fit_fold)(estimator, X, y, train, validation)
        for train, validation in folds
    )
    predictions, times = zip(*results)
    return list(predictions), np.asarray(times)


def format_scores(name, summary):
    """One printable line of cross-validation results."""
    return (
        f"{name:20} MAE {summary['MAE']['mean']:8.4f} +/- {summary['MAE']['std']:.4f}   "
        f"RMSE {summary['RMSE']['mean']:8.4f}   R2 {summary['R2']['mean']:.4f}"
    )
