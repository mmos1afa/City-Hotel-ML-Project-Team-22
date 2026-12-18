"""Tune the final City Hotel booking GMM on chronological development windows."""

from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from clustering.preprocessing import GMM_DATA_PATH, load_gmm_selected_evaluation_profiles
from clustering.experiment_search import (
    FINAL_COVARIANCES,
    GMM_BOOKING_COUNTRY_WEIGHT,
    GMM_FINAL_BOOKING_SEGMENTS_CONFIG,
    _fit_selected_gmm,
    booking_segment_feature_weights,
    gmm_search_spaces,
    prepare_booking_segment_inputs,
    run_gmm_booking_segments,
)


DEVELOPMENT_WINDOWS = (
    ("2016-05-01", "2016-09-01"),
    ("2016-09-01", "2017-01-01"),
    ("2017-01-01", "2017-05-01"),
)
NUMERIC_WEIGHTS = ("lead_time_weight", "total_nights_weight", "total_guests_weight")
BASELINE = {
    name: GMM_FINAL_BOOKING_SEGMENTS_CONFIG[name]
    for name in ("n_components", "covariance_type", "reg_covar")
} | dict.fromkeys(NUMERIC_WEIGHTS, 1.0) | {"country_weight": GMM_BOOKING_COUNTRY_WEIGHT}


def _estimator_settings(params):
    return GMM_FINAL_BOOKING_SEGMENTS_CONFIG | {
        name: params[name] for name in ("n_components", "covariance_type", "reg_covar")
    }


def _development_folds(data_path, *, deduplicate_training=False):
    training, validation, _ = load_gmm_selected_evaluation_profiles(
        data_path, extra_categories=("ReservedRoomType", "Meal")
    )
    available = pd.concat([training, validation], ignore_index=True)
    country = pd.read_csv(data_path, usecols=["Country"])["Country"].astype("string").str.strip()
    dates = available["arrival_date"]
    for start, end in DEVELOPMENT_WINDOWS:
        earlier = available[dates.lt(start)]
        held = available[dates.ge(start) & dates.lt(end)]
        (train_matrix, held_matrix), _ = prepare_booking_segment_inputs(
            earlier, held, country, deduplicate_training=deduplicate_training,
        )
        _, reference = gmm_search_spaces(earlier, held)
        yield start, train_matrix, held_matrix, reference, len(earlier)


def _score_development(params, folds, *, screening):
    settings = _estimator_settings(params)
    if screening:
        settings = settings | {"n_init": 2}
    rows = []
    for start, train, held, reference, training_count in folds:
        weights = booking_segment_feature_weights(
            train.shape[1], [params[name] for name in NUMERIC_WEIGHTS], params["country_weight"]
        )
        model, _ = _fit_selected_gmm(train * weights, settings)
        labels = model.predict(held * weights)
        shares = np.bincount(labels, minlength=model.n_components) / len(labels)
        if screening:
            indices = np.random.default_rng(42).choice(len(held), min(1500, len(held)), replace=False)
            reference, labels = reference[indices], labels[indices]
        distinct_labels = np.unique(labels).size
        silhouette = (
            float(silhouette_score(reference, labels)) if 1 < distinct_labels < len(labels) else np.nan
        )
        rows.append({
            "window_start": start,
            "training_bookings": len(train),
            "training_bookings_before_deduplication": training_count,
            "training_duplicate_input_rows_removed": training_count - len(train),
            "mixed_silhouette": silhouette,
            "smallest_cluster_percentage": 100 * shares.min(),
            "largest_cluster_percentage": 100 * shares.max(),
            "converged": bool(model.converged_),
            "eligible": bool(
                model.converged_ and shares.min() >= 0.05 and shares.max() <= 0.55
                and np.isfinite(silhouette)
            ),
        })
    return rows


def _search_params(trial):
    return {
        "n_components": trial.suggest_int("n_components", 3, 8),
        "covariance_type": trial.suggest_categorical("covariance_type", list(FINAL_COVARIANCES)),
        "reg_covar": trial.suggest_float("reg_covar", 0.015, 0.24, log=True),
        "lead_time_weight": trial.suggest_float("lead_time_weight", 0.72, 1.35),
        "total_nights_weight": trial.suggest_float("total_nights_weight", 0.72, 1.50),
        "total_guests_weight": trial.suggest_float("total_guests_weight", 0.72, 1.40),
        "country_weight": trial.suggest_float("country_weight", 0.25, 1.20),
    }


def run_gmm_optuna(data_path: Path = GMM_DATA_PATH, *, n_trials: int = 48, deduplicate_training=False):
    """Screen with Optuna, check finalists on full windows, then evaluate the winner."""
    if n_trials < 1:
        raise ValueError("The Optuna trial count must be positive.")
    folds = tuple(_development_folds(data_path, deduplicate_training=deduplicate_training))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(BASELINE)
    for reg in (0.08, 0.16, 0.20):
        study.enqueue_trial(BASELINE | {"reg_covar": reg})

    screening_rows = []

    def objective(trial):
        params = _search_params(trial)
        rows = _score_development(params, folds, screening=True)
        screening_rows.extend({"trial": trial.number, **row} for row in rows)
        if not all(row["eligible"] for row in rows):
            raise optuna.TrialPruned("A development window failed the convergence or 5%–55% size rule.")
        return float(np.mean([row["mixed_silhouette"] for row in rows]))

    with threadpool_limits(limits=1):
        study.optimize(objective, n_trials=n_trials)
        completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        leaders = sorted(completed, key=lambda trial: (-trial.value, trial.number))
        finalists = [study.trials[0], *[trial for trial in leaders if trial.number != 0][:5]]
        print(f"Checking {len(finalists)} finalists on all development bookings.", flush=True)
        checked, window_scores = [], []
        for trial in finalists:
            rows = _score_development(trial.params, folds, screening=False)
            window_scores.extend({"trial": trial.number, **row} for row in rows)
            checked.append({
                "trial": trial.number,
                **trial.params,
                "development_mixed_silhouette": float(np.mean([row["mixed_silhouette"] for row in rows])),
                "eligible": all(row["eligible"] for row in rows),
            })
        ranking = pd.DataFrame(checked).sort_values(
            ["eligible", "development_mixed_silhouette", "trial"], ascending=[False, False, True]
        )
        if not ranking.iloc[0]["eligible"]:
            raise RuntimeError("No finalist, including the existing model, met the full-window size and convergence rules.")
        winner = study.trials[int(ranking.iloc[0]["trial"])]
        params = winner.params
        tables = run_gmm_booking_segments(
            data_path,
            settings=_estimator_settings(params),
            numeric_weights=tuple(params[name] for name in NUMERIC_WEIGHTS),
            country_weight=params["country_weight"],
            deduplicate_training=deduplicate_training,
        )
        baseline_metrics = (
            tables["split_metrics"] if winner.number == 0 else
            run_gmm_booking_segments(
                data_path, settings=GMM_FINAL_BOOKING_SEGMENTS_CONFIG,
                deduplicate_training=deduplicate_training,
            )["split_metrics"]
        )

    tables["split_metrics"] = tables["split_metrics"].assign(**{name: params[name] for name in NUMERIC_WEIGHTS})
    comparison = pd.concat([
        baseline_metrics.assign(model="existing"),
        tables["split_metrics"].assign(model="optuna"),
    ], ignore_index=True)
    return tables | {
        "trials": study.trials_dataframe(attrs=("number", "state", "value", "params", "duration"))
        .loc[lambda frame: frame["state"] != "WAITING"],
        "screening_windows": pd.DataFrame(screening_rows),
        "finalists": ranking,
        "finalist_windows": pd.DataFrame(window_scores),
        "comparison": comparison,
    }
