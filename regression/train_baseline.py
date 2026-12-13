import sys
from pathlib import Path
from joblib import dump
import json
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from sklearn.model_selection import (
    KFold,
    cross_validate,
)

from models import build_regression_pipeline, get_baseline_regression_models
from workflow import get_model_artifact_path, load_training_data
RESULTS_PATH = (
    CURRENT_DIR.parent / "reports" / "regression" / "baseline_cv_results.csv"
)
# Rows with this label are replaced on rerun; change it for a new dataset version.
DATA_VERSION = (
    "5 features removed (TotalNights, TotalGuests, IsFamilyBooking, "
    "ArrivalDateWeekNumber, DistributionChannel) + DayofBooking"
)

cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def main():
    X_train, y_train = load_training_data()
    models = get_baseline_regression_models()
    results = []
    for model_name, model in models.items():
        pipeline = build_regression_pipeline(
            X_train,
            model=model,
        )
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            scoring=scoring,
        )

        print(f"\n===== {model_name} (Baseline 5-Fold CV) =====")
        fold_scores = {}
        for metric in ("MAE", "RMSE", "R2"):
            scores = cv_results[f"test_{metric}"]
            if metric in ("MAE", "RMSE"):
                scores = -scores
            fold_scores[metric] = scores

        for fold_index in range(cross_validation.n_splits):
            print(
                f"Fold {fold_index + 1}: "
                f"MAE={fold_scores['MAE'][fold_index]:.2f}, "
                f"RMSE={fold_scores['RMSE'][fold_index]:.2f}, "
                f"R2={fold_scores['R2'][fold_index]:.4f}"
            )

        print("CV summary:")
        for metric, scores in fold_scores.items():
            digits = 4 if metric == "R2" else 2
            print(
                f"{metric}: {scores.mean():.{digits}f} "
                f"± {scores.std():.{digits}f}"
            )
        fit_times = cv_results["fit_time"]
        print(f"Fit time per fold: {fit_times.mean():.2f} s")

        row = {
            "model": model_name,
            "stage": "baseline",
            "data_version": "after duplicate fix + DaysSinceDay0 - Country",
            "preprocessing": (
                "numeric: median + StandardScaler; "
                "categorical: most frequent + OneHotEncoder"
            ),
            "features": ", ".join(X_train.columns),
            "hyperparameters": json.dumps(model.get_params(), default=str),
            "fit_time_mean_s": fit_times.mean(),
            "fit_time_std_s": fit_times.std(),
        }
        for metric, scores in fold_scores.items():
            row[f"cv_{metric}_mean"] = scores.mean()
            row[f"cv_{metric}_std"] = scores.std()
        results.append(row)
        pipeline.fit(X_train, y_train)
        artifact_path = get_model_artifact_path("baseline", model_name)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        dump(pipeline, artifact_path)
        print(f"Saved baseline model to: {artifact_path}")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    current_results = pd.DataFrame(results)
    if RESULTS_PATH.exists():
        previous_results = pd.read_csv(RESULTS_PATH)
        previous_results = previous_results[
            previous_results["data_version"] != "after duplicate fix + DaysSinceDay0 - Country"
        ]
        current_results = pd.concat(
            [previous_results, current_results],
            ignore_index=True,
        )
    current_results.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved CV results to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()
