"""Compare Linear Regression and XGBoost with and without principal component analysis."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_validate

from regression.models import build_regression_pipeline, get_regression_models
from regression.workflow import (
    ARTIFACT_DIR, DATASET_PATH, REGRESSION_DIR, get_model_artifact_path, load_split_bundle
)

VARIANCE = 0.95
MODELS = ["Linear Regression", "XGBoost"]
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
REPORT_DIR = REGRESSION_DIR.parent / "reports" / "regression"


def report_variance(X):
    preprocessor = build_regression_pipeline(X).named_steps["preprocessor"]
    prepared = preprocessor.fit_transform(X)
    pca = PCA(svd_solver="full").fit(prepared)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    needed = int(np.searchsorted(cumulative, VARIANCE) + 1)

    pd.DataFrame({
        "component": np.arange(1, len(cumulative) + 1),
        "explained_variance": pca.explained_variance_ratio_,
        "cumulative_variance": cumulative,
    }).to_csv(REPORT_DIR / "pca_explained_variance.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative)
    plt.axhline(VARIANCE, color="red", linestyle="--", label="95% variance")
    plt.axvline(needed, color="gray", linestyle="--", label=f"{needed} components")
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "pca_explained_variance.png", dpi=150)
    plt.close()
    print(f"Columns before PCA: {prepared.shape[1]}")
    print(f"Components for 95% variance: {needed}")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "pca").mkdir(parents=True, exist_ok=True)
    X, y, folds = load_split_bundle("random", training_only=True)
    report_variance(X)
    results = []

    for name in MODELS:
        for use_pca in (False, True):
            model = get_regression_models()[name]
            pipeline = build_regression_pipeline(X, model)
            if use_pca:
                pipeline.steps.insert(
                    1, ("pca", PCA(n_components=VARIANCE, svd_solver="full"))
                )

            cv = cross_validate(
                pipeline, X, y, cv=folds, scoring=SCORING, return_estimator=True
            )
            row = {
                "model": name,
                "representation": "PCA" if use_pca else "original",
                "data_version": DATASET_PATH.stem,
                "preprocessing": (
                    "numeric: median + StandardScaler; "
                    "categorical: most frequent + OneHotEncoder"
                    + ("; PCA 95% variance" if use_pca else "")
                ),
                "features": ", ".join(X.columns),
                "hyperparameters": json.dumps(model.get_params(), default=str),
                "components_per_fold": str(
                    [int(p.named_steps["pca"].n_components_) for p in cv["estimator"]]
                ) if use_pca else "",
                "fit_time_mean_s": cv["fit_time"].mean(),
                "fit_time_std_s": cv["fit_time"].std(),
            }
            for metric in SCORING:
                scores = cv[f"test_{metric}"]
                if metric != "R2":
                    scores = -scores
                row[f"cv_{metric}_mean"] = scores.mean()
                row[f"cv_{metric}_std"] = scores.std()
            results.append(row)
            print(f"{name} | {row['representation']}: "
                  f"MAE={row['cv_MAE_mean']:.2f}, RMSE={row['cv_RMSE_mean']:.2f}, "
                  f"R2={row['cv_R2_mean']:.4f}")

            if use_pca:
                pipeline.fit(X, y)
                dump(pipeline, get_model_artifact_path("pca", name))

    pd.DataFrame(results).to_csv(REPORT_DIR / "pca_comparison.csv", index=False)
    print(f"Saved reports to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
