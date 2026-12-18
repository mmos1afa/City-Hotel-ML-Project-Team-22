"""
Fits preprocessing, PCA, and LDA strictly inside each development training fold.
The reserved 20% test set is NOT touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from classification.preprocessing import build_preprocessor
from classification.split import DATA_PATH, load_development
from classification.train_baseline import FIGURES, SCORING, TABLES, to_dense

SEED = 42
MODELS = ["logreg", "random_forest", "hist_gradient_boosting"]
EVAL_SCORING = {**SCORING, "average_precision": "average_precision"}


def make_classifier(model_name: str):
    """Return a fresh, unfitted baseline classifier by name."""
    if model_name == "logreg":
        return LogisticRegression(max_iter=1000)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=SEED)
    raise ValueError(f"Unknown model: {model_name}")


def build_dim_reduction_pipeline(
    model_name: str,
    representation: str,
    selected_features,
    pca_variance: float = 0.95,
) -> Pipeline:
    """Build an unfitted pipeline for original, PCA, or LDA feature representations."""
    steps = [
        (
            "preprocessing",
            build_preprocessor(scale_numeric=True, selected_features=selected_features),
        )
    ]

    if representation == "original":
        if model_name == "hist_gradient_boosting":
            steps.append(("to_dense", FunctionTransformer(to_dense)))
    elif representation == "pca":
        steps.append(("to_dense", FunctionTransformer(to_dense)))
        steps.append(("pca", PCA(n_components=pca_variance, random_state=SEED)))
    elif representation == "lda":
        steps.append(("to_dense", FunctionTransformer(to_dense)))
        steps.append(("lda", LinearDiscriminantAnalysis()))
    else:
        raise ValueError(f"Unknown representation: {representation}")

    steps.append(("classifier", make_classifier(model_name)))
    return Pipeline(steps)


def analyze_pca_variance(
    X_dev: pd.DataFrame,
    first_train_idx: np.ndarray,
    pca_variance: float = 0.95,
) -> pd.DataFrame:
    """Fit full PCA on fold-1 development training rows only and save variance table/plot."""
    X_train = X_dev.iloc[first_train_idx]
    pipe = Pipeline([
        ("preprocessing", build_preprocessor(scale_numeric=True, selected_features=X_dev.columns)),
        ("to_dense", FunctionTransformer(to_dense)),
        ("pca", PCA(random_state=SEED)),
    ])
    pipe.fit(X_train)

    pca: PCA = pipe.named_steps["pca"]
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    table = pd.DataFrame({
        "component": np.arange(1, len(ratios) + 1),
        "explained_variance_ratio": ratios,
        "cumulative_explained_variance": cumulative,
    })
    table.to_csv(TABLES / "pca_explained_variance.csv", index=False)

    k_90 = int(np.searchsorted(cumulative, 0.90) + 1)
    k_target = int(np.searchsorted(cumulative, pca_variance) + 1)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.bar(table["component"], table["explained_variance_ratio"], alpha=0.6, label="Individual")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Individual explained variance ratio")

    ax2 = ax1.twinx()
    ax2.plot(table["component"], table["cumulative_explained_variance"], color="tab:red", marker="o", markersize=3, label="Cumulative")
    ax2.axhline(pca_variance, color="tab:green", linestyle="--", label=f"{pca_variance:.0%} threshold ({k_target} PCs)")
    ax2.axhline(0.90, color="tab:orange", linestyle=":", label=f"90% threshold ({k_90} PCs)")
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.title(f"PCA Explained Variance (Fold 1 Training Split, {len(X_train):,} rows)")
    fig.tight_layout()
    fig.savefig(FIGURES / "pca_explained_variance.png", dpi=150)
    plt.close(fig)

    print(
        f"PCA variance analysis (fold-1 train): {len(ratios)} encoded features -> "
        f"{k_90} PCs for 90%, {k_target} PCs for {pca_variance:.0%} variance."
    )
    return table


def _retained_components(estimator: Pipeline, representation: str) -> int:
    if representation == "pca":
        return int(estimator.named_steps["pca"].n_components_)
    if representation == "lda":
        # Binary target yields 1 linear discriminant component.
        return int(estimator.named_steps["lda"].scalings_.shape[1])
    return int(len(estimator.named_steps["preprocessing"].get_feature_names_out()))


def evaluate_representation(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_name: str,
    representation: str,
    pca_variance: float,
) -> pd.DataFrame:
    """Run 5-fold grouped CV for one (model, representation) pair."""
    pipeline = build_dim_reduction_pipeline(
        model_name=model_name,
        representation=representation,
        selected_features=X_dev.columns,
        pca_variance=pca_variance,
    )
    results = cross_validate(
        pipeline,
        X_dev,
        y_dev,
        cv=folds,
        scoring=EVAL_SCORING,
        return_estimator=True,
        n_jobs=1,
        error_score="raise",
    )

    fold_df = pd.DataFrame({
        "model": model_name,
        "representation": representation,
        "fold": range(1, len(folds) + 1),
        "n_components": [_retained_components(est, representation) for est in results["estimator"]],
        **{metric: results[f"test_{metric}"] for metric in EVAL_SCORING},
        "fit_seconds": results["fit_time"],
        "score_seconds": results["score_time"],
    })
    metric_cols = [*EVAL_SCORING, "fit_seconds", "score_seconds"]
    if not np.isfinite(fold_df[metric_cols].to_numpy()).all():
        raise ValueError(f"Non-finite CV metrics for {model_name} / {representation}")
    return fold_df


def plot_comparison(summary: pd.DataFrame) -> None:
    """Save a grouped bar chart comparing Original, PCA, and LDA on ROC-AUC and F1."""
    reps = ["original", "pca", "lda"]
    models = [m for m in MODELS if m in summary["model"].unique()]
    x = np.arange(len(models))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, metric, title in zip(axes, ["roc_auc_mean", "f1_mean"], ["Mean CV ROC-AUC", "Mean CV F1"]):
        for idx, rep in enumerate(reps):
            vals = [
                summary.loc[(summary["model"] == m) & (summary["representation"] == rep), metric].iloc[0]
                for m in models
            ]
            ax.bar(x + (idx - 1) * width, vals, width, label=rep.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15)
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

    fig.suptitle("Classification Feature Representation Comparison (5-Fold Grouped CV)")
    fig.tight_layout()
    fig.savefig(FIGURES / "dim_reduction_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--pca-variance", type=float, default=0.95)
    args = parser.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    X_dev, y_dev, folds = load_development()
    models = MODELS if args.model == "all" else [args.model]

    print("Dataset:", DATA_PATH.name)
    print(f"Development bookings: {len(X_dev):,} | Features: {X_dev.shape[1]} | Folds: {len(folds)}")
    print("Final test set is NOT evaluated.")

    analyze_pca_variance(X_dev, folds[0][0], pca_variance=args.pca_variance)

    fold_tables = []
    summary_rows = []
    for model_name in models:
        for representation in ["original", "pca", "lda"]:
            print(f"Evaluating {model_name} | {representation}...", flush=True)
            fold_df = evaluate_representation(
                X_dev, y_dev, folds, model_name, representation, args.pca_variance
            )
            fold_tables.append(fold_df)

            metric_cols = [*EVAL_SCORING, "fit_seconds"]
            summary_rows.append({
                "model": model_name,
                "representation": representation,
                "n_components_mean": float(fold_df["n_components"].mean()),
                **fold_df[metric_cols].mean().add_suffix("_mean").to_dict(),
                **fold_df[metric_cols].std(ddof=1).add_suffix("_std").to_dict(),
            })

    all_folds = pd.concat(fold_tables, ignore_index=True)
    all_folds.to_csv(TABLES / "dim_reduction_cv_folds.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLES / "dim_reduction_cv_comparison.csv", index=False)

    if len(models) == len(MODELS):
        plot_comparison(summary)

    display_cols = [
        "model",
        "representation",
        "n_components_mean",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "average_precision_mean",
        "fit_seconds_mean",
    ]
    print("\n===== PCA & LDA COMPARISON (DEVELOPMENT CV) =====")
    print(summary[display_cols].round(4).to_string(index=False))
    print("\nSaved tables and figures under outputs/classification/. Final test set untouched.")


if __name__ == "__main__":
    main()
