"""Evaluate three classification baselines using development data only.

Run from project root:
    python -m classification.train_baseline

The reserved 20% test set is NOT used for model selection or evaluation here.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import issparse

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.inspection import permutation_importance

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC

from classification.preprocessing import build_preprocessor
from classification.split import DATA_PATH, load_development

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "classification" / "tables"
FIGURES = ROOT / "outputs" / "classification" / "figures"

# Evaluates both correct classification and detection of cancellations (class 1).
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

# Choose which baseline models to run.
MODELS_TO_RUN = [
    "logreg",
    "random_forest",
    "hist_gradient_boosting",
]

# Which model should we use for feature importance?
IMPORTANCE_MODEL = "random_forest"

def to_dense(X):
    """Convert sparse preprocessing output to dense if necessary."""
    return X.toarray() if issparse(X) else X


def build_model(model_name):
    """Return a fresh, unfitted preprocessing + classifier pipeline."""

    if model_name == "logreg":
        classifier = LogisticRegression(max_iter=1000)

    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
        )

    elif model_name == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            random_state=42
        )

    elif model_name == "svm_rbf":
        classifier = SVC(kernel="rbf", C=1.0, gamma="scale")

    else:
        raise ValueError(f"Unknown model: {model_name}")

    steps = [
        ("preprocessing", build_preprocessor(scale_numeric=True))
    ]

    # Histogram Gradient Boosting requires dense input.
    if model_name == "hist_gradient_boosting":
        steps.append((
            "to_dense",
            FunctionTransformer(to_dense)
        ))

    steps.append(("classifier", classifier))

    return Pipeline(steps)



def evaluate_cv(X_dev, y_dev, model_name, folds):
    """Evaluate the supplied development folds and time fitting and scoring."""
    results = cross_validate(
        build_model(model_name), X_dev, y_dev,
        cv=folds,
        scoring=SCORING,
        n_jobs=1,
        error_score="raise",
    )

    # One row per fold. Keep values as fractions (0 to 1), not percentages.
    return pd.DataFrame({
        "fold": range(1, len(folds) + 1),
        **{name: results[f"test_{name}"] for name in SCORING},
        "fit_seconds": results["fit_time"],
        "score_seconds": results["score_time"],
    })


def run_svm_pilot(X_dev, y_dev, folds):
    """Fit and score only the first saved development fold."""
    train, validation = folds[0]
    print(f"RBF SVM timing pilot, fold 1: {len(train):,} training rows, "
          f"{len(validation):,} validation rows", flush=True)
    # The ROC-AUC scorer uses decision_function for SVC. Label metrics use predict.
    result = evaluate_cv(X_dev, y_dev, "svm_rbf", folds[:1])
    result.insert(0, "model", "svm_rbf")
    result.insert(1, "run_type", "timing_pilot")
    result["training_rows"] = len(train)
    result["validation_rows"] = len(validation)
    if not np.isfinite(result[[*SCORING, "fit_seconds", "score_seconds"]]).all().all():
        raise ValueError("Non-finite SVM timing pilot result")
    result.to_csv(TABLES / "svm_rbf_timing_pilot_fold1.csv", index=False)
    print(result.round(4).to_string(index=False))


def analyze_feature_importance(X_dev, y_dev, model_name, folds):
    """Calculate importance using one development validation fold."""

    # Use the first fold for a preliminary importance experiment.
    train_pos, val_pos = folds[0]

    X_train = X_dev.iloc[train_pos]
    X_val = X_dev.iloc[val_pos]

    y_train = y_dev.iloc[train_pos]
    y_val = y_dev.iloc[val_pos]

    model = build_model(model_name)

    # Fit only on this fold's training data.
    model.fit(X_train, y_train)

    # Randomly shuffle each original feature in validation data.
    importance = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        n_jobs=1,
    )

    table = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False)

    print(f"\n=== {model_name.upper()} FEATURE IMPORTANCE ===")
    print(table.round(4).to_string(index=False))

    table.to_csv(
        TABLES / f"{model_name}_grouped_holdout_permutation_importance.csv",
        index=False,
    )

    # Create a figure for our report.
    plot_table = table.sort_values("importance_mean")

    plt.figure(figsize=(9, 6))
    plt.barh(
        plot_table["feature"],
        plot_table["importance_mean"],
    )
    plt.xlabel("Mean decrease in validation ROC-AUC")
    plt.title(f"Permutation Importance — {model_name}")
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{model_name}_grouped_holdout_permutation_importance.png",
        dpi=150,
    )
    plt.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--importance-only", action="store_true",
                      help="Run only the Random Forest permutation importance experiment.")
    mode.add_argument("--svm-pilot", action="store_true",
                      help="Time the untuned RBF SVM on development fold 1 only.")
    args = parser.parse_args()
    X_dev, y_dev, folds = load_development()

    print("Dataset:", DATA_PATH.name)
    print("Development bookings:", len(X_dev))
    print("Final test set is NOT evaluated.")

    TABLES.mkdir(parents=True, exist_ok=True)
    if args.svm_pilot:
        run_svm_pilot(X_dev, y_dev, folds)
        return
    if args.importance_only:
        FIGURES.mkdir(parents=True, exist_ok=True)
        analyze_feature_importance(X_dev, y_dev, IMPORTANCE_MODEL, folds)
        return

    comparison = []
    for model_name in MODELS_TO_RUN:

        print(f"\n========== {model_name.upper()} ==========")

        fold_table = evaluate_cv(X_dev, y_dev, model_name, folds).drop(columns="score_seconds")
        metrics = fold_table[[*SCORING, "fit_seconds"]]
        if not np.isfinite(metrics.to_numpy()).all():
            raise ValueError(f"Non-finite fold result for {model_name}")
        fold_table.to_csv(TABLES / f"{model_name}_grouped_holdout_folds.csv", index=False)
        comparison.append({
            "model": model_name,
            **metrics.mean().add_suffix("_mean").to_dict(),
            **metrics.std(ddof=1).add_suffix("_std").to_dict(),
        })

    table = pd.DataFrame(comparison)
    table.to_csv(TABLES / "grouped_holdout_baseline_comparison.csv", index=False)
    print(table.round(4).to_string(index=False))

    print("\nAll experiments complete. Final test set untouched.")


if __name__ == "__main__":
    main()
