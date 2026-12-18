import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
)

from classification.features import ALL_CANDIDATE_FEATURES

from classification.split import load_partitions, get_feature_groups

from classification.train_baseline import (
    TABLES,
    build_model,
)

from classification.tune import (
    MODELS,
    DECISION_THRESHOLD,
    evaluate_threshold,
    SELECTED_CONFIG_PATH,
    load_selected_config,
)


# Preserve the original three-model evaluation and artifacts.
OUTPUT_DIR = TABLES.parent / "final_evaluation_extended"

OVERFITTING_WARNING_THRESHOLD = 0.01

DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Histogram Gradient Boosting",
    "mlp": "Small MLP",
    "svm_rbf": "RBF SVM (calibrated)",
    "catboost": "CatBoost",
}


# --------------------------------------------------
# 1. Load the verified development and test sets
# --------------------------------------------------

def load_final_partitions():
    from importlib.metadata import version
    X_dev, y_dev, X_test, y_test, fingerprints = load_partitions()
    metadata = {
        **fingerprints,
        "development_rows": len(X_dev),
        "test_rows": len(X_test),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "catboost_version": version("catboost"),
        "decision_threshold": DECISION_THRESHOLD,
        "overfitting_warning_threshold": OVERFITTING_WARNING_THRESHOLD,
    }
    return X_dev, y_dev, X_test, y_test, metadata


# --------------------------------------------------
# 2. Verify frozen model configurations
# --------------------------------------------------

def validate_configs(configs, X_dev, X_test):

    if set(configs) != set(MODELS):
        raise ValueError("Unexpected model configurations")

    allowed_features = set(ALL_CANDIDATE_FEATURES)

    overlap = {}
    for model_name, config in configs.items():

        features = config["features"]
        threshold = config["threshold"]

        if config["model"] != model_name:
            raise ValueError("Model name mismatch")

        if not features:
            raise ValueError("Empty feature list")

        if not set(features).issubset(allowed_features):
            raise ValueError("Feature allowlist violation")

        if len(features) != len(set(features)):
            raise ValueError("Duplicate feature names")

        if threshold != DECISION_THRESHOLD:
            raise ValueError("Classification threshold must be 0.50")

        selected = load_selected_config(model_name)
        if any(config[key] != selected[key] for key in
               ("features", "encoding", "threshold", "selection_method",
                "ranking_parameters", "nested_cv")):
            raise ValueError(f"Selected configuration changed since tuning: {model_name}")

        # Verify exact raw predictor-pattern separation
        # using each model's final selected features.

        combined = pd.concat([
            X_dev[features],
            X_test[features],
        ])

        groups = get_feature_groups(combined)

        dev_groups = groups[:len(X_dev)]
        test_groups = groups[len(X_dev):]

        matches = int(np.isin(test_groups, dev_groups).sum())
        overlap[model_name] = {
            "matching_test_rows": matches,
            "fraction": matches / len(X_test),
        }
        if matches:
            print(f"NOTE: {model_name}: {matches:,}/{len(X_test):,} test rows share a reduced "
                  "predictor pattern with development. All-candidate patterns remain disjoint.")
        else:
            print(f"PASS: {model_name} configuration and selected-pattern separation")

    return overlap


# --------------------------------------------------
# 3. Train and evaluate one frozen classifier
# --------------------------------------------------

def evaluate_model(
    model_name,
    config,
    dev_candidates,
    y_dev,
    test_candidates,
    y_test,
    output_dir=OUTPUT_DIR,
):

    features = config["features"]
    threshold = config["threshold"]

    X_dev = dev_candidates[features]
    X_test = test_candidates[features]

    model = build_model(
        model_name=model_name,
        selected_features=features,
        encoding=config["encoding"],
        params=config["best_params"],
        early_stopping=False,
    )

    # Fit on development data only.

    start = time.perf_counter()

    model.fit(X_dev, y_dev)

    fit_seconds = time.perf_counter() - start

    # Obtain final test probabilities.

    positive_index = np.flatnonzero(
        model.classes_ == 1
    ).item()

    # Evaluate training performance for generalization analysis.

    train_probabilities = model.predict_proba(
        X_dev
    )[:, positive_index]

    train_auc = roc_auc_score(
        y_dev,
        train_probabilities,
    )

    start = time.perf_counter()

    probabilities = model.predict_proba(
        X_test
    )[:, positive_index]

    predict_seconds = time.perf_counter() - start

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid test probabilities")

    auc = roc_auc_score(
        y_test,
        probabilities,
    )

    generalization_gap = train_auc - auc

    overfitting_warning = (
        generalization_gap > OVERFITTING_WARNING_THRESHOLD
    )

    print(f"Training ROC-AUC: {train_auc:.6f}")
    print(f"Testing ROC-AUC:  {auc:.6f}")

    print(
        f"Generalization gap: "
        f"{generalization_gap * 100:.2f} percentage points"
    )

    if overfitting_warning:
        print("WARNING: Final train–test generalization gap exceeds 1 percentage point.")
    else:
        print("PASS: Generalization gap within warning threshold.")

    ap = average_precision_score(
        y_test,
        probabilities,
    )

    # Evaluate the single, instructor-required threshold.
    metrics = evaluate_threshold(y_test, probabilities, threshold)
    rows = [{
        "model": model_name,
        "configuration": "selected_features",
        "encoding": config["encoding"],
        "n_features": len(features),
        **metrics,
        "roc_auc": auc,
        "average_precision": ap,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "cv_mean_train_roc_auc": config["cv_mean_train_roc_auc"],
        "cv_mean_validation_roc_auc": config["cv_mean_validation_roc_auc"],
        "cv_overfitting_gap": config["cv_overfitting_gap"],
        "cv_overfitting_warning": config["cv_overfitting_warning"],
        "final_train_roc_auc": train_auc,
        "final_test_roc_auc": auc,
        "final_generalization_gap": generalization_gap,
        "final_gap_warning": overfitting_warning,
        # Retain the existing CSV column for downstream readers.
        "train_roc_auc": train_auc,
    }]
    print(f"CV overfitting gap (train–validation): {config['cv_overfitting_gap'] * 100:.2f} percentage points")

    # Save the complete fitted pipeline and its
    # inference configuration.

    artifact = {
        "model_name": model_name,
        "pipeline": model,
        "features": features,
        "encoding": config["encoding"],
        "threshold": threshold,
        "best_params": config["best_params"],
        "positive_class": 1,
        "sklearn_version": sklearn.__version__,
    }

    if model_name == "catboost":
        from importlib.metadata import version
        artifact["catboost_version"] = version("catboost")

    joblib.dump(
        artifact,
        output_dir / "models"
        / f"{model_name}.joblib",
        compress=3,
    )

    # Save the fixed-threshold confusion matrix.

    predictions = (
        probabilities >= threshold
    ).astype(int)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=[
            "Not canceled",
            "Canceled",
        ],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )

    ax.set_title(
        f"{DISPLAY_NAMES[model_name]}\n"
        f"Final test — threshold={threshold:.2f}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "figures"
        / f"{model_name}_confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)

    return rows, probabilities


# --------------------------------------------------
# 4. Generate ROC and precision-recall curves
# --------------------------------------------------

def save_evaluation_curves(y_test, predictions, output_dir=OUTPUT_DIR):

    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, probabilities in predictions.items():

        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            name=DISPLAY_NAMES[model_name],
            ax=ax,
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random classifier",
    )

    ax.set_title("ROC Curves — Final Test Set")
    ax.legend(loc="lower right")

    fig.tight_layout()

    fig.savefig(
        output_dir / "figures" / "roc_curves.png",
        dpi=200,
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, probabilities in predictions.items():

        PrecisionRecallDisplay.from_predictions(
            y_test,
            probabilities,
            name=DISPLAY_NAMES[model_name],
            ax=ax,
        )

    ax.axhline(
        y_test.mean(),
        linestyle="--",
        color="gray",
        label="Positive-class prevalence",
    )

    ax.set_title(
        "Precision-Recall Curves — Final Test Set"
    )

    ax.legend(loc="lower left")

    fig.tight_layout()

    fig.savefig(
        output_dir / "figures"
        / "precision_recall_curves.png",
        dpi=200,
    )

    plt.close(fig)


# --------------------------------------------------
# 5. Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-reused-holdout", action="store_true",
                        help="Acknowledge the original test set has already been evaluated.")
    args = parser.parse_args()
    if not args.allow_reused_holdout:
        parser.error("The test set was used for the earlier models. "
                     "Use --allow-reused-holdout only after freezing all new model decisions.")

    output_dir = OUTPUT_DIR
    config_path = SELECTED_CONFIG_PATH

    # Protect existing final evaluation results.

    if output_dir.exists():

        raise FileExistsError(
            "Final evaluation directory already exists. "
            "Do not overwrite the final test results."
        )

    with open(
        config_path,
        encoding="utf-8",
    ) as file:

        configs = json.load(file)

    (
        X_dev,
        y_dev,
        X_test,
        y_test,
        metadata,
    ) = load_final_partitions()

    if set(configs) != set(MODELS):
        raise ValueError("Complete tuning for all configured models first.")
    for name, config in configs.items():
        for key in ("dataset_sha256", "manifest_sha256"):
            if config.get(key) != metadata[key]:
                raise ValueError(f"Data or split changed since tuning: {name}")
    preferred_model = max(MODELS, key=lambda name: configs[name]["cv_mean_validation_roc_auc"])
    metadata.update({
        "preferred_model": preferred_model,
        "preferred_model_basis": "highest development mean validation ROC-AUC, before test prediction",
        "test_reused": True,
        "test_limitation": "Previously evaluated holdout; comparative evaluation, not a fresh independent test.",
        "cv_limitation": "Feature lists selected on development; model-specific tuning CV is selection-dependent.",
        "cv_grouping": "model-selected predictors",
        "holdout_grouping_check": "all candidate predictors",
        "cv_overfitting_gap_definition": "mean fold training ROC-AUC minus mean fold validation ROC-AUC",
        "final_generalization_gap_definition": "full development training ROC-AUC minus holdout test ROC-AUC",
    })

    overlap = validate_configs(configs, X_dev, X_test)
    metadata["selected_predictor_pattern_overlap"] = overlap

    print("\nDevelopment records:", len(y_dev))
    print("Reserved test records:", len(y_test))
    print("Preferred model:", preferred_model)

    (output_dir / "models").mkdir(
        parents=True,
        exist_ok=False,
    )

    (output_dir / "figures").mkdir(
        exist_ok=False,
    )

    # Preserve the exact configurations used.

    with open(
        output_dir / "frozen_configs.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(configs, file, indent=4)

    with open(
        output_dir / "evaluation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    all_rows = []
    all_predictions = {}

    for model_name in MODELS:

        print(
            f"\n=== FINAL EVALUATION: "
            f"{model_name.upper()} ===",
            flush=True,
        )

        rows, probabilities = evaluate_model(
            model_name,
            configs[model_name],
            X_dev,
            y_dev,
            X_test,
            y_test,
            output_dir=output_dir,
        )

        all_rows.extend(rows)
        all_predictions[model_name] = probabilities

    results = pd.DataFrame(all_rows)

    results.to_csv(
        output_dir / "final_test_comparison.csv",
        index=False,
    )

    save_evaluation_curves(
        y_test,
        all_predictions,
        output_dir=output_dir,
    )

    columns = [
        "model", "threshold", "n_features", "accuracy", "precision", "recall", "f1",
        "cv_mean_train_roc_auc", "cv_mean_validation_roc_auc", "cv_overfitting_gap",
        "cv_overfitting_warning", "final_train_roc_auc", "final_test_roc_auc",
        "final_generalization_gap", "final_gap_warning", "average_precision",
    ]

    print("\n=== FINAL TEST COMPARISON ===")

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nResults saved to:", output_dir)

    print(
        "Final evaluation complete. "
        "No test-based optimization performed."
    )


if __name__ == "__main__":
    main()
