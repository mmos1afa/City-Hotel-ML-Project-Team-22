import argparse
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_validate,
)

from classification.features import (
    FEATURES,
    build_feature_review_data,
)

from classification.split import (
    DATA_PATH,
    load_development,
)

from classification.train_baseline import (
    build_model,
    SCORING,
    TABLES,
)


SEED = 42

MODELS = [
    "logreg",
    "random_forest",
    "hist_gradient_boosting",
]

SELECTED_FEATURES = FEATURES + ["Agent"]

PRIMARY_METRIC = "roc_auc"

TUNING_SCORING = {
    **SCORING,
    "average_precision": "average_precision",
}


# --------------------------------------------------
# 1. Hyperparameter search spaces
# --------------------------------------------------

SEARCH_SPACES = {

    "logreg": {
        "classifier__C": [
            0.001, 0.01, 0.1, 1, 10, 100
        ],
        "classifier__class_weight": [
            None, "balanced"
        ],
    },

    "random_forest": {
        "classifier__n_estimators": [
            100, 200, 300
        ],
        "classifier__max_depth": [
            None, 8, 16, 24
        ],
        "classifier__min_samples_leaf": [
            1, 3, 8, 15
        ],
        "classifier__min_samples_split": [
            2, 5, 10
        ],
        "classifier__max_features": [
            "sqrt", 0.2, 0.5
        ],
        "classifier__class_weight": [
            None, "balanced"
        ],
    },

    "hist_gradient_boosting": {
        "classifier__learning_rate": [
            0.03, 0.05, 0.1, 0.2
        ],
        "classifier__max_iter": [
            100, 200, 300
        ],
        "classifier__max_leaf_nodes": [
            15, 31, 63
        ],
        "classifier__min_samples_leaf": [
            10, 20, 40, 80
        ],
        "classifier__l2_regularization": [
            0, 0.1, 1, 10
        ],
    },
}


# --------------------------------------------------
# 2. Construct a fresh model
# --------------------------------------------------

def make_model(model_name):

    model = build_model(
        model_name,
        selected_features=SELECTED_FEATURES,
    )

    if model_name == "hist_gradient_boosting":
        model.set_params(
            classifier__early_stopping=False
        )

    return model


# --------------------------------------------------
# 3. Evaluate the untuned reference
# --------------------------------------------------

def evaluate_baseline(model_name, X_dev, y_dev, folds):

    model = make_model(model_name)

    scores = cross_validate(
        model,
        X_dev,
        y_dev,
        cv=folds,
        scoring=TUNING_SCORING,
        return_train_score=True,
        n_jobs=1,
        error_score="raise",
    )

    row = {
        "model": model_name,
        "configuration": "baseline",
        "n_features": len(SELECTED_FEATURES),
    }

    for metric in TUNING_SCORING:

        values = scores[f"test_{metric}"]

        row[metric] = values.mean()
        row[f"{metric}_std"] = values.std()

    row["train_roc_auc"] = (
        scores["train_roc_auc"].mean()
    )

    row["fit_seconds"] = (
        scores["fit_time"].mean()
    )

    row["parameters"] = json.dumps(
        model.named_steps["classifier"].get_params(),
        default=str,
    )

    # Save individual fold results.
    fold_table = pd.DataFrame({
        "fold": range(1, len(folds) + 1),

        **{
            metric: scores[f"test_{metric}"]
            for metric in TUNING_SCORING
        },

        "train_roc_auc": scores["train_roc_auc"],
        "fit_seconds": scores["fit_time"],
    })

    fold_table.to_csv(
        TABLES / f"{model_name}_tuning_baseline_folds.csv",
        index=False,
    )

    return row


# --------------------------------------------------
# 4. Create the appropriate search
# --------------------------------------------------

def build_search(model_name, folds):

    model = make_model(model_name)

    common = {
        "estimator": model,
        "scoring": TUNING_SCORING,
        "cv": folds,
        "refit": False,
        "return_train_score": True,
        "n_jobs": 1,
        "verbose": 2,
        "error_score": "raise",
    }

    if model_name == "logreg":

        return GridSearchCV(
            param_grid=SEARCH_SPACES[model_name],
            **common,
        )

    return RandomizedSearchCV(
        param_distributions=SEARCH_SPACES[model_name],
        n_iter=20,
        random_state=SEED,
        **common,
    )


# --------------------------------------------------
# 5. Tune the model and select the best configuration
# --------------------------------------------------

def tune_model(model_name, X_dev, y_dev, folds):

    search = build_search(model_name, folds)

    search.fit(X_dev, y_dev)

    results = search.cv_results_

    auc_values = results[
        f"mean_test_{PRIMARY_METRIC}"
    ]

    if not np.isfinite(auc_values).all():
        raise ValueError(
            f"Invalid tuning results for {model_name}"
        )

    best_index = int(np.argmax(auc_values))

    best_params = results["params"][best_index]

    print("\nBest hyperparameters:")
    print(json.dumps(best_params, indent=4))

    print(
        f"Best mean ROC-AUC: "
        f"{auc_values[best_index]:.6f}"
    )

    # Save all searched configurations.
    search_table = pd.DataFrame(results)

    search_table.to_csv(
        TABLES / f"{model_name}_search_results.csv",
        index=False,
    )

    # Save the selected hyperparameters.
    best_model = make_model(model_name)
    best_model.set_params(**best_params)

    configuration = {
        "model": model_name,
        "features": SELECTED_FEATURES,
        "optimization_metric": PRIMARY_METRIC,
        "best_cv_score": float(auc_values[best_index]),
        "best_params": best_params,
        "classifier_params": (
            best_model.named_steps["classifier"]
            .get_params()
        ),
    }

    with open(
        TABLES / f"{model_name}_best_params.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
            default=str,
        )

    # Create a summary of the best configuration.
    row = {
        "model": model_name,
        "configuration": "tuned",
        "n_features": len(SELECTED_FEATURES),
    }

    for metric in TUNING_SCORING:

        row[metric] = results[
            f"mean_test_{metric}"
        ][best_index]

        row[f"{metric}_std"] = results[
            f"std_test_{metric}"
        ][best_index]

    row["train_roc_auc"] = results[
        "mean_train_roc_auc"
    ][best_index]

    row["fit_seconds"] = results[
        "mean_fit_time"
    ][best_index]

    row["parameters"] = json.dumps(
        configuration["classifier_params"],
        default=str,
    )

    # Save validation results of the winning trial.
    fold_rows = []

    for i in range(len(folds)):

        fold_row = {
            "fold": i + 1,

            **{
                metric: results[
                    f"split{i}_test_{metric}"
                ][best_index]

                for metric in TUNING_SCORING
            },

            "train_roc_auc": results[
                f"split{i}_train_roc_auc"
            ][best_index],
        }

        fold_rows.append(fold_row)

    pd.DataFrame(fold_rows).to_csv(
        TABLES / f"{model_name}_tuned_folds.csv",
        index=False,
    )

    return row


# --------------------------------------------------
# 6. Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["all"] + MODELS,
        default="all",
    )

    args = parser.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)

    # Load our verified development rows and folds.
    X_dev, y_dev, folds = load_development()

    source = pd.read_csv(
        DATA_PATH,
        skipinitialspace=True,
    )

    candidates = build_feature_review_data(
        X_dev,
        source,
    )

    X_dev = candidates[SELECTED_FEATURES].copy()

    models = (
        MODELS
        if args.model == "all"
        else [args.model]
    )

    print("Development records:", len(X_dev))
    print("Selected features:", SELECTED_FEATURES)
    print("Number of folds:", len(folds))
    print("Optimization metric:", PRIMARY_METRIC)
    print("Final test set is NOT evaluated.")

    comparison = []

    for model_name in models:

        print(f"\n===== {model_name.upper()} =====")

        print("\nEvaluating baseline...")

        baseline = evaluate_baseline(
            model_name,
            X_dev,
            y_dev,
            folds,
        )

        print("\nTuning model...")

        tuned = tune_model(
            model_name,
            X_dev,
            y_dev,
            folds,
        )

        baseline["auc_change"] = 0.0

        tuned["auc_change"] = (
            tuned["roc_auc"] - baseline["roc_auc"]
        )

        comparison.extend([baseline, tuned])

        table = pd.DataFrame(comparison)

        # Difference between training and validation.
        table["overfitting_gap"] = (
            table["train_roc_auc"] - table["roc_auc"]
        )

        # Save after each completed model.
        output_name = (
            "tuning_comparison.csv"
            if args.model == "all"
            else f"{model_name}_tuning_comparison.csv"
        )

        table.to_csv(
            TABLES / output_name,
            index=False,
        )

    display_columns = [
        "model",
        "configuration",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "auc_change",
        "overfitting_gap",
        "fit_seconds",
    ]

    print("\n===== FINAL TUNING COMPARISON =====")

    print(
        table[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nFinal test set untouched.")


if __name__ == "__main__":
    main()
