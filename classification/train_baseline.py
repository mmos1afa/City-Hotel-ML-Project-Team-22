"""Build classifiers and optionally evaluate their untuned development baselines."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from scipy.sparse import issparse

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from classification.preprocessing import build_preprocessor
from classification.split import (
    get_feature_groups, make_grouped_folds, fold_fingerprint,
)

from classification.features import (
    ALL_CANDIDATE_FEATURES, CATEGORICAL_FEATURES, EXTRA_CATEGORICAL_FEATURES,
)


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "classification" / "tables"
FIGURES = ROOT / "outputs" / "classification" / "figures"

MODEL_ENCODINGS = {
    "logreg": "onehot",
    "random_forest": "onehot",
    "hist_gradient_boosting": "native",
    "mlp": "onehot",
    "svm_rbf": "onehot",
    "catboost": "categorical",
}
MODELS_TO_RUN = [
    name for name in MODEL_ENCODINGS
    if name != "svm_rbf"
]
SVM_CALIBRATION_FOLDS = 3


def to_dense(X):
    """Convert sparse preprocessing output to dense if necessary."""
    return X.toarray() if issparse(X) else X



class GroupedCalibratedSVC(ClassifierMixin, BaseEstimator):
    """RBF SVC with sigmoid calibration and fold-local preprocessing.

    Each calibration fit sees only a subset of the current outer training fold.
    Use a supported calibration wrapper instead of deprecated SVC(probability=True).
    """
    def __init__(self, C=1.0, gamma="scale", class_weight=None):
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight

    def fit(self, X, y):
        features = list(X.columns)
        self.calibration_folds_ = make_grouped_folds(
            X, y, features, n_splits=SVM_CALIBRATION_FOLDS, seed=42,
        )
        estimator = Pipeline([
            ("preprocessing", build_preprocessor(selected_features=features)),
            ("classifier", SVC(kernel="rbf", C=self.C, gamma=self.gamma,
                               class_weight=self.class_weight, cache_size=512, random_state=42)),
        ])
        self.calibrated_ = CalibratedClassifierCV(
            estimator=estimator, method="sigmoid", cv=self.calibration_folds_,
            ensemble=True, n_jobs=1,
        )
        self.calibrated_.fit(X, y)
        self.classes_ = self.calibrated_.classes_
        self.feature_names_in_ = np.asarray(features, dtype=object)
        self.n_features_in_ = len(features)
        return self

    def predict_proba(self, X):
        return self.calibrated_.predict_proba(X)

    def predict(self, X):
        return self.calibrated_.predict(X)


def build_model(
    model_name,
    selected_features=None,
    *,
    encoding=None,
    params=None,
    early_stopping=None,
):
    """Construct a fresh preprocessing and classifier pipeline."""

    if model_name not in MODEL_ENCODINGS:
        raise ValueError(f"Unknown model: {model_name}")
    encoding = MODEL_ENCODINGS[model_name] if encoding is None else encoding
    if encoding != MODEL_ENCODINGS[model_name]:
        raise ValueError(f"Incorrect encoding for {model_name}: {encoding}")

    if model_name == "svm_rbf":
        # Preprocessing belongs inside the calibration wrapper, not before it.
        model = Pipeline([("classifier", GroupedCalibratedSVC())])
        return model.set_params(**params) if params else model

    if model_name == "logreg":

        classifier = LogisticRegression(
            max_iter=1000
        )

    elif model_name == "random_forest":

        classifier = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
        )

    elif model_name == "hist_gradient_boosting":

        classifier = HistGradientBoostingClassifier(
            random_state=42
        )

    elif model_name == "mlp":
        classifier = MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            random_state=42, early_stopping=True,
        )

    elif model_name == "catboost":
        from catboost import CatBoostClassifier

        features = ALL_CANDIDATE_FEATURES if selected_features is None else selected_features
        categorical = [f for f in features if f in CATEGORICAL_FEATURES + EXTRA_CATEGORICAL_FEATURES]
        classifier = CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05,
            loss_function="Logloss", eval_metric="AUC", random_seed=42,
            verbose=False, allow_writing_files=False, cat_features=categorical,
            thread_count=4,
        )

    preprocessor = build_preprocessor(
        scale_numeric=True,
        selected_features=selected_features,
        encoding=encoding,
    )

    steps = [
        ("preprocessing", preprocessor)
    ]

    # Preserve the existing dense-conversion step.
    if model_name == "hist_gradient_boosting":

        steps.append((
            "to_dense",
            FunctionTransformer(to_dense)
        ))

    steps.append((
        "classifier",
        classifier,
    ))

    model = Pipeline(steps)

    # Apply selected classifier hyperparameters.
    if params is not None:

        model.set_params(**params)

    if model_name == "hist_gradient_boosting":

        # Use the explicitly requested early-stopping setting.
        if early_stopping is not None:

            model.set_params(
                classifier__early_stopping=early_stopping,
                classifier__categorical_features=None,
            )

        if encoding == "native":

            columns = {
                name: cols
                for name, _, cols
                in preprocessor.transformers
            }

            n_numeric = len(columns["numeric"])
            n_categorical = len(columns["categorical"])

            categorical_indices = list(range(
                n_numeric,
                n_numeric + n_categorical,
            ))

            model.set_params(
                classifier__categorical_features=(
                    categorical_indices
                ),
                classifier__early_stopping=False,
            )

    return model


DECISION_THRESHOLD = 0.5

def evaluate_threshold(y_true, probabilities, threshold=DECISION_THRESHOLD):
    if threshold != DECISION_THRESHOLD:
        raise ValueError("Classification threshold must be 0.50")
    predictions = (
        probabilities >= threshold
    ).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
GAP_WARNING = 0.01


def selected_cv(model_name, config, X, y, folds, params, *, measure_fit_time=False):
    """Fit a fresh pipeline in each model-specific grouped development fold."""
    rows = []
    features = config["features"]
    X = X[features]
    groups = get_feature_groups(X)
    for number, (train, val) in enumerate(folds, 1):
        if np.intersect1d(groups[train], groups[val]).size:
            raise ValueError("Selected predictor-pattern overlap in model-specific fold")
        model = build_model(
            model_name, selected_features=features,
            encoding=config["encoding"], params=params, early_stopping=False,
        )
        start = perf_counter() if measure_fit_time else None
        model.fit(X.iloc[train], y.iloc[train])
        fit_seconds = perf_counter() - start if measure_fit_time else None
        positive = np.flatnonzero(model.classes_ == 1).item()
        train_prob = model.predict_proba(X.iloc[train])[:, positive]
        val_prob = model.predict_proba(X.iloc[val])[:, positive]
        train_auc = roc_auc_score(y.iloc[train], train_prob)
        validation_auc = roc_auc_score(y.iloc[val], val_prob)
        metrics = evaluate_threshold(y.iloc[val], val_prob)
        rows.append({
            "fold": number,
            **({"fit_seconds": fit_seconds} if measure_fit_time else {}),
            "train_rows": len(train),
            "validation_rows": len(val),
            "validation_cancellation_rate": y.iloc[val].mean(),
            **metrics,
            "train_roc_auc": train_auc,
            "validation_roc_auc": validation_auc,
            "cv_overfitting_gap": train_auc - validation_auc,
            "average_precision": average_precision_score(y.iloc[val], val_prob),
            "selected_pattern_overlap_fraction": float(
                np.isin(groups[val], groups[train]).mean()
            ),
        })
    table = pd.DataFrame(rows)
    mean = table.drop(columns=["fold", "tn", "fp", "fn", "tp", "train_rows",
                               "validation_rows", "validation_cancellation_rate"]).mean().to_dict()
    mean["cv_overfitting_warning"] = bool(mean["cv_overfitting_gap"] > GAP_WARNING)
    return table, mean


def run_baselines(model_name="all"):
    """Evaluate reference models with the same features and folds as tuning."""
    from classification.model_grouping import SELECTED_DIR, iter_model_folds

    output = SELECTED_DIR / "baseline"
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "baseline_comparison.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    for name, config, X, y, folds, fingerprints in iter_model_folds(model_name):
        # No search or ranking-specific hyperparameters are applied.
        fold_table, mean = selected_cv(
            name, config, X, y, folds, params=None, measure_fit_time=True,
        )
        fold_table.to_csv(output / f"{name}_folds.csv", index=False)
        record = {
            "model": name,
            "n_features": len(config["features"]),
            "features": json.dumps(config["features"]),
            "encoding": config["encoding"],
            **fingerprints,
            "tuning_folds_sha256": fold_fingerprint(X, folds),
            **mean,
            "total_fit_seconds": fold_table["fit_seconds"].sum(),
        }
        if not summary.empty:
            summary = summary.loc[summary["model"] != name]
        summary = pd.concat([summary, pd.DataFrame([record])], ignore_index=True)
        summary.to_csv(summary_path, index=False)
        print(pd.DataFrame([record]).drop(columns=[
            "features", "dataset_sha256", "manifest_sha256", "tuning_folds_sha256",
        ]).round(4).to_string(index=False), flush=True)

    print(f"Baseline outputs: {output}")
    print("Development only. Final test was not evaluated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all"] + MODELS_TO_RUN, default="all")
    args = parser.parse_args()
    run_baselines(args.model)


if __name__ == "__main__":
    main()
