import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import issparse

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from classification.preprocessing import build_preprocessor
from classification.split import (
    load_development, get_feature_groups, make_grouped_folds,
    validate_grouped_folds, current_data_fingerprints, fold_fingerprint,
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
MODELS_TO_RUN = list(MODEL_ENCODINGS)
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





# --------------------------------------------------
# Model-specific feature selection (development only)
# --------------------------------------------------

SELECTION_DIR = TABLES / "feature_selection"
SELECTION_FIGURES = FIGURES / "feature_selection"
SELECTION_SIZES = [6, 8, 10, 12, 14, 16, 18, 22, len(ALL_CANDIDATE_FEATURES)]
SELECTION_AUC_TOLERANCE = {name: 0.01 for name in MODELS_TO_RUN}
SELECTION_AUC_TOLERANCE["random_forest"] = 0.01033
SELECTION_SEED = 42
SELECTION_THRESHOLD = 0.50

# Ranking budgets; only SVM selection training is capped because RBF fitting is expensive.
SELECTION_SETTINGS = {
    "logreg": {"repeats": 3, "max_rows": 5000, "inner_count": 3, "rf_trees": 100},
    "random_forest": {"repeats": 1, "max_rows": 1000, "inner_count": 2, "rf_trees": 40},
    "hist_gradient_boosting": {"repeats": 3, "max_rows": 5000, "inner_count": 3, "rf_trees": 100},
    "mlp": {"repeats": 1, "max_rows": 1500, "inner_count": 2},
    "svm_rbf": {"repeats": 1, "max_rows": 1000, "inner_count": 2, "fit_max_rows": 6000},
    "catboost": {"repeats": 1, "max_rows": 1500, "inner_count": 2},
}


def _selection_parameters(model_name, rf_trees):
    if model_name == "random_forest":
        return {"classifier__n_estimators": rf_trees}
    if model_name == "catboost":
        # A cheaper fixed ranking fit; full tuning uses the configured iteration range.
        return {"classifier__iterations": 150}
    return None


def _selection_model(model_name, features, rf_trees=100):
    """Use fixed reference parameters to isolate the effect of feature choice."""
    return build_model(
        model_name, selected_features=features, encoding=MODEL_ENCODINGS[model_name],
        params=_selection_parameters(model_name, rf_trees),
        early_stopping=False,
    )


def _probabilities(model, X):
    positive = list(model.classes_).index(1)
    scores = model.predict_proba(X)[:, positive]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite cancellation probabilities")
    return scores


def _selection_metrics(model, X_train, y_train, X_val, y_val):
    probabilities = _probabilities(model, X_val)
    predictions = (probabilities >= SELECTION_THRESHOLD).astype(int)
    validation_auc = roc_auc_score(y_val, probabilities)
    train_auc = roc_auc_score(y_train, _probabilities(model, X_train))
    return {
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "validation_roc_auc": validation_auc,
        "average_precision": average_precision_score(y_val, probabilities),
        "train_roc_auc": train_auc,
        "cv_overfitting_gap": train_auc - validation_auc,
    }


def _selected_pattern_overlap(X_train, X_val):
    """Diagnostic: a smaller feature set can collapse distinct all-candidate groups."""
    groups = get_feature_groups(pd.concat([X_train, X_val], ignore_index=True))
    return float(np.isin(groups[len(X_train):], groups[:len(X_train)]).mean())


def _importance_sample(X_val, y_val, max_rows, seed):
    if max_rows == 0 or len(X_val) <= max_rows:
        return X_val, y_val
    positions, _ = train_test_split(
        np.arange(len(X_val)),
        train_size=max_rows,
        stratify=y_val,
        random_state=seed,
    )
    return X_val.iloc[positions], y_val.iloc[positions]


def _rank_and_select(model_name, X, y, folds, repeats, max_rows, rf_trees=100, fit_max_rows=0):
    """Rank on inner validation folds, then choose subset size on those folds.

    The reported inner scores are selection scores, not unbiased performance.
    """
    validate_grouped_folds(X, y, folds, ALL_CANDIDATE_FEATURES)
    importance_rows = []
    full_rows = []
    for number, (train, val) in enumerate(folds, 1):
        X_train, X_val = X.iloc[train], X.iloc[val]
        y_train, y_val = y.iloc[train], y.iloc[val]
        X_train, y_train = _importance_sample(X_train, y_train, fit_max_rows, SELECTION_SEED + number)
        print(f"  Ranking fold {number}/{len(folds)}", flush=True)
        model = _selection_model(model_name, ALL_CANDIDATE_FEATURES, rf_trees)
        model.fit(X_train, y_train)
        importance_X, importance_y = _importance_sample(
            X_val, y_val, max_rows, SELECTION_SEED + number,
        )
        importance = permutation_importance(
            model, importance_X, importance_y,
            scoring=(
                (lambda estimator, data, labels: roc_auc_score(labels, _probabilities(estimator, data)))
                if model_name == "catboost" else "roc_auc"
            ),
            n_repeats=repeats,
            random_state=SELECTION_SEED + number, n_jobs=1,
        )
        if not np.isfinite(importance.importances).all():
            raise ValueError("Nonfinite permutation importance")
        for i, feature in enumerate(X.columns):
            importance_rows.append({
                "fold": number, "feature": feature,
                "mean_roc_auc_drop": float(importance.importances_mean[i]),
                "std_permutation_repeats": float(importance.importances_std[i]),
                "importance_rows": len(importance_X),
            })
        full_rows.append({
            "fold": number, "n_features": len(ALL_CANDIDATE_FEATURES),
            **_selection_metrics(model, X_train, y_train, X_val, y_val),
            "selected_pattern_overlap_fraction": _selected_pattern_overlap(X_train, X_val),
        })
    importance_folds = pd.DataFrame(importance_rows)
    ranking = (
        importance_folds.groupby("feature", sort=False)["mean_roc_auc_drop"]
        .agg(mean_importance="mean", std_across_folds="std")
        .reset_index()
        .sort_values(["mean_importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranked_features = ranking["feature"].tolist()

    subset_rows = list(full_rows)
    for size in SELECTION_SIZES:
        if size == len(ALL_CANDIDATE_FEATURES):
            continue
        features = ranked_features[:size]
        print(f"  Comparing top {size} features ({len(folds)} folds)", flush=True)
        for number, (train, val) in enumerate(folds, 1):
            X_train, X_val = X.iloc[train][features], X.iloc[val][features]
            y_train, y_val = y.iloc[train], y.iloc[val]
            X_train, y_train = _importance_sample(X_train, y_train, fit_max_rows, SELECTION_SEED + number)
            model = _selection_model(model_name, features, rf_trees)
            model.fit(X_train, y_train)
            subset_rows.append({
                "fold": number, "n_features": size,
                **_selection_metrics(model, X_train, y_train, X_val, y_val),
                "selected_pattern_overlap_fraction": _selected_pattern_overlap(X_train, X_val),
            })

    subset_folds = pd.DataFrame(subset_rows)
    comparison = (
        subset_folds.drop(columns="fold").groupby("n_features", as_index=False).mean()
    )
    comparison["cv_overfitting_warning"] = comparison["cv_overfitting_gap"] > 0.01
    best_auc = comparison["validation_roc_auc"].max()
    # Prefer the smallest set within the model-specific tolerance of the best inner score.
    best = comparison.loc[
        comparison["validation_roc_auc"] >= best_auc - SELECTION_AUC_TOLERANCE[model_name]
    ].sort_values("n_features").iloc[0]
    size = int(best["n_features"])
    comparison["selected"] = comparison["n_features"].eq(size)
    # Preserve a predictable order for the fully selected input DataFrame.
    selected_features = [f for f in ALL_CANDIDATE_FEATURES if f in ranked_features[:size]]
    return selected_features, ranking, importance_folds, comparison, subset_folds


def run_model_feature_selection(model_name, X, y, outer_folds, repeats, max_rows, inner_count, rf_trees=100, fit_max_rows=0, *, fingerprints):
    """Evaluate the complete feature selection procedure on outer development folds."""
    validate_grouped_folds(X, y, outer_folds, ALL_CANDIDATE_FEATURES)
    outer_rows = []
    for number, (train, val) in enumerate(outer_folds, 1):
        print(f"{model_name}: outer fold {number}/{len(outer_folds)} — ranking and subset search", flush=True)
        X_train, y_train = X.iloc[train], y.iloc[train]
        X_val, y_val = X.iloc[val], y.iloc[val]
        inner_folds = make_grouped_folds(
            X_train, y_train, ALL_CANDIDATE_FEATURES,
            n_splits=inner_count, seed=SELECTION_SEED + number,
        )
        features, _, _, _, _ = _rank_and_select(
            model_name, X_train, y_train, inner_folds, repeats, max_rows, rf_trees, fit_max_rows,
        )

        # The outer validation rows did not participate in ranking or size selection.
        X_train, y_train = _importance_sample(X_train, y_train, fit_max_rows, SELECTION_SEED + number)
        model = _selection_model(model_name, features, rf_trees)
        model.fit(X_train[features], y_train)
        outer_rows.append({
            "fold": number, "n_features": len(features),
            "selected_features": json.dumps(features),
            **_selection_metrics(model, X_train[features], y_train, X_val[features], y_val),
            "selected_pattern_overlap_fraction": _selected_pattern_overlap(
                X_train[features], X_val[features]),
        })

    print(f"{model_name}: selecting the deployable feature list using all development folds", flush=True)
    # Only the development set is used to choose the final feature list.
    features, ranking, importance_folds, comparison, subset_folds = _rank_and_select(
        model_name, X, y, outer_folds, repeats, max_rows, rf_trees, fit_max_rows,
    )
    outer = pd.DataFrame(outer_rows)
    nested = outer.select_dtypes(include="number").drop(columns="fold").mean().to_dict()
    nested["cv_overfitting_warning"] = nested["cv_overfitting_gap"] > 0.01

    selected = {
        "model": model_name,
        "features": features,
        "encoding": MODEL_ENCODINGS[model_name],
        "threshold": SELECTION_THRESHOLD,
        "selection_method": "nested_group_cv_permutation_roc_auc",
        "selection_grouping": "all_candidates",
        "selection_folds_sha256": fold_fingerprint(X, outer_folds),
        **fingerprints,
        "selection_auc_tolerance": SELECTION_AUC_TOLERANCE[model_name],
        "ranking_parameters": _selection_parameters(model_name, rf_trees) or "untuned_defaults",
        "outer_folds": len(outer_folds),
        "inner_folds": inner_count,
        "importance_repeats": repeats,
        "importance_validation_max_rows": max_rows,
        "nested_cv": nested,
        **({"selection_fit_max_rows": fit_max_rows} if fit_max_rows else {}),
    }

    # Write new experiment outputs only. Never overwrite the completed models/results.
    output = SELECTION_DIR / model_name
    output.mkdir(parents=True, exist_ok=False)
    ranking["selected"] = ranking["feature"].isin(features)
    ranking.to_csv(output / "permutation_importance.csv", index=False)
    importance_folds.to_csv(output / "importance_folds.csv", index=False)
    comparison.to_csv(output / "subset_comparison.csv", index=False)
    subset_folds.to_csv(output / "subset_folds.csv", index=False)
    outer.to_csv(output / "nested_outer_folds.csv", index=False)

    SELECTION_FIGURES.mkdir(parents=True, exist_ok=True)
    plot = ranking.sort_values("mean_importance")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(plot["feature"], plot["mean_importance"], xerr=plot["std_across_folds"],
            color=np.where(plot["selected"], "#2563eb", "#9ca3af"), capsize=2)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean validation ROC-AUC decrease (± SD across folds)")
    ax.set_title(f"{model_name}: permutation importance (blue = selected)")
    fig.tight_layout()
    fig.savefig(SELECTION_FIGURES / f"{model_name}_candidate_importance.png", dpi=150)
    plt.close(fig)

    # Write the config last, so its existence marks a completed model run.
    (output / "selected_config.json").write_text(
        json.dumps(selected, indent=4) + "\n", encoding="utf-8",
    )
    print(comparison.round(4).to_string(index=False))
    print(f"Selected ({len(features)}): {features}")
    print(f"Nested outer CV ROC-AUC: {nested['validation_roc_auc']:.6f}")
    if nested["selected_pattern_overlap_fraction"] > 0:
        print("NOTE: Some reduced predictor patterns overlap during feature selection. "
              "Tuning will use model-specific grouped folds to eliminate that overlap.")
    return selected


def run_automatic_feature_selection(model_name="all"):
    models = MODELS_TO_RUN if model_name == "all" else [model_name]
    X, y, folds = load_development()
    if list(X.columns) != ALL_CANDIDATE_FEATURES:
        raise ValueError("Unexpected candidate columns")
    print(f"Development rows: {len(X):,}; candidates: {len(X.columns)}")
    print("Fixed decision threshold 0.50. No final test scoring. Existing results remain untouched.")

    fingerprints = current_data_fingerprints()
    for name in models:
        output = SELECTION_DIR / name
        if output.exists():
            path = output / "selected_config.json"
            if not path.is_file():
                raise FileExistsError(f"Incomplete selection directory: {output}; archive it before retrying.")
            completed = json.loads(path.read_text(encoding="utf-8"))
            if (completed.get("selection_folds_sha256") != fold_fingerprint(X, folds)
                    or any(completed.get(key) != value for key, value in fingerprints.items())
                    or completed.get("selection_auc_tolerance") != SELECTION_AUC_TOLERANCE[name]
                    or completed.get("encoding") != MODEL_ENCODINGS[name]):
                raise ValueError(f"Stale selection for {name}; archive it before rerunning.")
            print(f"Already selected: {name}; retaining completed results.")
            continue
        run_model_feature_selection(name, X, y, folds, fingerprints=fingerprints, **SELECTION_SETTINGS[name])

    # Consolidate completed selections for the next tuning stage.
    configs = {}
    for name in MODELS_TO_RUN:
        path = SELECTION_DIR / name / "selected_config.json"
        if path.exists():
            configs[name] = json.loads(path.read_text(encoding="utf-8"))

    (SELECTION_DIR / "selected_features.json").write_text(
        json.dumps(configs, indent=4) + "\n", encoding="utf-8",
    )
    summary = pd.DataFrame([
        {"model": name, "final_n_features": len(config["features"]), **config["nested_cv"]}
        for name, config in configs.items()
    ])
    summary = summary.rename(columns={"n_features": "mean_outer_n_features"})
    summary.to_csv(SELECTION_DIR / "nested_selection_summary.csv", index=False)
    print("\n=== NESTED DEVELOPMENT FEATURE-SELECTION SUMMARY ===")
    print(summary.round(4).to_string(index=False))
    print(f"Outputs: {SELECTION_DIR}")
    print("Final test results and saved joblib files were not modified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all"] + MODELS_TO_RUN, default="all",
                        help="Select features for one model or all models.")
    args = parser.parse_args()
    run_automatic_feature_selection(args.model)


if __name__ == "__main__":
    main()
