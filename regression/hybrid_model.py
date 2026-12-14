"""Step 4: XGBoost (best Optuna settings) corrected by a baseline Random Forest.

XGBoost predicts ADR. The Random Forest learns XGBoost's errors on rows that
XGBoost did not train on, and its output is added to the XGBoost prediction.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import GroupKFold, KFold
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import cross_validate_folds, format_scores, score_folds, summarize_scores
from regression.models import build_regression_model, build_regression_pipeline, get_regression_models
from regression.splitting import build_booking_group_ids, compute_day_of_booking, make_chronological_cv_folds
from regression.workflow import (
    HYBRID_ARTIFACT,
    HYBRID_REPORT,
    SPLIT_STRATEGIES,
    get_model_dir,
    load_best_parameters,
    load_split_bundle,
)


class XGBoostRFResidualRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, xgboost, random_forest, split_strategy="random", n_splits=5, random_state=42):
        self.xgboost = xgboost
        self.random_forest = random_forest
        self.split_strategy = split_strategy
        self.n_splits = n_splits
        self.random_state = random_state

    def _folds(self, X):
        """Inner folds used to get XGBoost errors on unseen rows."""
        if self.split_strategy == "chronological":
            days = compute_day_of_booking(X)
            order = np.argsort(days.to_numpy(), kind="stable")
            folds, _ = make_chronological_cv_folds(days.iloc[order], n_splits=self.n_splits)
            return [(order[train], order[validation]) for train, validation in folds]
        if self.split_strategy == "group":
            return GroupKFold(n_splits=self.n_splits).split(X, groups=build_booking_group_ids(X))
        if self.split_strategy == "random":
            return KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state).split(X)
        raise ValueError(f"Unknown split strategy: {self.split_strategy}")

    def fit(self, X, y):
        adr = column_or_1d(y)
        check_consistent_length(X, adr)

        out_of_fold = np.full(len(X), np.nan)
        for train, validation in self._folds(X):
            pipeline = build_regression_pipeline(X.iloc[train], clone(self.xgboost))
            pipeline.fit(X.iloc[train], adr[train])
            out_of_fold[validation] = pipeline.predict(X.iloc[validation])
        # Chronological folds never predict the earliest rows, so skip those.
        covered = np.isfinite(out_of_fold)
        if not covered.any():
            raise ValueError("Residual training requires finite out-of-fold predictions.")

        X_residual = X.iloc[covered]
        self.random_forest_pipeline_ = build_regression_pipeline(X_residual, clone(self.random_forest))
        self.random_forest_pipeline_.fit(X_residual, adr[covered] - out_of_fold[covered])
        self.xgboost_pipeline_ = build_regression_pipeline(X, clone(self.xgboost))
        self.xgboost_pipeline_.fit(X, adr)

        self.training_rows_ = len(X)
        self.residual_rows_ = int(covered.sum())
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, ("xgboost_pipeline_", "random_forest_pipeline_"))
        return self.xgboost_pipeline_.predict(X) + self.random_forest_pipeline_.predict(X)


def build_hybrid(xgboost_parameters, split_strategy="random"):
    return XGBoostRFResidualRegressor(
        build_regression_model("XGBoost", xgboost_parameters),
        get_regression_models()["Random Forest"],
        split_strategy=split_strategy,
    )


def train_hybrid(X, y, folds, xgboost_parameters, model_dir, split_strategy="random"):
    """Cross-validate the hybrid, then fit it on the whole training split."""
    model = build_hybrid(xgboost_parameters, split_strategy)
    print(f"Cross-validating the hybrid ({len(folds)} folds)...", flush=True)
    # One outer fold at a time: XGBoost and the forest already use every core.
    predictions, _ = cross_validate_folds(model, X, y, folds, jobs=1)
    fold_scores = score_folds(y, folds, predictions)
    scores = summarize_scores(fold_scores)

    print("Fitting the hybrid on the full training split...", flush=True)
    model.fit(X, y)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / HYBRID_ARTIFACT
    dump(model, artifact, compress=3)

    report = {
        "xgboost_best_hyperparameters": xgboost_parameters,
        "random_forest": "baseline",
        "cv_metrics": scores,
        "fold_mae": fold_scores["MAE"].tolist(),
        "training_rows": model.training_rows_,
        "residual_rows": model.residual_rows_,
    }
    (model_dir / HYBRID_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n===== Hybrid, {len(folds)}-fold cross-validation =====")
    for fold, mae in enumerate(report["fold_mae"], start=1):
        print(f"Fold {fold} MAE: {mae:.4f}")
    print(format_scores("Hybrid", scores))
    print(f"Saved {artifact}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()

    model_dir = get_model_dir("tuned", args.split_strategy, args.dataset)
    try:
        parameters = load_best_parameters(model_dir, ("XGBoost",))["XGBoost"]
    except ValueError as error:
        parser.error(str(error))
    bundle = load_split_bundle(args.split_strategy, args.dataset)
    train_hybrid(bundle.X_train, bundle.y_train, bundle.cv_folds, parameters, model_dir, args.split_strategy)


if __name__ == "__main__":
    # Run through the imported module so the saved hybrid can be loaded elsewhere.
    from regression.hybrid_model import main

    main()
