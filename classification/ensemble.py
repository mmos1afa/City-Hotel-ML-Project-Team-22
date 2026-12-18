import json
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from classification.split import load_partitions, make_grouped_folds
from classification.train_baseline import TABLES, build_model, evaluate_threshold
from classification.tune import DECISION_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "classification"
OUTPUT_DIR = TABLES / "ensemble"  # outputs/classification/tables/ensemble/

# Edit these values to choose the ensemble weights. They must sum to 1.
WEIGHTS = {
    "catboost": 0.5,
    "random_forest": 0.3,
    "mlp": 0.2,
}
MEMBERS = list(WEIGHTS)


def validate_weights():
    if any(weight < 0 for weight in WEIGHTS.values()):
        raise ValueError("Ensemble weights cannot be negative")
    if not np.isclose(sum(WEIGHTS.values()), 1.0):
        raise ValueError(
            f"Ensemble weights must sum to 1, got {sum(WEIGHTS.values())}"
        )


def load_configs():
    """Frozen tuned configurations, wherever the final evaluation left them."""
    for candidate in (
        ARTIFACTS / "frozen_configs.json",
        TABLES.parent / "final_evaluation_extended" / "frozen_configs.json",
    ):
        if candidate.is_file():
            configs = json.loads(candidate.read_text(encoding="utf-8"))
            break
    else:
        raise FileNotFoundError(
            "frozen_configs.json not found in artifacts/classification/ or "
            "outputs/classification/final_evaluation_extended/"
        )
    missing = [name for name in MEMBERS if name not in configs]
    if missing:
        raise ValueError(f"Frozen configs missing models: {missing}")
    for name in MEMBERS:
        if configs[name]["threshold"] != DECISION_THRESHOLD:
            raise ValueError(f"Threshold must be 0.50: {name}")
    return configs


def union_features(configs):
    return list(dict.fromkeys(
        feature for name in MEMBERS for feature in configs[name]["features"]
    ))


def positive_probabilities(model, X):
    positive = np.flatnonzero(model.classes_ == 1).item()
    probabilities = model.predict_proba(X)[:, positive]
    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities")
    return probabilities


def weighted_average(probabilities_by_name):
    return sum(
        probabilities_by_name[name] * WEIGHTS[name] for name in MEMBERS
    )


def oof_probabilities(configs, X_dev, y_dev):
    """Refit each tuned config per fold; every row predicted once, held out."""
    folds = make_grouped_folds(X_dev, y_dev, union_features(configs))
    oof = {name: np.full(len(y_dev), np.nan) for name in MEMBERS}

    for name in MEMBERS:
        config = configs[name]
        features = config["features"]
        start = time.perf_counter()
        for fold, (train_idx, val_idx) in enumerate(folds, 1):
            model = build_model(
                model_name=name,
                selected_features=features,
                encoding=config["encoding"],
                params=config["best_params"],
                early_stopping=False,
            )
            model.fit(X_dev.iloc[train_idx][features], y_dev.iloc[train_idx])
            oof[name][val_idx] = positive_probabilities(
                model, X_dev.iloc[val_idx][features]
            )
            print(f"{name}: fold {fold}/5 done", flush=True)
        if not np.isfinite(oof[name]).all():
            raise ValueError(f"Missing OOF predictions: {name}")
        print(f"{name}: OOF complete in {time.perf_counter() - start:.1f}s\n")

    return oof


def score(y_true, probabilities):
    return {
        **evaluate_threshold(y_true, probabilities, DECISION_THRESHOLD),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "log_loss": log_loss(y_true, probabilities),
        "brier": brier_score_loss(y_true, probabilities),
    }


def comparison_rows(y_true, probabilities_by_name, split):
    return [
        {"model": name, "split": split, **score(y_true, probabilities)}
        for name, probabilities in probabilities_by_name.items()
    ]


def test_probabilities(configs, X_test):
    """Member probabilities from the already-fitted artifacts."""
    probabilities = {}
    for name in MEMBERS:
        path = ARTIFACTS / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path}")
        artifact = joblib.load(path)
        if artifact["model_name"] != name:
            raise ValueError(f"Artifact model mismatch: {path}")
        if artifact["features"] != configs[name]["features"]:
            raise ValueError(f"Artifact features differ from frozen config: {name}")
        probabilities[name] = positive_probabilities(
            artifact["pipeline"], X_test[artifact["features"]]
        )
    return probabilities


def main():
    validate_weights()
    configs = load_configs()
    union = union_features(configs)
    X_dev, y_dev, X_test, y_test, fingerprints = load_partitions()
    print(f"Development rows: {len(y_dev):,}  Test rows: {len(y_test):,}")
    print(f"Weights: {WEIGHTS}")
    print(f"Union features ({len(union)}): {union}\n")

    # 1. Honest OOF evaluation on development data.
    oof = oof_probabilities(configs, X_dev, y_dev)
    ensemble_oof = weighted_average(oof)
    oof_table = pd.DataFrame(comparison_rows(
        y_dev, {**oof, "ensemble": ensemble_oof}, split="development_oof"
    ))
    print(oof_table[["model", "roc_auc", "average_precision",
                     "accuracy", "f1"]].round(4).to_string(index=False))

    catboost_auc = oof_table.loc[oof_table["model"] == "catboost", "roc_auc"].item()
    ensemble_auc = oof_table.loc[oof_table["model"] == "ensemble", "roc_auc"].item()
    print(f"\nEnsemble OOF ROC-AUC {ensemble_auc:.4f} "
          f"vs CatBoost {catboost_auc:.4f} "
          f"({ensemble_auc - catboost_auc:+.4f})")

    # 2. Test evaluation with the fitted artifacts (reused holdout:
    #    comparative only, same caveat as final_evaluation_extended).
    test = test_probabilities(configs, X_test)
    ensemble_test = weighted_average(test)
    test_table = pd.DataFrame(comparison_rows(
        y_test, {**test, "ensemble": ensemble_test}, split="test"
    ))
    print("\n" + test_table[["model", "roc_auc", "average_precision",
                             "accuracy", "f1"]].round(4).to_string(index=False))

    # 3. Save outputs and the ensemble manifest.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_table.to_csv(OUTPUT_DIR / "ensemble_comparison.csv", index=False)
    test_table.to_csv(OUTPUT_DIR / "ensemble_test_comparison.csv", index=False)
    pd.DataFrame(
        {"IsCanceled": y_dev.to_numpy(), **oof, "ensemble": ensemble_oof},
        index=X_dev.index,
    ).to_csv(OUTPUT_DIR / "oof_predictions.csv", index_label="source_row_index")

    metadata = {
        **fingerprints,
        "members": MEMBERS,
        "weights": WEIGHTS,
        "features": union,
        "threshold": DECISION_THRESHOLD,
        "evaluation": "common grouped folds on union features, OOF probabilities",
        "oof_roc_auc": float(ensemble_auc),
        "catboost_oof_roc_auc": float(catboost_auc),
        "test_reused": True,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "catboost_version": version("catboost"),
    }
    (OUTPUT_DIR / "ensemble_metadata.json").write_text(
        json.dumps(metadata, indent=4) + "\n", encoding="utf-8"
    )

    manifest = {
        "model_name": "ensemble",
        "members": MEMBERS,
        "weights": WEIGHTS,
        "features": union,
        "threshold": DECISION_THRESHOLD,
        "positive_class": 1,
        "oof_roc_auc": float(ensemble_auc),
        "sklearn_version": sklearn.__version__,
        "catboost_version": version("catboost"),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(manifest, ARTIFACTS / "ensemble.joblib", compress=3)

    print(f"\nSaved tables to {OUTPUT_DIR}")
    print(f"Saved manifest to {ARTIFACTS / 'ensemble.joblib'}")


if __name__ == "__main__":
    main()