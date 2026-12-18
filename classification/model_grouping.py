"""Recreate model-specific development folds without changing the common holdout."""

import argparse
import json

from classification.features import ALL_CANDIDATE_FEATURES
from classification.split import (
    load_development, make_grouped_folds, current_data_fingerprints, fold_fingerprint,
)
from classification.train_baseline import (
    TABLES, MODELS_TO_RUN, MODEL_ENCODINGS, DECISION_THRESHOLD,
)

SELECTED_DIR = TABLES / "feature_selection"


def load_selected_config(model_name):
    # Per-model config is written last, so even if an all-model selection
    # run is interrupted, completed models can still be tuned.
    path = SELECTED_DIR / model_name / "selected_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Feature selection is not complete: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    features = config["features"]
    expected_encoding = MODEL_ENCODINGS[model_name]
    if (config["model"] != model_name or not isinstance(features, list)
            or not features or len(set(features)) != len(features)
            or not set(features).issubset(ALL_CANDIDATE_FEATURES)
            or config["encoding"] != expected_encoding
            or config["threshold"] != DECISION_THRESHOLD
            or config.get("selection_grouping") != "all_candidates"
            or not config.get("selection_folds_sha256")):
        raise ValueError(f"Invalid or outdated feature-selection configuration: {model_name}. Rerun feature selection.")
    return config


def iter_model_folds(model_name="all"):
    """Yield selected configuration and deterministic grouped folds for each model."""
    names = MODELS_TO_RUN if model_name == "all" else [model_name]
    X, y, initial_folds = load_development()
    fingerprints = current_data_fingerprints()
    initial_hash = fold_fingerprint(X, initial_folds)

    for name in names:
        config = load_selected_config(name)
        if (any(config.get(key) != value for key, value in fingerprints.items())
                or config["selection_folds_sha256"] != initial_hash):
            raise ValueError(f"Feature selection is stale for {name}; rerun it.")

        folds = make_grouped_folds(X, y, config["features"])
        print(f"\n{name}: {config['features']}", flush=True)
        print("Five model-specific folds; zero selected-predictor pattern overlap.", flush=True)
        for number, (train, val) in enumerate(folds, 1):
            print(f"  Fold {number}: train={len(train):,}, validation={len(val):,}, "
                  f"cancellation rate={y.iloc[val].mean():.4%}", flush=True)
        yield name, config, X, y, folds, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all"] + MODELS_TO_RUN, default="all")
    args = parser.parse_args()
    for name, _, X, _, folds, _ in iter_model_folds(args.model):
        print(f"  Fold fingerprint: {fold_fingerprint(X, folds)}")
    print("Development folds verified. Common test set unchanged.")


if __name__ == "__main__":
    main()
