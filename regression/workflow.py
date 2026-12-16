import argparse
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from regression.splitting import make_split_bundle

REGRESSION_DIR = Path(__file__).resolve().parent
DATASET_PATH = (
    REGRESSION_DIR.parent
    / "data"
    / "cleaned"
    / "H2_regression_without_duplicates.csv"
)
ARTIFACT_DIR = REGRESSION_DIR.parent / "artifacts" / "regression"
OUTPUT_DIR = REGRESSION_DIR.parent / "outputs" / "regression"
VERSIONED_DATASET_PATH = DATASET_PATH.with_name("H2_regression_v2.csv")
LEGACY_BASELINE_REPORT = REGRESSION_DIR.parent / "reports" / "regression" / "baseline_cv_results.csv"
LEGACY_BASELINE_VERSION = "after duplicate fix + DaysSinceDay0 - Country"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
SPLIT_STRATEGIES = ("random", "group", "chronological")
BEST_PARAMETERS_NAME = "best_hyperparameters.json"
BLEND_ARTIFACT = "voting_regressor.joblib"
BLEND_REPORT = "blending_validation_results.json"


def _load_split():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATASET_PATH}")

    reg_df = pd.read_csv(DATASET_PATH)
    X = reg_df.drop(columns=["ADR"])
    y = reg_df["ADR"]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


def load_training_data():
    X_train, _, y_train, _ = _load_split()
    return X_train, y_train


def load_test_data():
    _, X_test, _, y_test = _load_split()
    return X_test, y_test


def resolve_dataset_path(split_strategy, dataset=None):
    if dataset is not None:
        return Path(dataset).resolve()
    return DATASET_PATH if split_strategy == "random" else VERSIONED_DATASET_PATH


def load_split_bundle(split_strategy, dataset=None, *, training_only=False):
    dataset_path = resolve_dataset_path(split_strategy, dataset)
    return make_split_bundle(
        pd.read_csv(dataset_path),
        strategy=split_strategy,
        test_size=TEST_SIZE,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
        training_only=training_only,
    )


def get_run_dir(root, split_strategy, dataset=None):
    """Keep artifacts and reports for each dataset and split together."""
    dataset_path = resolve_dataset_path(split_strategy, dataset)
    if dataset_path == DATASET_PATH:
        return root if split_strategy == "random" else root / dataset_path.stem
    if dataset_path == VERSIONED_DATASET_PATH:
        return root / "v2"
    with dataset_path.open("rb") as file:
        dataset_id = sha256(file.read()).hexdigest()[:12]
    return root / f"{dataset_path.stem}_{dataset_id}"


def get_model_dir(workflow_name, split_strategy="random", dataset=None):
    root = get_run_dir(ARTIFACT_DIR, split_strategy, dataset)
    dirname = (
        workflow_name
        if root == ARTIFACT_DIR
        else f"{workflow_name}_{split_strategy}"
    )
    return root / dirname


def model_artifact_filename(model_name):
    return model_name.lower().replace(" ", "_") + ".joblib"


def get_model_artifact_path(workflow_name, model_name, split_strategy="random", dataset=None):
    return get_model_dir(workflow_name, split_strategy, dataset) / model_artifact_filename(model_name)


def load_best_parameters(model_dir, model_names):
    """Read the settings Optuna saved for the given models."""
    path = model_dir / BEST_PARAMETERS_NAME
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    missing = [name for name in model_names if name not in saved]
    if missing:
        raise ValueError(f"Run regression.tuning first: no saved settings for {', '.join(missing)} in {path}.")
    return {name: saved[name] for name in model_names}


def get_baseline_report(split_strategy, dataset):
    dataset = resolve_dataset_path(split_strategy, dataset)
    if split_strategy == "random" and dataset == DATASET_PATH:
        return LEGACY_BASELINE_REPORT, LEGACY_BASELINE_VERSION
    return (
        get_run_dir(OUTPUT_DIR, split_strategy, dataset) / f"{split_strategy}_baseline_cv_results.csv",
        dataset.stem,
    )


def make_argument_parser(description):
    """The two options every regression script shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--split-strategy", choices=SPLIT_STRATEGIES, default="random")
    parser.add_argument("--dataset", type=Path)
    return parser


def print_and_save_results(results, filename, split_strategy, dataset=None):
    """Print the results table and save it as a CSV in the outputs folder."""
    print(results.to_string(index=False, float_format="{:.4f}".format))
    results_dir = get_run_dir(OUTPUT_DIR, split_strategy, dataset)
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / filename, index=False)
    print(f"Saved {results_dir / filename}")
