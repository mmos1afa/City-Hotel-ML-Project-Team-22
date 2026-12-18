"""Shared dataset, split settings, saved model paths and result locations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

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
DATASET_FEATURE_COLUMNS = (
    "LeadTime",
    "DaysSinceDay0",
    "DayofBooking",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "Agent",
    "Company",
    "CustomerType",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ArrivalMonth",
    "ArrivalSeason",
)
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
SPLIT_STRATEGIES = ("random", "group", "chronological")
BEST_PARAMETERS_NAME = "best_hyperparameters.json"
BLEND_ARTIFACT = "voting_regressor.joblib"
BLEND_REPORT = "blending_validation_results.json"


# Read booking data and reserve the test rows
def load_regression_data(dataset_path=DATASET_PATH):
    """Read ADR and the allowed model inputs in their canonical order."""
    df = pd.read_csv(dataset_path, dtype={"ArrivalMonth": "Int64", "ArrivalSeason": "category"})
    columns = [*DATASET_FEATURE_COLUMNS, "ADR"]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing regression columns in {dataset_path}: {', '.join(missing)}")
    return df[columns]


def load_training_data():
    X_train, y_train, _ = load_split_bundle("random", training_only=True)
    return X_train, y_train


def load_test_data():
    bundle = load_split_bundle("random")
    return bundle.X_test, bundle.y_test


def resolve_dataset_path(split_strategy, dataset=None):
    """Resolve the explicit override or use the same CSV for every strategy."""
    return Path(dataset).resolve() if dataset is not None else DATASET_PATH


def load_split_bundle(split_strategy, dataset=None, *, training_only=False):
    """Read the model columns and use the shared split settings for this run.

    Parameters
    ----------
    split_strategy
        Choose random, group or chronological. Use the same choice for training and
        scoring.
    dataset
        Optional CSV path. The default comes from DATASET_PATH.
    training_only
        Pass True by name to receive only the training data and fold positions.

    Returns
    -------
    A SplitBundle with both partitions and split metadata, or the tuple (X_train, y_train,
    cv_folds) when training_only is true.
    """
    dataset_path = resolve_dataset_path(split_strategy, dataset)
    return make_split_bundle(
        load_regression_data(dataset_path),
        strategy=split_strategy,
        test_size=TEST_SIZE,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
        training_only=training_only,
    )


# Locate saved settings, fitted models and reports
def get_run_dir(root, split_strategy, dataset=None):
    """Keep artifacts and reports for each dataset and split together."""
    dataset_path = resolve_dataset_path(split_strategy, dataset)
    if dataset_path == DATASET_PATH:
        return root if split_strategy == "random" else root / dataset_path.stem
    with dataset_path.open("rb") as file:
        dataset_id = sha256(file.read()).hexdigest()[:12]
    return root / f"{dataset_path.stem}_{dataset_id}"


def get_model_dir(workflow_name, split_strategy="random", dataset=None):
    """Keep trained models separate for each dataset, workflow and split strategy."""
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
    directory = get_model_dir(workflow_name, split_strategy, dataset)
    return directory / model_artifact_filename(model_name)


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
    return (
        get_run_dir(OUTPUT_DIR, split_strategy, dataset) / f"{split_strategy}_baseline_cv_results.csv",
        dataset.stem,
    )


# Shared command-line options and output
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
    if results_dir != OUTPUT_DIR:
        results_dir /= split_strategy
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / filename, index=False)
    print(f"Saved {results_dir / filename}")
