"""Score the five saved baseline models on the test split.

Run: python -m regression.test_baseline
"""

import sys
from pathlib import Path
from joblib import load

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import make_test_results_table
from regression.workflow import (
    get_model_dir,
    load_split_bundle,
    make_argument_parser,
    model_artifact_filename,
    print_and_save_results,
)

# Name shown in the results table -> model name used by train_baseline.py
BASELINE_MODELS = {
    "Linear Regression Baseline": "Linear Regression",
    "Random Forest Baseline": "Random Forest",
    "Gradient Boosting Baseline": "Gradient Boosting",
    "XGBoost Baseline": "XGBoost",
    "MLP Baseline": "MLP Regressor",
}


def load_saved_model(model_directory, model_name):
    path = model_directory / model_artifact_filename(model_name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m regression.train_baseline first.")
    return load(path)


def main():
    parser = make_argument_parser(__doc__)
    args = parser.parse_args()

    # The test split is only used here, to make predictions. Nothing is trained.
    test_data = load_split_bundle(args.split_strategy, args.dataset)
    model_directory = get_model_dir("baseline", args.split_strategy, args.dataset)

    predictions = {}
    for table_name, model_name in BASELINE_MODELS.items():
        try:
            model = load_saved_model(model_directory, model_name)
        except FileNotFoundError as error:
            parser.error(str(error))
        predictions[table_name] = model.predict(test_data.X_test)

    results = make_test_results_table(test_data.y_test, predictions)
    print(f"Baseline test results on {len(test_data.y_test)} bookings")
    print_and_save_results(results, "baseline_test_results.csv", args.split_strategy, args.dataset)


if __name__ == "__main__":
    main()
