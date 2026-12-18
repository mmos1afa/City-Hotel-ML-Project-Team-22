"""Score the four saved tuned models and the three-model blend on the test split.

Run: python -m regression.test_tuned
"""

import sys
from pathlib import Path
from joblib import load

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.metrics import make_test_results_table
from regression.workflow import (
    BLEND_ARTIFACT,
    get_model_dir,
    load_split_bundle,
    make_argument_parser,
    model_artifact_filename,
    print_and_save_results,
)

# Name shown in the results table -> saved file made by tuning.py
TUNED_MODEL_FILES = {
    "Linear Regression Tuned": model_artifact_filename("Linear Regression"),
    "Random Forest Tuned": model_artifact_filename("Random Forest"),
    "Gradient Boosting Tuned": model_artifact_filename("Gradient Boosting"),
    "XGBoost Tuned": model_artifact_filename("XGBoost"),
    # Saved by blending.py: tuned Random Forest, Gradient Boosting and XGBoost with weights 1, 1, 2.
    # Loading it imports regression.blending, which defines the blend class.
    "Three-model Blend": BLEND_ARTIFACT,
}


def load_saved_model(model_directory, filename):
    path = model_directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m regression.tuning and regression.blending first.")
    return load(path)


def main():
    parser = make_argument_parser(__doc__)
    args = parser.parse_args()

    # The test split is only used here, to make predictions. Nothing is trained or tuned.
    test_data = load_split_bundle(args.split_strategy, args.dataset)
    model_directory = get_model_dir("tuned", args.split_strategy, args.dataset)

    predictions = {}
    for table_name, filename in TUNED_MODEL_FILES.items():
        try:
            model = load_saved_model(model_directory, filename)
        except FileNotFoundError as error:
            parser.error(str(error))
        predictions[table_name] = model.predict(test_data.X_test)

    results = make_test_results_table(test_data.y_test, predictions)
    print(f"Tuned test results on {len(test_data.y_test)} bookings")
    print_and_save_results(results, "tuned_test_results.csv", args.split_strategy, args.dataset)


if __name__ == "__main__":
    main()
