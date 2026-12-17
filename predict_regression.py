"""Predict ADR with every saved regression model (baseline, tuned and residual).

Run from the project folder:
    python predict_regression.py                      (shows a menu)
    python predict_regression.py --csv bookings.csv   (predict a whole CSV file)
    python predict_regression.py --sample 10          (10 random test bookings)

MAE, RMSE and R2 are shown when the actual ADR is known.
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

from regression.features import add_arrival_features, add_day_of_booking, add_days_since_day0
from regression.metrics import compute_metrics
from regression.workflow import (
    BLEND_ARTIFACT,
    DATASET_FEATURE_COLUMNS,
    DATASET_PATH,
    OUTPUT_DIR,
    get_model_dir,
    load_split_bundle,
    model_artifact_filename,
)

FEATURES = list(DATASET_FEATURE_COLUMNS)
CATEGORICAL = [
    "Meal", "Country", "MarketSegment", "ReservedRoomType",
    "Agent", "Company", "CustomerType", "ArrivalSeason",
]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]
PREDICTIONS_FILE = OUTPUT_DIR / "predictions.csv"

# Questions for a booking typed by hand: column, question, default answer.
QUESTIONS = [
    ("LeadTime", "Days between booking and arrival", "30"),
    ("StaysInWeekendNights", "Weekend nights", "1"),
    ("StaysInWeekNights", "Week nights", "2"),
    ("Adults", "Adults", "2"),
    ("Children", "Children", "0"),
    ("Babies", "Babies", "0"),
    ("Meal", "Meal", "BB"),
    ("Country", "Country code", "PRT"),
    ("MarketSegment", "Market segment", "Online TA"),
    ("IsRepeatedGuest", "Repeated guest (1 = yes, 0 = no)", "0"),
    ("PreviousCancellations", "Previous cancellations", "0"),
    ("PreviousBookingsNotCanceled", "Previous bookings not cancelled", "0"),
    ("ReservedRoomType", "Reserved room type", "A"),
    ("Agent", "Agent ID (or Unknown)", "9"),
    ("Company", "Company ID (or Unknown)", "Unknown"),
    ("CustomerType", "Customer type", "Transient"),
    ("RequiredCarParkingSpaces", "Car parking spaces", "0"),
    ("TotalOfSpecialRequests", "Special requests", "0"),
]


def saved_model_files():
    """Table name -> (group, list of saved files whose predictions are added together)."""
    baseline = get_model_dir("baseline")
    tuned = get_model_dir("tuned")
    residual = get_model_dir("residual_learning")
    names = ("Linear Regression", "Random Forest", "Gradient Boosting", "XGBoost")

    models = {}
    for name in (*names, "MLP Regressor"):
        models[name] = ("Baseline", [baseline / model_artifact_filename(name)])
    for name in names:
        models[f"{name} (tuned)"] = ("Tuned", [tuned / model_artifact_filename(name)])
    models["Three-model Blend"] = ("Tuned", [tuned / BLEND_ARTIFACT])
    for label, forest in (("baseline", "residual_rf_baseline"), ("tuned", "residual_rf_tuned")):
        models[f"Residual Hybrid ({label})"] = (
            "Residual",
            [residual / "residual_xgb_model.joblib", residual / f"{forest}.joblib"],
        )
    return models


def check_model_files():
    missing = sorted({
        str(path) for _, paths in saved_model_files().values() for path in paths if not path.is_file()
    })
    if missing:
        sys.exit(
            "These model files are missing:\n  " + "\n  ".join(missing)
            + "\nCopy the artifacts folder into the project, or train the models (see README.md)."
        )


def known_categories():
    """The category values the models were trained on, keyed without extra spaces."""
    _, paths = saved_model_files()["Linear Regression"]
    pipeline = load(paths[0])
    preprocessor = pipeline.named_steps["preprocessor"]
    for name, transformer, columns in preprocessor.transformers_:
        if name == "cat":
            values = transformer.named_steps["encoder"].categories_
            return {
                column: {str(value).strip().upper(): value for value in column_values}
                for column, column_values in zip(columns, values)
            }
    raise ValueError("The saved model has no categorical features.")


def prepare_features(raw):
    """Turn a table of bookings into the 22 model inputs.

    Accepts the project CSV format or the original H2.csv format. DaysSinceDay0,
    DayofBooking, ArrivalMonth and ArrivalSeason are calculated when possible.
    """
    df = raw.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if "DaysSinceDay0" not in df.columns and "ArrivalDateYear" in df.columns:
        df = add_days_since_day0(df)
    for column in ("DaysSinceDay0", "LeadTime"):
        if column not in df.columns:
            sys.exit(f"The data needs a {column} column.")
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df["DaysSinceDay0"].isna().any():
        sys.exit("DaysSinceDay0 has empty or non-numeric values.")

    # Always recalculate these, so they match the arrival day and lead time.
    df = df.drop(columns=["DayofBooking", "ArrivalMonth", "ArrivalSeason"], errors="ignore")
    df = add_arrival_features(add_day_of_booking(df))

    missing = [column for column in FEATURES if column not in df.columns]
    if missing:
        sys.exit("The data is missing these columns: " + ", ".join(missing))

    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)

    categories = known_categories()
    for column in CATEGORICAL:
        text = df[column].astype("string").fillna("").str.strip()
        text = text.str.replace(r"\.0$", "", regex=True)
        text = text.mask(text.str.upper().isin(["", "NULL", "NAN"]), "Unknown")
        # Match the exact spelling used in training (some values have trailing spaces).
        matched = text.str.upper().map(categories[column])
        unseen = sorted(set(text[matched.isna()]) - {"Unknown"})
        if unseen:
            shown = ", ".join(unseen[:5])
            print(f"Note: {column} has values the models never saw: {shown}")
        df[column] = matched.fillna(text).astype(object)
    return df[FEATURES].reset_index(drop=True)


def predict_all(features):
    loaded = {}
    results = {}
    for name, (group, paths) in saved_model_files().items():
        total = np.zeros(len(features))
        for path in paths:
            if path not in loaded:
                loaded[path] = load(path)
            total += loaded[path].predict(features)
        results[name] = (group, total)
    return results


def report(features, actual, results):
    """Print every model's predictions and, when ADR is known, its scores."""
    known = np.isfinite(actual)
    table = features.copy()
    if known.any():
        table["ActualADR"] = actual
    for name, (_, prediction) in results.items():
        table[name] = prediction.round(2)

    shown = min(len(features), 20)
    print(f"\n===== PREDICTED ADR ({shown} of {len(features)} bookings) =====")
    for row in range(shown):
        actual_text = f"  (actual ADR: {actual[row]:.2f})" if known[row] else ""
        print(f"\nBooking {row + 1}{actual_text}")
        for group in ("Baseline", "Tuned", "Residual"):
            print(f"  {group}")
            for name, (model_group, prediction) in results.items():
                if model_group == group:
                    print(f"    {name:<34}{prediction[row]:>10.2f}")
        if row == 4 and shown > 5:
            print("\n(The other bookings are in the saved file.)")
            break

    if known.any():
        rows = []
        for name, (group, prediction) in results.items():
            if known.sum() >= 2:
                scores = compute_metrics(actual[known], prediction[known])
            else:
                error = abs(float(actual[known][0] - prediction[known][0]))
                scores = {"MAE": error, "RMSE": error, "R2": np.nan}
            rows.append({"Group": group, "Model": name, **scores})
        scores = pd.DataFrame(rows)[["Group", "Model", "MAE", "RMSE", "R2"]]
        print(f"\n===== SCORES on {known.sum()} bookings =====")
        print(scores.to_string(index=False, float_format="{:.4f}".format, na_rep="n/a"))
        print(f"\nBest model (lowest MAE): {scores.loc[scores['MAE'].idxmin(), 'Model']}")
        if known.sum() < 2:
            print("R2 needs at least 2 bookings, so it is n/a here.")
    else:
        print("\nNo actual ADR given, so MAE, RMSE and R2 cannot be calculated.")

    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(PREDICTIONS_FILE, index=False)
    print(f"\nAll predictions saved to {PREDICTIONS_FILE}")


def run_csv(path):
    path = Path(str(path).strip().strip('"').strip("'"))
    if not path.is_file():
        sys.exit(f"File not found: {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if raw.empty:
        sys.exit("The CSV file has no rows.")
    raw.columns = [column.strip() for column in raw.columns]
    actual = (
        pd.to_numeric(raw["ADR"], errors="coerce").to_numpy(dtype=float)
        if "ADR" in raw.columns
        else np.full(len(raw), np.nan)
    )
    features = prepare_features(raw)
    print("Note: scores on bookings the models trained on look better than on new bookings.")
    report(features, actual, predict_all(features))


def run_sample(count):
    """Predict random bookings from the test split, which was not used for training."""
    if not DATASET_PATH.is_file():
        sys.exit(f"Missing {DATASET_PATH}. Run clean_data.py, then python -m regression.preprocessing.")
    data = load_split_bundle("random")
    count = max(1, min(count, len(data.X_test)))
    rows = np.random.default_rng().choice(len(data.X_test), size=count, replace=False)
    features = prepare_features(data.X_test.iloc[rows])
    report(features, data.y_test.iloc[rows].to_numpy(dtype=float), predict_all(features))


def ask(question, default, convert=str):
    while True:
        answer = input(f"{question} [{default}]: ").strip() or default
        try:
            return convert(answer)
        except ValueError:
            print("That value is not valid, please try again.")


def non_negative(text):
    value = float(text)
    if not np.isfinite(value) or value < 0:
        raise ValueError
    return value


def run_typed_booking():
    print("\nType the booking. Press Enter to keep the value in [brackets].")
    arrival = ask("Arrival date (YYYY-MM-DD)", "2017-07-15",
                  lambda text: pd.to_datetime(text, format="%Y-%m-%d"))
    booking = {"DaysSinceDay0": (arrival - pd.Timestamp("2015-07-01")).days}

    categories = known_categories()
    for column, question, default in QUESTIONS:
        if column in CATEGORICAL:
            choices = categories[column]
            if len(choices) <= 15:
                question += " (" + ", ".join(str(value).strip() for value in choices.values()) + ")"
            booking[column] = ask(question, default)
        else:
            booking[column] = ask(question, default, non_negative)

    actual = input("Actual ADR, if you know it (Enter to skip): ").strip()
    try:
        actual = float(actual) if actual else np.nan
    except ValueError:
        print("Not a number, so no scores will be shown.")
        actual = np.nan

    features = prepare_features(pd.DataFrame([booking]))
    report(features, np.array([actual]), predict_all(features))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--csv", help="CSV file with bookings to predict")
    choice.add_argument("--sample", type=int, help="number of random test bookings to predict")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message="Found unknown categories")
    check_model_files()

    if args.csv:
        return run_csv(args.csv)
    if args.sample is not None:
        return run_sample(args.sample)

    print("What do you want to predict?")
    print("  1. Sample bookings from the test set")
    print("  2. A CSV file")
    print("  3. One booking that I type in")
    option = input("Choose 1, 2 or 3: ").strip()
    if option == "1":
        run_sample(ask("How many bookings", "5", int))
    elif option == "2":
        run_csv(input("Path to the CSV file: "))
    elif option == "3":
        run_typed_booking()
    else:
        sys.exit("Please run again and choose 1, 2 or 3.")


if __name__ == "__main__":
    main()
