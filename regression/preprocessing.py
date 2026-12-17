
import pandas as pd
from pathlib import Path

try:
    from .features import (
        add_arrival_features,
        add_day_of_booking,
        add_days_since_day0,
        create_regression_features,
    )
except ImportError:
    from features import (
        add_arrival_features,
        add_day_of_booking,
        add_days_since_day0,
        create_regression_features,
    )


# Columns that must not be used to predict ADR at booking time
LEAKAGE_COLUMNS = [
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "DepositType"
]


def prepare_regression_data(
    df,
    excluded_columns=None,
    drop_duplicates=False,
):

    df = df.loc[df["ADR"] != 0].copy()

    # Create our three engineered features
    df = create_regression_features(df)

    # ADR is our prediction target
    y = df["ADR"]

    # Keep only allowed input features
    excluded_columns = excluded_columns or []
    columns_to_drop = [
        column
        for column in LEAKAGE_COLUMNS + ["ADR"] + excluded_columns
        if column in df.columns
    ]
    X = df.drop(columns=columns_to_drop)

    # Combine features and target for saving
    regression_df = X.copy()
    regression_df["ADR"] = y
    if drop_duplicates:
        regression_df = regression_df.drop_duplicates()
    regression_df = regression_df.reset_index(drop=True)

    return regression_df


def filter_no_duplicates_dataset(df):
    return df.loc[(df["ADR"] > 10) & (df["Adults"] != 0)].copy()


def build_versioned_regression_dataset(
    input_path: Path,
    output_path: Path,
    excluded_columns=None,
    drop_duplicates: bool = True,
):
    """Build a versioned leakage-free regression dataset without overwriting originals.

    Preserves missing ``Children`` values for in-pipeline ``SimpleImputer``.
    """
    excluded_columns = (
        ["TotalGuests", "IsFamilyBooking"]
        if excluded_columns is None
        else list(excluded_columns)
    )
    df = pd.read_csv(input_path)
    regression_df = prepare_regression_data(
        df,
        excluded_columns=excluded_columns,
        drop_duplicates=drop_duplicates,
    )
    filtered_df = filter_no_duplicates_dataset(regression_df)
    filtered_df = add_days_since_day0(filtered_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_df.to_csv(output_path, index=False)
    return filtered_df


if __name__ == "__main__":
    import sys

    project_dir = Path(__file__).resolve().parent.parent
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    from regression.workflow import DATASET_FEATURE_COLUMNS, DATASET_PATH

    source = DATASET_PATH.with_name("H2_cleaned3_v2.csv")
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}. Run python clean_data.py first.")

    # The versioned cleaner preserves missing Children for fold-local imputation.
    cleaned = pd.read_csv(source)
    dated = add_day_of_booking(add_days_since_day0(filter_no_duplicates_dataset(cleaned)))
    regression_df = add_arrival_features(dated)[[*DATASET_FEATURE_COLUMNS, "ADR"]].drop_duplicates()
    regression_df.to_csv(DATASET_PATH, index=False)
    print(f"Saved {len(regression_df)} bookings to {DATASET_PATH}")
