"""Prepare ADR datasets. The command-line path selects the current model columns.

The versioned dataset helper supports experiments with other column sets.
"""

from pathlib import Path

import pandas as pd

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

    """Prepare an experimental table with the recorded ADR in its last column.

    Parameters
    ----------
    df
        Cleaned bookings including ADR and the guest and stay counts.
    excluded_columns
        Extra columns to remove alongside the leakage exclusions.
    drop_duplicates
        If true, remove repeated rows after excluding columns. ADR participates in this
        comparison.

    Returns
    -------
    A new table without zero rates. The command-line workflow below selects its own columns
    and applies the stricter ADR threshold.
    """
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


def filter_invalid_bookings(df):
    """Keep the project's target population. Duplicate removal happens separately."""
    eligible_rate = df["ADR"] > 10
    has_adults = df["Adults"] != 0
    return df.loc[eligible_rate & has_adults].copy()


# Keep the original import available for existing experiments.
filter_no_duplicates_dataset = filter_invalid_bookings


def build_versioned_regression_dataset(
    input_path: Path,
    output_path: Path,
    excluded_columns=None,
    drop_duplicates: bool = True,
):
    """Write a separate experiment dataset with an arrival day index.

    Parameters
    ----------
    input_path
        Path to a cleaned CSV. Missing Children values survive for fold-specific
        imputation.
    output_path
        CSV destination. Choose a separate path to preserve the input.
    excluded_columns
        Extra columns to omit. Defaults to TotalGuests and IsFamilyBooking.
    drop_duplicates
        Whether to remove repeats in prepare_regression_data.

    Returns
    -------
    The table written to output_path. The main script also builds DayofBooking,
    ArrivalMonth and ArrivalSeason for the current model schema.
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
    filtered_df = filter_invalid_bookings(regression_df)
    filtered_df = add_days_since_day0(filtered_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_df.to_csv(output_path, index=False)
    return filtered_df


# Build the current 22-feature dataset from the versioned cleaner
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
    bookings = filter_invalid_bookings(cleaned)
    bookings = add_days_since_day0(bookings)
    bookings = add_day_of_booking(bookings)
    bookings = add_arrival_features(bookings)

    # Two rows may become identical once we remove unused columns.
    saved_columns = [*DATASET_FEATURE_COLUMNS, "ADR"]
    regression_df = bookings[saved_columns].drop_duplicates()
    regression_df.to_csv(DATASET_PATH, index=False)
    print(f"Saved {len(regression_df)} bookings to {DATASET_PATH}")
