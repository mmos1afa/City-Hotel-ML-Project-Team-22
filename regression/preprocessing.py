
import pandas as pd
from pathlib import Path

try:
    from .features import (
        add_day_of_booking,
        add_days_since_day0,
        create_regression_features,
    )
except ImportError:
    from features import (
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
    "DaysInWaitingList"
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


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data" / "cleaned"

    datasets = [
        (
            "H2_cleaned3.csv",
            "H2_regression_without_duplicates.csv",
            [
                "TotalGuests",
                "IsFamilyBooking",
                "TotalNights",
                "ArrivalDateWeekNumber",
                "DistributionChannel",
            ],
            True,
        )
    ]

    for input_name, output_name, excluded_columns, drop_duplicates in datasets:

        # Load cleaned dataset
        df = pd.read_csv(data_dir / input_name)

        # Prepare regression dataset
        regression_df = prepare_regression_data(
            df,
            excluded_columns,
            drop_duplicates=drop_duplicates,
        )

        # Save to a separate CSV
        output_path = data_dir / output_name
        regression_df.to_csv(output_path, index=False)

        print(f"\n===== {output_name} =====")
        print("Total rows:", len(regression_df))
        print("Total columns:", regression_df.shape[1])

        print("New features:",
              [feature for feature in
               ["TotalNights", "TotalGuests", "IsFamilyBooking"]
               if feature not in excluded_columns])

    
        print("Saved successfully to:", output_path)

    # Requested filter: apply only to H2_regression_without_duplicates.csv.
    no_duplicates_path = data_dir / "H2_regression_without_duplicates.csv"
    no_duplicates_df = pd.read_csv(no_duplicates_path)
    filtered_df = filter_no_duplicates_dataset(no_duplicates_df)
    # Replace ArrivalDateYear/Month/DayOfMonth with DaysSinceDay0
    filtered_df = add_days_since_day0(filtered_df)
    # Booking day on the same scale: DayofBooking = DaysSinceDay0 - LeadTime
    filtered_df = add_day_of_booking(filtered_df)
    filtered_df.to_csv(no_duplicates_path, index=False)

    print("\n===== Requested no-duplicates filters =====")
    print("Removed rows:", len(no_duplicates_df) - len(filtered_df))
    print("Rows remaining:", len(filtered_df))
    print("Saved filtered dataset to:", no_duplicates_path)
