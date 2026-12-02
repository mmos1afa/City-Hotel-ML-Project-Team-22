import pandas as pd

def create_regression_features(df):

    df = df.copy()

    # Total number of nights
    df["TotalNights"] = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    # Total number of guests
    # remove TotalGuests from the regression dataset to avoid mesh shart ytl3 result helwa 2 adults not equal 1 adult + 1 child
    df["TotalGuests"] = (
        df["Adults"]
        + df["Children"]
        + df["Babies"]
    )

    # Identify bookings with children or babies
    df["IsFamilyBooking"] = (
        (df["Children"] + df["Babies"]) > 0
    ).astype(int)

    return df

# Fixed reference date: the first arrival date in the H2 dataset.
# It is a constant (not learned from data), so it cannot leak test information.
DAY_ZERO = "2015-07-01"
ARRIVAL_DATE_COLUMNS = [
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateDayOfMonth",
]


def add_days_since_day0(df):
    """Replace year/month/day-of-month with DaysSinceDay0.

    DaysSinceDay0 = (arrival date - 2015-07-01) in days, so the first
    arrival day is 0 and every later day counts up from there.
    """
    df = df.copy()
    arrival_date = pd.to_datetime(
        df["ArrivalDateYear"].astype(str)
        + "-" + df["ArrivalDateMonth"].astype(str).str.strip()
        + "-" + df["ArrivalDateDayOfMonth"].astype(str),
        format="%Y-%B-%d",
    )
    # Put the new column where the date columns were, to keep the file readable
    position = df.columns.get_loc("ArrivalDateYear")
    df.insert(
        position,
        "DaysSinceDay0",
        (arrival_date - pd.Timestamp(DAY_ZERO)).dt.days,
    )
    return df.drop(columns=ARRIVAL_DATE_COLUMNS)
