"""Derive booking features from a single row at a time, without using ADR."""

import pandas as pd


def create_regression_features(df):
    """Add stay length, guest count and a flag for children or babies."""
    df = df.copy()

    # Total number of nights
    df["TotalNights"] = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    # The main model keeps separate counts because two adults and an adult
    # with a child have the same total but can pay different rates.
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
ARRIVAL_SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def add_arrival_features(df):
    """Derive calendar features from the scheduled arrival day on each booking."""
    arrival_date = pd.to_datetime(df["DaysSinceDay0"], unit="D", origin=DAY_ZERO)
    month = arrival_date.dt.month.astype("Int64")
    return df.assign(
        ArrivalMonth=month,
        ArrivalSeason=pd.Categorical(
            month.map(ARRIVAL_SEASONS), categories=["Autumn", "Spring", "Summer", "Winter"]
        ),
    )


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


def add_day_of_booking(df):
    """Add DayofBooking = DaysSinceDay0 - LeadTime.

    DaysSinceDay0 is the arrival day counted from 2015-07-01 and LeadTime is
    the number of days between booking and arrival, so DayofBooking is the
    day the booking was made on the same day scale (it can be negative for
    bookings made before 2015-07-01). It is a day index, not a weekday.
    Both inputs are known when the booking is made, and ADR is not used.
    Missing inputs stay missing (no imputation here).
    """
    df = df.copy()
    day_of_booking = df["DaysSinceDay0"] - df["LeadTime"]
    if "DayofBooking" in df.columns:
        existing = df["DayofBooking"]
        same = (existing == day_of_booking) | (
            existing.isna() & day_of_booking.isna()
        )
        if not same.all():
            raise ValueError(
                "Existing DayofBooking does not match DaysSinceDay0 - LeadTime "
                f"in {int((~same).sum())} rows."
            )
        return df
    # Put the new column right after DaysSinceDay0, to keep the file readable
    position = df.columns.get_loc("DaysSinceDay0") + 1
    df.insert(position, "DayofBooking", day_of_booking)
    return df
