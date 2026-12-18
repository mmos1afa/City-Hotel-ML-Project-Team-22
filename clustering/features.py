"""Feature extraction and input preparation for booking models."""

import csv
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
]

BINARY_FEATURES = ["IsRepeatedGuest"]

CATEGORICAL_FEATURES = [
    "Meal",
    "ReservedRoomType",
    "MarketSegment",
    "DistributionChannel",
]

CLUSTERING_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

BASELINE_CATEGORICAL_FEATURES = ["MarketSegment", "Meal", "ReservedRoomType"]
BASELINE_BINARY_FEATURES = ["HasWeekend", "HasFamily"]
BASELINE_NUMERIC_FEATURES = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "TotalOfSpecialRequests",
]

BASELINE_COLUMNS = BASELINE_NUMERIC_FEATURES + BASELINE_BINARY_FEATURES + BASELINE_CATEGORICAL_FEATURES
GMM_COLUMNS = ["LeadTime", "TotalNights", "TotalGuests", "Country"]


def get_feature_config() -> dict:
    """Return the numerical, binary, and categorical features used for clustering."""
    return {
        "numeric": NUMERIC_FEATURES.copy(),
        "binary": BINARY_FEATURES.copy(),
        "categorical": CATEGORICAL_FEATURES.copy(),
    }


def select_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract the selected booking features from the cleaned dataset."""
    return df.loc[:, CLUSTERING_FEATURES].copy()


def select_gmm_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return booking lead time and total stay length for the GMM."""
    return pd.DataFrame(
        {
            "LeadTime": df["LeadTime"],
            "TotalNights": df["StaysInWeekNights"] + df["StaysInWeekendNights"],
        },
        index=df.index,
    )


GMM_SOURCE_COLUMNS = ("LeadTime", "StaysInWeekNights", "StaysInWeekendNights")
GMM_PARTY_COLUMNS = ("Adults", "Children", "Babies")
GMM_HISTORY_COLUMNS = ("IsRepeatedGuest", "PreviousBookingsNotCanceled", "PreviousCancellations")
GMM_NUMERIC_CANDIDATES = ("LeadTime", "TotalNights", *GMM_PARTY_COLUMNS, "TotalGuests", *GMM_HISTORY_COLUMNS)
GMM_CATEGORICAL_CANDIDATES = (
    "MarketSegment", "CustomerType", "DepositType", "Meal", "ReservedRoomType", "DistributionChannel",
)
GMM_CANDIDATE_SOURCE_COLUMNS = (
    *GMM_SOURCE_COLUMNS, *GMM_PARTY_COLUMNS, *GMM_HISTORY_COLUMNS, *GMM_CATEGORICAL_CANDIDATES,
)
GMM_SUBSET_INPUTS = {
    "A": ("LeadTime", "TotalNights"),
    "B": ("LeadTime", "TotalNights", "TotalGuests"),
}
GMM_SUBSET_PROFILE_CATEGORIES = ("MarketSegment", "CustomerType")
GMM_SUBSET_SOURCE_COLUMNS = (
    *GMM_SOURCE_COLUMNS, *GMM_PARTY_COLUMNS, "IsRepeatedGuest", *GMM_SUBSET_PROFILE_CATEGORIES,
)
GMM_SEARCH_SUBSETS = {
    "timing": GMM_SUBSET_INPUTS["A"],
    "party-size": GMM_SUBSET_INPUTS["B"],
    "party-composition": (*GMM_SUBSET_INPUTS["B"], "HasMinor"),
    "repeat-guest": (*GMM_SUBSET_INPUTS["B"], "IsRepeatedGuest"),
    "market": (*GMM_SUBSET_INPUTS["B"], "MarketSegment"),
    "customer-type": (*GMM_SUBSET_INPUTS["B"], "CustomerType"),
    "room-meal": (*GMM_SUBSET_INPUTS["B"], "ReservedRoomType", "Meal"),
    "party-market": (*GMM_SUBSET_INPUTS["B"], "HasMinor", "MarketSegment"),
}
GMM_SEARCH_CATEGORIES = ("MarketSegment", "CustomerType", "ReservedRoomType", "Meal")
GMM_SEARCH_FLAGS = ("HasMinor", "IsRepeatedGuest")


def total_gmm_guests(bookings: pd.DataFrame) -> pd.Series:
    """Sum the party counts while keeping incomplete party sizes missing."""
    return bookings[list(GMM_PARTY_COLUMNS)].sum(axis=1, min_count=len(GMM_PARTY_COLUMNS))


def select_baseline_features(bookings: pd.DataFrame) -> pd.DataFrame:
    """Build the same booking features for both comparison models."""
    features = select_gmm_features(bookings)
    features["TotalGuests"] = total_gmm_guests(bookings)
    features["TotalOfSpecialRequests"] = bookings["TotalOfSpecialRequests"]
    features["HasWeekend"] = bookings["StaysInWeekendNights"].gt(0).astype(int)
    features["HasFamily"] = (bookings["Children"] + bookings["Babies"]).gt(0).astype(int)
    for column in BASELINE_CATEGORICAL_FEATURES:
        features[column] = bookings[column].str.strip()
    return features


def read_booking_row(text, columns):
    try:
        values = next(csv.reader([text], skipinitialspace=True, strict=True))
    except csv.Error as error:
        raise ValueError("Enter a valid comma-separated booking row.") from error
    if len(values) != len(columns):
        raise ValueError(f"Enter {len(columns)} values in this order: " + ", ".join(columns))
    return [value.strip() for value in values]


def checked_counts(frame, columns):
    numbers = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numbers.to_numpy(dtype=float)).all() or (
        (numbers < 0) | (numbers % 1 != 0)
    ).any().any():
        raise ValueError("Booking counts must be nonnegative whole numbers.")
    frame[columns] = numbers.astype(int)


def baseline_inputs(rows):
    if rows.empty:
        raise ValueError("The input must contain at least one booking.")
    try:
        frame = (rows[BASELINE_COLUMNS] if set(BASELINE_COLUMNS) <= set(rows)
                 else select_baseline_features(rows)).copy()
    except KeyError as error:
        raise ValueError(f"The booking CSV is missing required columns: {error}") from error
    checked_counts(frame, BASELINE_NUMERIC_FEATURES + BASELINE_BINARY_FEATURES)
    if not frame[BASELINE_BINARY_FEATURES].isin([0, 1]).all().all():
        raise ValueError("HasWeekend and HasFamily must be 0 or 1.")
    for name in BASELINE_CATEGORICAL_FEATURES:
        frame[name] = frame[name].astype("string").str.strip()
    if frame[BASELINE_CATEGORICAL_FEATURES].fillna("").eq("").any().any():
        raise ValueError("MarketSegment, Meal and ReservedRoomType must have values.")
    return frame[BASELINE_COLUMNS]


def gmm_inputs(rows):
    if rows.empty:
        raise ValueError("The input must contain at least one booking.")
    try:
        frame = rows[GMM_COLUMNS].copy() if set(GMM_COLUMNS) <= set(rows) else select_gmm_features(rows)
        if "TotalGuests" not in frame:
            frame["TotalGuests"] = total_gmm_guests(rows)
            frame["Country"] = rows.Country
    except (KeyError, AttributeError) as error:
        raise ValueError(f"The GMM CSV is missing required columns: {error}") from error
    checked_counts(frame, GMM_COLUMNS[:-1])
    frame["Country"] = frame.Country.astype("string").str.strip().str.upper().fillna("Unknown")
    if frame.TotalGuests.lt(1).any():
        raise ValueError("Every booking needs at least one guest.")
    return frame[GMM_COLUMNS]

def select_gmm_candidate_features(bookings: pd.DataFrame) -> pd.DataFrame:
    """Construct all candidate features for exploratory profiling."""
    features = select_gmm_features(bookings)
    for column in (*GMM_PARTY_COLUMNS, *GMM_HISTORY_COLUMNS, *GMM_CATEGORICAL_CANDIDATES):
        features[column] = bookings[column]
    features["TotalGuests"] = total_gmm_guests(bookings)
    return features[[*GMM_NUMERIC_CANDIDATES, *GMM_CATEGORICAL_CANDIDATES]]


def select_gmm_subset_profiles(bookings: pd.DataFrame) -> pd.DataFrame:
    """Construct the two fit subsets and the accompanying profile-only fields."""
    features = select_gmm_features(bookings)
    features["TotalGuests"] = total_gmm_guests(bookings)
    for column in (*GMM_PARTY_COLUMNS, "IsRepeatedGuest", *GMM_SUBSET_PROFILE_CATEGORIES):
        features[column] = bookings[column]
    minor_count = bookings[["Children", "Babies"]].sum(axis=1, min_count=2)
    features["HasMinor"] = minor_count.gt(0).astype("boolean").where(minor_count.notna())
    return features


# Weekly arrival features

PACE_DAYS = (90, 60, 30, 14, 7, 0)
PREFIX = [f"active_{day}" for day in PACE_DAYS[:3]]
HISTORY_COLUMNS = [f"active_{day}" for day in PACE_DAYS]


def build_weeks(path, *, include_recent_activity=False, include_booking_context=False,
                extra_snapshots=(), observed_weeks_only=False):
    columns = ["ArrivalDateYear","ArrivalDateMonth","ArrivalDateDayOfMonth","LeadTime",
               "IsCanceled","ReservationStatus","ReservationStatusDate"]
    source = path[columns] if isinstance(path, pd.DataFrame) else pd.read_csv(path, usecols=columns)
    if source.empty:
        raise ValueError("The reservation CSV has no bookings.")
    arrival = pd.to_datetime(
        source.ArrivalDateYear.astype(str)+" "+source.ArrivalDateMonth.astype(str).str.strip()
        +" "+source.ArrivalDateDayOfMonth.astype(str),format="%Y %B %d",errors="raise",
    )
    status = source.ReservationStatus.astype("string").str.strip()
    status_date = pd.to_datetime(source.ReservationStatusDate,format="mixed",errors="coerce")
    created = arrival-pd.to_timedelta(source.LeadTime,unit="D")
    monday = arrival-pd.to_timedelta(arrival.dt.day_of_week,unit="D")
    # The starting and ending calendar weeks are dropped because they are incomplete.
    first = monday.min()+pd.Timedelta(days=7)
    last = monday.max()-pd.Timedelta(days=7)
    canceled = source.IsCanceled.eq(1)
    invalid_cancel = canceled & (status_date.isna() | status_date.lt(created))
    canceled_at = status_date.where(canceled & status_date.notna() & status_date.ge(created))
    complete = ~canceled & status.eq("Check-Out") & status_date.notna()
    rows=[]
    week_dates = monday.sort_values().unique() if observed_weeks_only else pd.date_range(first,last,freq="W-MON")
    for week in week_dates:
        belongs=monday.eq(week)
        latest= status_date[belongs & complete].max()
        available=max(week+pd.Timedelta(days=7),latest+pd.Timedelta(days=1)) if pd.notna(latest) else week+pd.Timedelta(days=7)
        row={"week":week,"available":available,"gross":int(belongs.sum()),
             "completed":int((belongs&complete).sum())}
        for horizon in (*PACE_DAYS, *extra_snapshots):
            cutoff=week-pd.Timedelta(days=horizon)
            present=belongs & created.lt(cutoff) & ~invalid_cancel & (canceled_at.isna() | canceled_at.ge(cutoff))
            row[f"active_{horizon}"]=int(present.sum())
        if include_recent_activity:
            cutoff = week - pd.Timedelta(days=30)
            start = cutoff - pd.Timedelta(days=14)
            in_scope = belongs & ~invalid_cancel
            row["recent_new"] = int((in_scope & created.ge(start) & created.lt(cutoff)).sum())
            row["recent_canceled"] = int((in_scope & canceled_at.ge(start) & canceled_at.lt(cutoff)).sum())
            active_at_start = in_scope & created.lt(start) & (canceled_at.isna() | canceled_at.ge(start))
            assert row["active_30"] == int(active_at_start.sum()) + row["recent_new"] - row["recent_canceled"]
        if include_booking_context:
            cutoff = week - pd.Timedelta(days=30)
            in_scope = belongs & ~invalid_cancel
            for days in (7, 30):
                start = cutoff - pd.Timedelta(days=days)
                row[f"new_{days}d"] = int((in_scope & created.ge(start) & created.lt(cutoff)).sum())
                row[f"cancel_{days}d"] = int((in_scope & canceled_at.ge(start) & canceled_at.lt(cutoff)).sum())
            active = in_scope & created.lt(cutoff) & (canceled_at.isna() | canceled_at.ge(cutoff))
            weekend = arrival.dt.day_of_week.isin([4, 5, 6])
            row["weekend_arrival_share"] = (active & weekend).sum() / max(int(active.sum()), 1)
        rows.append(row)
    return pd.DataFrame(rows),{"bookings":len(source),"complete_weeks":len(rows),
        "excluded_canceled_rows_from_snapshots":int(invalid_cancel.sum()),
        "first_arrival":arrival.min().date(),"last_arrival":arrival.max().date()}


@dataclass(frozen=True)
class WeekInput:
    week: pd.Timestamp
    active_90: int
    active_60: int
    active_30: int
    active_14: int | None = None

    def __post_init__(self):
        if pd.isna(self.week) or self.week.day_of_week != 0:
            raise ValueError("Enter the Monday that starts the arrival week.")
        counts = (self.active_90, self.active_60, self.active_30, self.active_14)
        if any(value is not None and (not isinstance(value, (int, np.integer)) or value < 0)
               for value in counts):
            raise ValueError("Booking counts must be nonnegative whole numbers.")

    def as_frame(self):
        return pd.DataFrame([{"week": self.week, **{name: getattr(self, name) for name in PREFIX}}])


def parse_week_date(value):
    try:
        return pd.Timestamp(date.fromisoformat(value.strip()))
    except ValueError as error:
        raise ValueError("Enter the arrival Monday as YYYY-MM-DD.") from error


def parse_week(row, *, require_followup=False):
    fields = [part.strip() for part in row.split(",")]
    if len(fields) not in (4, 5):
        raise ValueError("Enter a date and three counts, followed by the optional 14-day count.")
    if require_followup and len(fields) != 5:
        raise ValueError("For a single-week entry, include the 14-day count after the 30-day count.")
    week = parse_week_date(fields[0])
    try:
        counts = [int(value) for value in fields[1:]]
    except ValueError as error:
        raise ValueError("Booking counts must be nonnegative whole numbers.") from error
    return WeekInput(week, *counts)
