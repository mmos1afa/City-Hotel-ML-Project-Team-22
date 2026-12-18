"""Prepare all 25 eligible cancellation predictors using row-local operations."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cleaned" / "H2_cleaned2.csv"
TARGET = "IsCanceled"

ALL_CANDIDATE_FEATURES = [
    "LeadTime",
    "TotalGuests",
    "TotalNights",
    "ArrivalDateMonth",
    "MarketSegment",
    "DistributionChannel",
    "CustomerType",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "Meal",
    "TotalOfSpecialRequests",
    "Agent",
    "Company",
    "Country",
    "DepositType",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "Adults",
    "Children",
    "Babies",
    "StaysInWeekendNights",
    "StaysInWeekNights",
]

# Feature types used by preprocessing and the application.
NUMERIC_FEATURES = [
    "LeadTime", "TotalGuests", "TotalNights",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
]
CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "MarketSegment", "DistributionChannel",
    "CustomerType", "ReservedRoomType", "Meal",
]
BINARY_FEATURES = ["IsRepeatedGuest"]
EXTRA_NUMERIC_FEATURES = ["TotalOfSpecialRequests"]
EXTRA_CATEGORICAL_FEATURES = ["Agent", "Company", "Country", "DepositType"]
ADDITIONAL_NUMERIC_CANDIDATES = [
    "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "Adults", "Children", "Babies", "StaysInWeekendNights", "StaysInWeekNights",
]


def select_classification_features(df):
    """Return all candidates and the binary target; do not fit transformations."""
    needed = (set(ALL_CANDIDATE_FEATURES) - {"TotalGuests", "TotalNights"}) | {TARGET}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f"Missing source columns: {missing}")

    work = df.copy()
    work["TotalGuests"] = work["Adults"] + work["Children"] + work["Babies"]
    work["TotalNights"] = work["StaysInWeekendNights"] + work["StaysInWeekNights"]

    for column in CATEGORICAL_FEATURES + EXTRA_CATEGORICAL_FEATURES:
        work[column] = work[column].astype("string").str.strip().fillna("Unknown").astype(object)
    for column in ADDITIONAL_NUMERIC_CANDIDATES:
        work[column] = pd.to_numeric(work[column], errors="raise")

    return work[ALL_CANDIDATE_FEATURES].copy(), work[TARGET].copy()
