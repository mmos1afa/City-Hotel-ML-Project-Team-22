"""Leakage-resistant train/test and cross-validation splitting strategies.

Supports:
- Random splitting (``train_test_split`` + ``KFold``)
- Group-aware splitting (``GroupShuffleSplit`` + ``GroupKFold``) using a
  booking-time proxy group key that excludes ``ADR``
- Chronological splitting by ``DayOfBooking = DaysSinceDay0 - LeadTime`` with
  strict calendar-day boundaries (no booking day straddles train/eval)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split

DAY_ZERO = pd.Timestamp("2015-07-01")

# Proxy booking-group key built strictly from booking-time attributes (never ADR).
# Bookings entered on the same day (LeadTime) for the same arrival date
# (DaysSinceDay0), same stay length (TotalNights), and same booking source
# (Agent, Company, MarketSegment, CustomerType) are kept together. Use
# DistributionChannel as well when it is available in the supplied frame.
PROXY_GROUP_COLUMNS = [
    "DaysSinceDay0",
    "LeadTime",
    "Agent",
    "Company",
    "MarketSegment",
    "DistributionChannel",
    "CustomerType",
    "TotalNights",
]

# Columns used in the historical feature-ablation experiment.
ABLATED_UNCERTAIN_COLUMNS = [
    "TotalOfSpecialRequests",
    "RequiredCarParkingSpaces",
    "Country",
]


# Identify bookings that should travel together
def _proxy_group_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in PROXY_GROUP_COLUMNS if c != "DistributionChannel" or c in df.columns]


@dataclass
class SplitBundle:
    strategy: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    cv_folds: list[tuple[np.ndarray, np.ndarray]]
    metadata: dict[str, Any]


def build_booking_group_ids(df: pd.DataFrame) -> pd.Series:
    """Construct integer proxy booking-group IDs without using ``ADR``."""
    stay_columns = {"StaysInWeekendNights", "StaysInWeekNights"}
    if "TotalNights" not in df.columns and stay_columns.issubset(df.columns):
        df = df.assign(TotalNights=df["StaysInWeekendNights"] + df["StaysInWeekNights"])
    columns = _proxy_group_columns(df)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing proxy group columns: {missing}")
    group_ids = df.groupby(columns, dropna=False, sort=True).ngroup()
    group_ids.name = "BookingGroupID"
    return group_ids


def summarize_booking_groups(df: pd.DataFrame, group_ids: pd.Series) -> dict[str, Any]:
    """Return group counts, size distribution, and identical-ADR statistics."""
    sizes = group_ids.value_counts()
    multi = sizes[sizes > 1]
    summary: dict[str, Any] = {
        "proxy_group_columns": _proxy_group_columns(df),
        "total_rows": int(len(df)),
        "unique_groups": int(len(sizes)),
        "singleton_groups": int((sizes == 1).sum()),
        "multi_booking_groups": int(len(multi)),
        "rows_in_multi_booking_groups": int(multi.sum()),
        "pct_rows_in_multi_booking_groups": round(float(multi.sum() / len(df) * 100), 2),
        "size_distribution": {
            "size_1": int((sizes == 1).sum()),
            "size_2": int((sizes == 2).sum()),
            "size_3_to_5": int(((sizes >= 3) & (sizes <= 5)).sum()),
            "size_6_to_10": int(((sizes >= 6) & (sizes <= 10)).sum()),
            "size_gt_10": int((sizes > 10).sum()),
            "max_group_size": int(sizes.max()),
        },
    }
    if "ADR" in df.columns and len(multi) > 0:
        adr_nunique = df.groupby(group_ids)["ADR"].nunique()
        summary["pct_multi_groups_identical_adr"] = round(
            float((adr_nunique.loc[multi.index] == 1).mean() * 100), 2
        )
    return summary


# Build validation windows in booking-date order
def compute_day_of_booking(df: pd.DataFrame) -> pd.Series:
    """Compute booking entry day relative to 2015-07-01: ``DaysSinceDay0 - LeadTime``."""
    return (df["DaysSinceDay0"] - df["LeadTime"]).astype(int)


def day_offset_to_iso(day_offset: int) -> str:
    return (DAY_ZERO + pd.Timedelta(days=int(day_offset))).strftime("%Y-%m-%d")


def make_chronological_cv_folds(
    day_of_booking: pd.Series,
    n_splits: int = 5,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Grow the training history and validate on the next block of booking days.

    Parameters
    ----------
    day_of_booking
        Booking day numbers sorted from earliest to latest. Keep bookings on the same day
        together.
    n_splits
        Number of validation blocks. At least one additional distinct day is needed for the
        initial training history.

    Returns
    -------
    Pairs of training and validation positions, plus dates and row counts per fold. The
    latest training day always precedes the earliest validation day.
    """
    days = day_of_booking.to_numpy()
    if not np.all(days[:-1] <= days[1:]):
        raise ValueError("day_of_booking must be sorted in non-decreasing order.")

    unique_days, day_starts = np.unique(days, return_index=True)
    if n_splits < 1 or len(unique_days) < n_splits + 1:
        raise ValueError("Chronological CV needs at least one more unique booking day than validation folds.")
    # Partition rows into n_splits + 1 contiguous chunks aligned to unique day boundaries
    total = len(days)
    boundaries: list[int] = []
    previous_day_index = 0
    for k in range(1, n_splits + 1):
        target_row = int(round(total * k / (n_splits + 1)))
        target_row = min(target_row, total - 1)
        target_day = int(np.searchsorted(day_starts, target_row, side="right") - 1)
        # Keep an initial training day and reserve enough days for every remaining fold.
        last_boundary_day = len(unique_days) - (n_splits - k) - 1
        previous_day_index = min(max(target_day, previous_day_index + 1), last_boundary_day)
        boundaries.append(int(day_starts[previous_day_index]))

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    fold_info: list[dict[str, Any]] = []
    for fold_index in range(n_splits):
        train_end = boundaries[fold_index]
        val_start = train_end
        val_end = boundaries[fold_index + 1] if fold_index + 1 < n_splits else total
        train_indices = np.arange(0, train_end, dtype=int)
        validation_indices = np.arange(val_start, val_end, dtype=int)

        max_train_day = int(days[train_indices[-1]])
        min_val_day = int(days[validation_indices[0]])
        if max_train_day >= min_val_day:
            raise AssertionError(
                f"Chronological CV boundary violation in fold {fold_index + 1}: "
                f"max_train_day={max_train_day} >= min_val_day={min_val_day}"
            )
        folds.append((train_indices, validation_indices))
        fold_info.append(
            {
                "fold": fold_index + 1,
                "train_samples": int(len(train_indices)),
                "val_samples": int(len(validation_indices)),
                "train_start": day_offset_to_iso(int(days[train_indices[0]])),
                "train_end": day_offset_to_iso(max_train_day),
                "val_start": day_offset_to_iso(min_val_day),
                "val_end": day_offset_to_iso(int(days[validation_indices[-1]])),
            }
        )
    return folds, fold_info


# Apply the selected strategy to the full dataset
def make_split_bundle(
    df: pd.DataFrame,
    strategy: str,
    test_size: float = 0.2,
    n_splits: int = 5,
    random_state: int = 42,
    drop_columns: list[str] | None = None,
    *,
    training_only: bool = False,
) -> SplitBundle | tuple[pd.DataFrame, pd.Series, list[tuple[np.ndarray, np.ndarray]]]:
    """Reserve test bookings before creating validation folds inside training.

    Parameters
    ----------
    df
        Booking table containing the target ADR.
    strategy
        Random splits rows, group keeps related bookings together and chronological
        reserves the latest booking days.
    test_size
        Desired test fraction. Group applies it to groups. Whole-day boundaries may shift
        the chronological fraction.
    n_splits
        Number of validation rounds within the training partition.
    random_state
        Seed for reproducible random and grouped splits.
    drop_columns
        Optional columns to exclude from the model inputs. ADR is always separated.
    training_only
        If true, return the training portion and fold instructions only.

    Returns
    -------
    A SplitBundle or the training-only tuple (X_train, y_train, cv_folds). Fold indices are
    positions within X_train, even after sorting by date.
    """
    drop_columns = list(drop_columns or [])
    feature_columns = [c for c in df.columns if c != "ADR" and c not in drop_columns]

    if strategy == "random":
        train_indices, test_indices = train_test_split(
            np.arange(len(df)), test_size=test_size, random_state=random_state
        )
        train_df = df.iloc[train_indices].reset_index(drop=True)
        X_train, y_train = train_df[feature_columns], train_df["ADR"]
        random_folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_folds = list(random_folds.split(X_train, y_train))
        if training_only:
            return X_train, y_train, cv_folds
        test_df = df.iloc[test_indices].reset_index(drop=True)
        X_test, y_test = test_df[feature_columns], test_df["ADR"]
        metadata = {
            "strategy": "random",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "n_splits": n_splits,
            "random_state": random_state,
            "dropped_columns": drop_columns,
            "n_features": int(X_train.shape[1]),
        }
        return SplitBundle(strategy, X_train, X_test, y_train, y_test, cv_folds, metadata)

    if strategy == "group":
        group_ids = build_booking_group_ids(df)
        group_splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_indices, test_indices = next(group_splitter.split(group_ids, groups=group_ids))

        train_groups = set(group_ids.iloc[train_indices])
        test_groups = set(group_ids.iloc[test_indices])
        if train_groups & test_groups:
            raise AssertionError("Group leakage detected between train and test splits.")

        train_df = df.iloc[train_indices].reset_index(drop=True)
        X_train, y_train = train_df[feature_columns], train_df["ADR"]
        assert "BookingGroupID" not in X_train.columns
        groups_train = group_ids.iloc[train_indices].reset_index(drop=True)

        group_folds = GroupKFold(n_splits=n_splits)
        cv_folds = list(group_folds.split(X_train, y_train, groups=groups_train))
        for fold_index, (fold_train_indices, fold_validation_indices) in enumerate(cv_folds, start=1):
            fold_train_groups = set(groups_train.iloc[fold_train_indices])
            fold_validation_groups = set(groups_train.iloc[fold_validation_indices])
            if fold_train_groups & fold_validation_groups:
                raise AssertionError(
                    f"Group leakage detected in GroupKFold fold {fold_index}."
                )

        if training_only:
            return X_train, y_train, cv_folds
        test_df = df.iloc[test_indices].reset_index(drop=True)
        X_test, y_test = test_df[feature_columns], test_df["ADR"]
        group_summary = summarize_booking_groups(df, group_ids)
        metadata = {
            "strategy": "group",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_unique_groups": int(len(train_groups)),
            "test_unique_groups": int(len(test_groups)),
            "train_test_group_overlap": 0,
            "n_splits": n_splits,
            "random_state": random_state,
            "dropped_columns": drop_columns,
            "n_features": int(X_train.shape[1]),
            "group_summary": group_summary,
        }
        return SplitBundle(strategy, X_train, X_test, y_train, y_test, cv_folds, metadata)

    if strategy == "chronological":
        ordered = df[["DaysSinceDay0", "LeadTime"]].reset_index(drop=True)
        ordered["_DayOfBooking"] = compute_day_of_booking(ordered)
        ordered = ordered.sort_values(
            by=["_DayOfBooking", "DaysSinceDay0"], kind="mergesort"
        )

        days = ordered["_DayOfBooking"].to_numpy()
        target_train_count = int(round(len(ordered) * (1.0 - test_size)))
        cutoff_day = int(days[target_train_count])
        # Put the entire cutoff day in the test set, even if that shifts the ratio.
        split_pos = int(np.searchsorted(days, cutoff_day, side="left"))

        max_train_day = int(days[split_pos - 1])
        min_test_day = cutoff_day
        if max_train_day >= min_test_day:
            raise AssertionError(
                f"Temporal boundary violation: max_train_day={max_train_day} >= min_test_day={min_test_day}"
            )
        cv_folds, fold_info = make_chronological_cv_folds(
            ordered["_DayOfBooking"].iloc[:split_pos], n_splits=n_splits
        )
        positions = ordered.index.to_numpy()
        train_df = df.iloc[positions[:split_pos]].reset_index(drop=True)
        X_train, y_train = train_df[feature_columns], train_df["ADR"]
        assert "_DayOfBooking" not in X_train.columns
        if training_only:
            return X_train, y_train, cv_folds
        test_df = df.iloc[positions[split_pos:]].reset_index(drop=True)
        X_test, y_test = test_df[feature_columns], test_df["ADR"]
        metadata = {
            "strategy": "chronological",
            "chronological_column": "DayOfBooking = DaysSinceDay0 - LeadTime",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_start_date": day_offset_to_iso(int(days[0])),
            "train_end_date": day_offset_to_iso(max_train_day),
            "test_start_date": day_offset_to_iso(min_test_day),
            "test_end_date": day_offset_to_iso(int(days[-1])),
            "n_splits": n_splits,
            "cv_folds": fold_info,
            "dropped_columns": drop_columns,
            "n_features": int(X_train.shape[1]),
        }
        return SplitBundle(strategy, X_train, X_test, y_train, y_test, cv_folds, metadata)

    raise ValueError(f"Unknown split strategy: {strategy}")
