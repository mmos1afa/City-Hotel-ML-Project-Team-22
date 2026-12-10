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
# (Agent, Company, MarketSegment, DistributionChannel, CustomerType) are kept
# together in the same partition.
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

ABLATED_UNCERTAIN_COLUMNS = [
    "TotalOfSpecialRequests",
    "RequiredCarParkingSpaces",
    "Country",
]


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
    missing = [c for c in PROXY_GROUP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing proxy group columns: {missing}")
    group_ids = df.groupby(PROXY_GROUP_COLUMNS, dropna=False, sort=True).ngroup()
    group_ids.name = "BookingGroupID"
    return group_ids


def summarize_booking_groups(df: pd.DataFrame, group_ids: pd.Series) -> dict[str, Any]:
    """Return group counts, size distribution, and identical-ADR statistics."""
    sizes = group_ids.value_counts()
    multi = sizes[sizes > 1]
    summary: dict[str, Any] = {
        "proxy_group_columns": list(PROXY_GROUP_COLUMNS),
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


def compute_day_of_booking(df: pd.DataFrame) -> pd.Series:
    """Compute booking entry day relative to 2015-07-01: ``DaysSinceDay0 - LeadTime``."""
    return (df["DaysSinceDay0"] - df["LeadTime"]).astype(int)


def day_offset_to_iso(day_offset: int) -> str:
    return (DAY_ZERO + pd.Timedelta(days=int(day_offset))).strftime("%Y-%m-%d")


def make_chronological_cv_folds(
    day_of_booking: pd.Series,
    n_splits: int = 5,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Create expanding-window chronological CV folds with strict day boundaries.

    Every fold guarantees ``max(train_days) < min(val_days)`` so no booking day
    (and no future data) ever leaks into an earlier training fold.
    """
    days = day_of_booking.to_numpy()
    if not np.all(days[:-1] <= days[1:]):
        raise ValueError("day_of_booking must be sorted in non-decreasing order.")

    unique_days = np.unique(days)
    # Partition rows into n_splits + 1 contiguous chunks aligned to unique day boundaries
    total = len(days)
    boundaries: list[int] = []
    for k in range(1, n_splits + 1):
        target_idx = int(round(total * k / (n_splits + 1)))
        # Snap to the start of the day at target_idx so no day is split across folds
        boundary_day = days[min(target_idx, total - 1)]
        boundary_pos = int(np.searchsorted(days, boundary_day, side="left"))
        if boundaries and boundary_pos <= boundaries[-1]:
            # Advance to the next distinct day if needed
            next_day_idx = int(np.searchsorted(unique_days, boundary_day, side="right"))
            if next_day_idx >= len(unique_days):
                raise ValueError("Not enough unique booking days for chronological CV.")
            boundary_pos = int(np.searchsorted(days, unique_days[next_day_idx], side="left"))
        boundaries.append(boundary_pos)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    fold_info: list[dict[str, Any]] = []
    for fold_idx in range(n_splits):
        train_end = boundaries[fold_idx]
        val_start = train_end
        val_end = boundaries[fold_idx + 1] if fold_idx + 1 < n_splits else total
        train_indices = np.arange(0, train_end, dtype=int)
        val_indices = np.arange(val_start, val_end, dtype=int)

        max_train_day = int(days[train_indices[-1]])
        min_val_day = int(days[val_indices[0]])
        if max_train_day >= min_val_day:
            raise AssertionError(
                f"Chronological CV boundary violation in fold {fold_idx + 1}: "
                f"max_train_day={max_train_day} >= min_val_day={min_val_day}"
            )
        folds.append((train_indices, val_indices))
        fold_info.append(
            {
                "fold": fold_idx + 1,
                "train_samples": int(len(train_indices)),
                "val_samples": int(len(val_indices)),
                "train_start": day_offset_to_iso(int(days[train_indices[0]])),
                "train_end": day_offset_to_iso(max_train_day),
                "val_start": day_offset_to_iso(min_val_day),
                "val_end": day_offset_to_iso(int(days[val_indices[-1]])),
            }
        )
    return folds, fold_info


def make_split_bundle(
    df: pd.DataFrame,
    strategy: str,
    test_size: float = 0.2,
    n_splits: int = 5,
    random_state: int = 42,
    drop_columns: list[str] | None = None,
) -> SplitBundle:
    """Create a leakage-checked train/test split and CV folds for a strategy."""
    drop_columns = list(drop_columns or [])
    feature_columns = [c for c in df.columns if c != "ADR" and c not in drop_columns]

    if strategy == "random":
        X = df[feature_columns].copy()
        y = df["ADR"].copy()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_folds = list(kf.split(X_train, y_train))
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
        group_summary = summarize_booking_groups(df, group_ids)
        X = df[feature_columns].copy()
        y = df["ADR"].copy()
        assert "BookingGroupID" not in X.columns

        gss = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(gss.split(X, y, groups=group_ids))

        train_groups = set(group_ids.iloc[train_idx])
        test_groups = set(group_ids.iloc[test_idx])
        if train_groups & test_groups:
            raise AssertionError("Group leakage detected between train and test splits.")

        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)
        groups_train = group_ids.iloc[train_idx].reset_index(drop=True)

        gkf = GroupKFold(n_splits=n_splits)
        cv_folds = list(gkf.split(X_train, y_train, groups=groups_train))
        for fold_idx, (f_tr, f_va) in enumerate(cv_folds, start=1):
            if set(groups_train.iloc[f_tr]) & set(groups_train.iloc[f_va]):
                raise AssertionError(
                    f"Group leakage detected in GroupKFold fold {fold_idx}."
                )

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
        ordered = df.copy()
        ordered["_DayOfBooking"] = compute_day_of_booking(ordered)
        ordered = ordered.sort_values(
            by=["_DayOfBooking", "DaysSinceDay0"], kind="mergesort"
        ).reset_index(drop=True)

        days = ordered["_DayOfBooking"].to_numpy()
        target_train_count = int(round(len(ordered) * (1.0 - test_size)))
        cutoff_day = int(days[target_train_count])
        split_pos = int(np.searchsorted(days, cutoff_day, side="left"))

        train_df = ordered.iloc[:split_pos].reset_index(drop=True)
        test_df = ordered.iloc[split_pos:].reset_index(drop=True)

        max_train_day = int(train_df["_DayOfBooking"].max())
        min_test_day = int(test_df["_DayOfBooking"].min())
        if max_train_day >= min_test_day:
            raise AssertionError(
                f"Temporal boundary violation: max_train_day={max_train_day} >= min_test_day={min_test_day}"
            )

        cv_folds, fold_info = make_chronological_cv_folds(
            train_df["_DayOfBooking"], n_splits=n_splits
        )

        X_train = train_df[feature_columns].copy()
        X_test = test_df[feature_columns].copy()
        y_train = train_df["ADR"].copy()
        y_test = test_df["ADR"].copy()
        assert "_DayOfBooking" not in X_train.columns

        metadata = {
            "strategy": "chronological",
            "chronological_column": "DayOfBooking = DaysSinceDay0 - LeadTime",
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_start_date": day_offset_to_iso(int(train_df["_DayOfBooking"].min())),
            "train_end_date": day_offset_to_iso(max_train_day),
            "test_start_date": day_offset_to_iso(min_test_day),
            "test_end_date": day_offset_to_iso(int(test_df["_DayOfBooking"].max())),
            "n_splits": n_splits,
            "cv_folds": fold_info,
            "dropped_columns": drop_columns,
            "n_features": int(X_train.shape[1]),
        }
        return SplitBundle(strategy, X_train, X_test, y_train, y_test, cv_folds, metadata)

    raise ValueError(f"Unknown split strategy: {strategy}")
