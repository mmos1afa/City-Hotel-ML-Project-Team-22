"""Unit tests verifying leakage guards for imputation, group, and chronological splits."""

from pathlib import Path
import sys
import unittest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from clean_data import clean_missing_values
from regression.models import build_regression_pipeline
from regression.splitting import (
    ABLATED_UNCERTAIN_COLUMNS,
    PROXY_GROUP_COLUMNS,
    build_booking_group_ids,
    compute_day_of_booking,
    make_split_bundle,
)


def _make_synthetic_df(n_rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    # Create intentional repeated booking groups across multiple days
    n_groups = n_rows // 2
    days = np.repeat(np.arange(0, n_groups) * 3, 2)
    lead = np.repeat(rng.integers(0, 30, size=n_groups), 2)
    df = pd.DataFrame(
        {
            "LeadTime": lead,
            "DaysSinceDay0": days,
            "ArrivalDateWeekNumber": (days % 52) + 1,
            "StaysInWeekendNights": 1,
            "StaysInWeekNights": 2,
            "Adults": 2,
            "Children": np.where(np.arange(n_rows) % 15 == 0, np.nan, 0.0),
            "Babies": 0,
            "Meal": "BB",
            "Country": np.where(np.arange(n_rows) % 2 == 0, "PRT", "GBR"),
            "MarketSegment": "Online TA",
            "DistributionChannel": "TA/TO",
            "IsRepeatedGuest": 0,
            "PreviousCancellations": 0,
            "PreviousBookingsNotCanceled": 0,
            "ReservedRoomType": "A",
            "DepositType": "No Deposit",
            "Agent": np.repeat(rng.choice(["9", "14", "Unknown"], size=n_groups), 2),
            "Company": "Unknown",
            "CustomerType": "Transient",
            "RequiredCarParkingSpaces": 0,
            "TotalOfSpecialRequests": rng.integers(0, 3, size=n_rows),
            "TotalNights": 3,
            "ADR": rng.uniform(60, 180, size=n_rows),
        }
    )
    return df


class LeakageGuardTests(unittest.TestCase):
    def test_clean_missing_values_preserves_children_nans(self):
        raw = pd.DataFrame(
            {
                "Children": [0.0, np.nan, 2.0],
                "Country": ["PRT", np.nan, "FRA"],
                "Agent": ["9", " NULL ", np.nan],
                "Company": ["NULL", "40", None],
            }
        )
        cleaned = clean_missing_values(raw)
        self.assertEqual(int(cleaned["Children"].isna().sum()), 1)
        self.assertEqual(int(cleaned["Country"].isna().sum()), 0)
        self.assertEqual(cleaned.loc[1, "Country"], "Unknown")
        self.assertEqual(cleaned.loc[1, "Agent"], "Unknown")
        self.assertEqual(cleaned.loc[0, "Company"], "Unknown")

    def test_in_pipeline_imputer_uses_training_fold_only(self):
        df = _make_synthetic_df(60)
        X_train = df.drop(columns=["ADR"]).iloc[:40].copy()
        y_train = df["ADR"].iloc[:40].copy()
        X_test = df.drop(columns=["ADR"]).iloc[40:].copy()
        # Set extreme Children values in X_test; imputer fitted on X_train must ignore them
        X_train["Children"] = [0.0] * 38 + [np.nan, np.nan]
        X_test["Children"] = 999.0

        pipe = build_regression_pipeline(X_train)
        pipe.fit(X_train, y_train)
        num_imputer = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
        num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
        children_idx = num_cols.index("Children")
        self.assertEqual(num_imputer.statistics_[children_idx], 0.0)

    def test_group_split_has_zero_overlap_and_no_group_feature(self):
        df = _make_synthetic_df(120)
        bundle = make_split_bundle(df, strategy="group", test_size=0.2, n_splits=5, random_state=42)
        self.assertNotIn("BookingGroupID", bundle.X_train.columns)
        self.assertNotIn("BookingGroupID", bundle.X_test.columns)
        self.assertEqual(bundle.metadata["train_test_group_overlap"], 0)
        # Recompute proxy groups from X_train / X_test to double-check
        train_keys = set(bundle.X_train[PROXY_GROUP_COLUMNS].itertuples(index=False, name=None))
        test_keys = set(bundle.X_test[PROXY_GROUP_COLUMNS].itertuples(index=False, name=None))
        self.assertEqual(len(train_keys & test_keys), 0)
        for tr_idx, va_idx in bundle.cv_folds:
            f_tr = set(bundle.X_train.iloc[tr_idx][PROXY_GROUP_COLUMNS].itertuples(index=False, name=None))
            f_va = set(bundle.X_train.iloc[va_idx][PROXY_GROUP_COLUMNS].itertuples(index=False, name=None))
            self.assertEqual(len(f_tr & f_va), 0)

    def test_chronological_split_strictly_orders_train_before_eval(self):
        df = _make_synthetic_df(120)
        bundle = make_split_bundle(df, strategy="chronological", test_size=0.2, n_splits=5, random_state=42)
        self.assertNotIn("_DayOfBooking", bundle.X_train.columns)
        tr_days = compute_day_of_booking(bundle.X_train)
        te_days = compute_day_of_booking(bundle.X_test)
        self.assertLess(int(tr_days.max()), int(te_days.min()))
        for tr_idx, va_idx in bundle.cv_folds:
            self.assertLess(int(tr_days.iloc[tr_idx].max()), int(tr_days.iloc[va_idx].min()))

    def test_feature_ablation_drops_exact_three_columns(self):
        df = _make_synthetic_df(60)
        bundle = make_split_bundle(
            df,
            strategy="random",
            drop_columns=ABLATED_UNCERTAIN_COLUMNS,
        )
        for col in ABLATED_UNCERTAIN_COLUMNS:
            self.assertNotIn(col, bundle.X_train.columns)
            self.assertNotIn(col, bundle.X_test.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
