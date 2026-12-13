# ADR Regression Leakage Audit & Controlled Evaluation Report

## 1. Executive Summary

This report documents the leakage fixes and controlled evaluation experiments (**E0–E4**) conducted on the City Hotel (`H2.csv`) ADR regression workflow. Original datasets (`H2_cleaned2.csv`, `H2_cleaned3.csv`, `H2_regression_without_duplicates.csv`) and baseline results (**E0**) were preserved intact; all corrected experiments run on versioned datasets (`H2_cleaned3_v2.csv`, `H2_regression_v2.csv`).

---

## 2. Task 1 — `Children` Imputation Leakage Fix

- **Finding:** `clean_data.py` previously computed `df["Children"].median()` across the entire dataset prior to train/test splitting (affecting 4 rows in `H2.csv`).
- **Fix Applied:**
  - Removed global median imputation in `clean_data.py` (`clean_missing_values`, lines 13–41). Missing `Children` values are preserved as `NaN` in `H2_cleaned3_v2.csv` and `H2_regression_v2.csv` (all 4 `NaN` rows survive row filtering).
  - Imputation is now performed exclusively inside the scikit-learn `Pipeline` via `SimpleImputer(strategy="median")` (`regression/models.py`, lines 109–112), fitted independently on each CV training fold and on the final training split.
- **Audit of Other Preprocessing Operations:**
  - `Country` `NaN -> "Unknown"` and `Agent`/`Company` `"NULL" -> "Unknown"`: constant-value replacements (no dataset-level statistics; zero leakage).
  - `remove_zero_guest_bookings`: uses `df["Children"].fillna(0)` only on a temporary sum series without mutating `df["Children"]`.
  - `ADR != 5400`, `ADR != 0`, `ADR > 10`, `Adults != 0`: deterministic row filters (domain validity rules; note `ADR == 5400` was identified during EDA as a single extreme data-entry outlier).
  - `DaysSinceDay0` (`DAY_ZERO = "2015-07-01"`) and `TotalNights`: deterministic row-wise transforms (zero leakage).
  - **Verification:** Covered by unit tests in `tests/test_regression_leakage_guards.py` (`test_clean_missing_values_preserves_children_nans`, `test_in_pipeline_imputer_uses_training_fold_only`).

---

## 3. Task 2 — Near-Duplicate Booking Overlap & Group-Aware Evaluation (E2)

- **Availability of Official Booking-Group ID:** None. `H2.csv` (31 PMS variables) contains no `ReservationID` or `BookingGroupID`. `Agent` and `Company` identify travel agencies / corporate entities, not individual booking parties.
- **Proxy Grouping Key (No `ADR` Used):**
  `PROXY_GROUP_COLUMNS = ["DaysSinceDay0", "LeadTime", "Agent", "Company", "MarketSegment", "DistributionChannel", "CustomerType", "TotalNights"]` (`regression/splitting.py`, lines 26–35).
  Bookings entered on the exact same day (`DaysSinceDay0 - LeadTime`), for the exact same arrival date and stay duration, through the exact same agency/company/segment/channel/customer type represent related or multi-room party bookings. `BookingGroupID` is never passed as a model feature.
- **Group Statistics (`H2_regression_v2.csv`, 50,535 rows, 0 exact duplicates):**
  - **Unique proxy groups:** 42,454
  - **Singleton groups (size 1):** 36,763
  - **Multi-booking groups (size >= 2):** 5,691 groups covering 13,772 rows (**27.25%** of the dataset)
  - **Group size distribution:** size 1 = 36,763; size 2 = 4,489; size 3–5 = 1,063; size 6–10 = 118; size > 10 = 21 (max = 31)
  - **Identical ADR rate among multi-booking groups:** **30.21%** share the exact same ADR across all rooms in the group
  - **Random 80/20 split overlap:** **23.60%** of test rows share a proxy group with the training split
  - **GroupShuffleSplit + GroupKFold overlap:** **0%** (verified by runtime assertions in `regression/splitting.py` lines 199–217 and unit tests in `tests/test_regression_leakage_guards.py`)
- **Optuna & Blending Alignment:** Both `regression/tuning.py` and `regression/blending.py` now accept `--split-strategy {random,group,chronological}` using `make_split_bundle`.

---

## 4. Task 3 — Potential Target Leakage Investigation & Ablation (E4)

| Feature | Booking-Time Availability Assessment | Uncertainty / Risk |
|---|---|---|
| `Country` | Frequently collected at online/OTA booking, but in hotel PMS systems it is often populated or corrected at check-in (ID/passport scan); 24 missing values exist in raw `H2.csv`. | **Unverified** strict booking-time availability in static PMS snapshot. |
| `TotalOfSpecialRequests` | Often entered at booking, but guests can add or modify requests prior to check-in; PMS stores the final count. | **Unverified** — may reflect post-booking updates. |
| `RequiredCarParkingSpaces` | Can be requested at booking or added later/at check-in; PMS stores the final count. | **Unverified** — may reflect post-booking updates. |

Because strict booking-time availability cannot be guaranteed from the static PMS extract, **Experiment E4** ablates all three columns (`ABLATED_UNCERTAIN_COLUMNS`) on the exact E1 random split. Performance barely changes (`Three-model Blend` CV MAE `9.47 -> 9.44`, Test MAE `9.38 -> 9.42`; `Random Forest` improves slightly from Test MAE `8.00 -> 7.81` and Test R² `0.8677 -> 0.8728`), demonstrating that predictive accuracy does not depend on target leakage from these three features.

---

## 5. Task 4 — Chronological Evaluation (E3)

- **Chronological Column:** `DayOfBooking = DaysSinceDay0 - LeadTime` (booking entry date in PMS, matching the booking-time prediction objective). `_DayOfBooking` is used strictly for ordering/splitting and is excluded from model features.
- **Train / Test Boundary (`max(train.DayOfBooking) < min(test.DayOfBooking)`):**
  - **Training set:** `2014-10-17` to `2017-02-01` (**40,336** samples)
  - **Test set:** `2017-02-02` to `2017-08-30` (**10,199** samples)
- **Expanding-Window Chronological 5-Fold CV (`max(fold_train) < min(fold_val)` in every fold):**
  - Fold 1: train `2014-10-17`–`2015-12-06` (6,708) | val `2015-12-07`–`2016-02-15` (6,700)
  - Fold 2: train `2014-10-17`–`2016-02-15` (13,408) | val `2016-02-16`–`2016-05-01` (6,697)
  - Fold 3: train `2014-10-17`–`2016-05-01` (20,105) | val `2016-05-02`–`2016-08-22` (6,723)
  - Fold 4: train `2014-10-17`–`2016-08-22` (26,828) | val `2016-08-23`–`2016-11-23` (6,767)
  - Fold 5: train `2014-10-17`–`2016-11-23` (33,595) | val `2016-11-24`–`2017-02-01` (6,741)

---

## 6. Task 6 — Experiment Comparison (E0–E4)

Fixed model configurations (`regression/models.py` defaults + fixed `(0.25, 0.25, 0.50)` blend) were held constant across E1–E4 to isolate each methodological change. Full per-model results are in `reports/regression/leakage_experiments_comparison.csv`.

### Summary Table (Best Single Model: Random Forest & XGBoost, plus Fixed 3-Model Blend)

| Experiment | Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Observations |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **E0** | Original Baseline (Audit, tuned) | 7.66 ± 0.08 | 13.57 ± 0.60 | 0.8808 ± 0.0115 | 7.33 | 12.86 | 0.8967 | Preserved prior tuned baseline (contained global `Children` imputation + random split group/temporal overlap). |
| **E1** | Random Forest (fixed) | 8.25 ± 0.17 | 14.92 ± 0.56 | 0.8564 ± 0.0097 | 8.00 | 14.48 | 0.8677 | In-pipeline `Children` imputation fixes methodological leakage with negligible metric shift (only 4 rows affected). |
| **E1** | XGBoost (fixed) | 9.68 ± 0.15 | 15.18 ± 0.49 | 0.8515 ± 0.0090 | 9.54 | 14.65 | 0.8645 | Fast baseline (0.78 s fit); matches prior random-split behavior. |
| **E1** | Three-model Blend (fixed) | 9.47 ± 0.14 | 14.94 ± 0.48 | 0.8560 ± 0.0084 | 9.38 | 14.57 | 0.8661 | Fixed `(0.25, 0.25, 0.50)` blend reference for E1–E4. |
| **E2** | Random Forest (fixed) | 8.56 ± 0.12 | 15.27 ± 0.66 | 0.8506 ± 0.0117 | 8.38 | 15.09 | 0.8520 | Removing 23.6% group overlap increases Test MAE by +0.38 and drops Test R² by -0.0157. |
| **E2** | XGBoost (fixed) | 9.87 ± 0.12 | 15.49 ± 0.61 | 0.8465 ± 0.0107 | 9.77 | 14.97 | 0.8544 | Consistent +0.23 Test MAE / -0.0101 R² drop under strict group isolation. |
| **E2** | Three-model Blend (fixed) | 9.65 ± 0.11 | 15.23 ± 0.61 | 0.8516 ± 0.0106 | 9.54 | 14.89 | 0.8561 | Confirms modest but real optimism from sibling-booking overlap in random splits. |
| **E3** | Random Forest (fixed) | 13.08 ± 2.03 | 19.13 ± 2.34 | 0.6801 ± 0.0598 | 19.32 | 27.24 | 0.6382 | Large forward-time drop: trees cannot extrapolate future pricing regimes/inflation as well as interpolation. |
| **E3** | XGBoost (fixed) | 12.92 ± 2.02 | 18.49 ± 2.63 | 0.7055 ± 0.0420 | 17.42 | 24.77 | 0.7007 | Best chronological generalization (Test R² = 0.7007, MAE = 17.42) when forecasting 2017 future bookings. |
| **E3** | Three-model Blend (fixed) | 12.47 ± 1.84 | 17.92 ± 2.33 | 0.7218 ± 0.0427 | 18.60 | 25.94 | 0.6719 | Strongest expanding-CV R² (0.7218); Test MAE = 18.60 on future 7-month horizon. |
| **E4** | Random Forest (fixed) | 8.13 ± 0.18 | 14.84 ± 0.58 | 0.8579 ± 0.0100 | 7.81 | 14.20 | 0.8728 | Removing the 3 uncertain features slightly improves RF (-0.19 Test MAE, +0.0051 R²) and speeds up training ~40%. |
| **E4** | XGBoost (fixed) | 9.68 ± 0.11 | 15.20 ± 0.39 | 0.8512 ± 0.0070 | 9.68 | 14.80 | 0.8618 | Virtually unchanged CV MAE (9.68 vs 9.68); tiny +0.14 Test MAE shift. |
| **E4** | Three-model Blend (fixed) | 9.44 ± 0.12 | 14.92 ± 0.44 | 0.8565 ± 0.0076 | 9.42 | 14.59 | 0.8657 | Confirms no reliance on target leakage from `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`, or `Country`. |

---

## 7. Task 7 — Final Leakage Audit

| Audit Check | Previous Status | Current Status | Fix Applied | Evidence (File and Line Number) | Remaining Concerns |
|---|---|---|---|---|---|
| **Test set leakage** | Pass (held-out split) | **Pass** | Final test split is isolated in `make_split_bundle` and evaluated once after fitting on `X_train` only. | `regression/splitting.py:165-261`, `regression/leakage_experiments.py:118-137` | None in code; avoid repeated tuning against test sets. |
| **Ensemble weight leakage** | Pass (fixed weights) | **Pass** | Fixed `(1, 1, 2)` weights evaluated strictly via per-fold OOF predictions on `X_train`; `blending.py` supports group & chronological folds. | `regression/blending.py:98-193`, `regression/leakage_experiments.py:159-174` | If weights are later tuned, use nested CV or a separate validation split. |
| **Target leakage** | Unverified (3 columns) | **Audited & Mitigated** | Post-booking columns excluded; investigated `Country`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces` and ran E4 ablation showing negligible impact. | `regression/preprocessing.py:12-19`, `regression/splitting.py:37-41`, `reports/regression/leakage_experiments_comparison.csv:18-22` | Static PMS snapshot cannot prove whether those 3 columns were entered strictly at booking or updated at check-in; E4 confirms removing them is safe. |
| **Cross-validation leakage** | **Fail** (global `Children` median in `clean_data.py`) | **Pass** | Removed global `Children` median imputation; `SimpleImputer(strategy="median")` + `StandardScaler` + `OneHotEncoder` now fit inside each fold's `Pipeline`. | `clean_data.py:13-41`, `regression/models.py:109-127`, `tests/test_regression_leakage_guards.py:67-79` | `ADR != 5400` was chosen from global EDA (single obvious entry error, documented). |
| **Duplicate/group leakage** | **Fail** (23.6% test rows shared proxy group with train) | **Pass (E2)** | Constructed booking-time proxy group key (excluding `ADR`), implemented `GroupShuffleSplit` + `GroupKFold` with 0-overlap assertions, and added `--split-strategy group` to `tuning.py`/`blending.py`. | `regression/splitting.py:26-35, 190-226`, `regression/tuning.py:48-84`, `tests/test_regression_leakage_guards.py:81-94` | Proxy key is an approximation because `H2.csv` has no official `BookingGroupID`. |
| **Early stopping leakage** | Pass (not used) | **Pass** | No model in `models.py` or `leakage_experiments.py` uses early stopping on test or outer validation folds. | `regression/models.py:56-78`, `regression/leakage_experiments.py:78-137` | If early stopping is added later, use an inner validation split inside `X_train` only. |
| **Validation/test inconsistency** | Moderate (random CV vs real future use) | **Resolved & Documented** | E1, E2, E3, E4 align CV splitter with test splitter (`KFold`/`train_test_split`, `GroupKFold`/`GroupShuffleSplit`, expanding `DayOfBooking` CV/chronological test). | `regression/splitting.py:114-261`, `reports/regression/leakage_experiments_metadata.json:1-123` | E3 test horizon (Feb–Aug 2017, peak summer) has higher ADR variance than earlier folds, explaining Test MAE > CV MAE. |
| **Hyperparameter overfitting** | Low–Moderate (untuned defaults / small Optuna trials) | **Pass (E1–E4 fixed)** | Kept model hyperparameters fixed across E1–E4 to isolate leakage effects; Optuna in `tuning.py` optimizes strictly on training CV folds. | `regression/leakage_experiments.py:92-125`, `regression/tuning.py:86-135` | Running full Optuna tuning under E2/E3 should be logged as a separate experiment. |
| **Temporal leakage** | **Fail** (100% test arrival dates seen in train) | **Pass (E3)** | Implemented strict chronological split & expanding CV by `DayOfBooking` (`max(train) < min(eval)`), verifying zero future-to-past leakage. | `regression/splitting.py:114-162, 228-261`, `tests/test_regression_leakage_guards.py:96-103` | `DaysSinceDay0` does not extrapolate smoothly beyond training horizon for tree models; cyclical seasonality features (month/week sin-cos) could improve E3 in future work. |

---

## 8. Final Trustworthiness Assessment

- **Are the corrected results trustworthy?** **Yes.** All statistical preprocessing is strictly inside fold-isolated pipelines, group overlap is eliminated in E2, temporal ordering is strictly enforced in E3, and uncertain features are verified via E4 ablation.
- **Which prediction scenarios are supported?**
  - **Interpolative / historical rate benchmarking (same operating period, unseen booking groups — E2):** Strongly supported (`Random Forest` Test R² = **0.852**, MAE = **€8.38**; `XGBoost` Test R² = **0.854**, MAE = **€9.77**).
  - **Forward-looking future booking ADR forecasting (unseen future booking dates — E3):** Moderately supported (`XGBoost` Test R² = **0.701**, MAE = **€17.42**; `Three-model Blend` CV R² = **0.722**, Test R² = **0.672**). The gap between E2 (R² ≈ 0.85) and E3 (R² ≈ 0.70) is an honest reflection of temporal distribution shift and pricing drift in 2017 rather than a bug; E0/E1's ~0.87–0.90 R² should **not** be claimed as forward-time forecasting accuracy.
