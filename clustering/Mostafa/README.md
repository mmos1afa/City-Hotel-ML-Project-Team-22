# City Hotel Clustering Pipeline (`clustering/Mostafa/`)

This module implements the complete **unsupervised booking segmentation and anomaly screening pipeline** on `data/cleaned/H2_cleaned3.csv` (**53,273 City Hotel bookings**, `2015–2017`).

```text
H2_cleaned3.csv (53,273 bookings)
  ├── Step 1 (baseline.py)     : Shared 25D Mixed-Type Baseline (K-Means K=5 & DBSCAN min=30, No-PCA vs. PCA=5)
  ├── Step 2A (kmeans_tuned.py): Tuned K-Means Guest Personas (5 behavioral inputs -> clip_yeo_johnson -> PCA=3 -> K=7)
  ├── Step 2B (dbscan_tuned.py): Tuned DBSCAN Outlier Screening (7 unclipped risk inputs, no ADR -> StandardScaler -> eps=1.5393, min=98)
  └── Bundle + Live Inference (main.py -> predict.py -> visuals.py)
```

> **Preserved Experiment Vault:** All historical, superseded, and multi-preprocessor ablation runs (`H2_cleaned2.csv`, 11-feature experiments, 7-preprocessor 42-run Optuna audit, multi-feature-set benchmarks, and 4-model mixed baseline tables) are preserved chronologically in [TESTING_NOTES.md](TESTING_NOTES.md).

---

## How to Run (Copy-Paste Terminal Steps)

Open a terminal in the repository root (`d:\Code\City-Hotel-ML-Project-Team-23`) and run:

### Option A: Run the Complete End-to-End Pipeline (Recommended)
```powershell
python -m clustering.Mostafa.main
```
*(Or directly: `python clustering/Mostafa/main.py` — runs Step 1 Baselines, Step 2A Tuned K-Means, Step 2B Tuned DBSCAN, and exports `artifacts/clustering/models_bundle.joblib`, `0.68 MB`.)*

### Option B: Run Individual Steps & Live Prediction Demos
```powershell
# 1. Step 1: Shared 25D Mixed-Type Baseline (No-PCA vs. PCA=5)
python -m clustering.Mostafa.baseline

# 2. Step 2A: Tuned K-Means + 5%-40% Constrained Optuna + 2015-16->2017 & 10-seed validation
python -m clustering.Mostafa.kmeans_tuned --tune --validate

# 3. Step 2B: Tuned 7D Zero-ADR DBSCAN + 1%-6% Constrained Optuna search
python -m clustering.Mostafa.dbscan_tuned --tune

# 4. Live Prediction + Depth-6 Surrogate Tree Demos across the 2 Tuned models (~5-6 ms warm)
python -m clustering.Mostafa.predict --demo-all

# 5. Test a custom booking live on the Tuned models
python -m clustering.Mostafa.predict --lead-time 120 --weekend-nights 2 --week-nights 3 --adults 2 --children 2 --requests 2

# 6. Regenerate all 11 presentation PNGs and temporal/profiling CSVs in outputs/clustering/
python -m clustering.Mostafa.visuals
```

*(Optional: add `--tune` to `python -m clustering.Mostafa.main --tune` to re-run both Optuna searches before the pipeline executes.)*

---

## 1. Step 1: Shared 25D Mixed-Type Baseline (`No-PCA` vs. `PCA=5`)

The baseline performs a **controlled, apples-to-apples algorithm comparison** by feeding **K-Means** and **DBSCAN** the exact same mixed-type feature space before and after PCA, exposing how sparse binary/one-hot dimensions and dimensionality reduction affect each algorithm differently.

### Design Choices

- **Why these 25 dimensions (`BASELINE_*_FEATURES` in [utils.py](utils.py))?**
  - **4 Numeric (`StandardScaler`):** `LeadTime`, `TotalNights`, `TotalGuests`, `TotalOfSpecialRequests`.
  - **2 Binary (`0/1` passthrough):** `HasWeekend`, `HasFamily`.
  - **3 Categorical (`OneHotEncoder` -> 19 dims):** `MarketSegment`, `Meal`, `ReservedRoomType`.
  - **Rationale:** Zero target/post-booking leakage (`IsCanceled`, `ADR`, `TotalRevenue`, and `AssignedRoomType` are strictly excluded), no raw collinear parts (`StaysInWeekNights`, `StaysInWeekendNights`, `Adults`, `Children`, `DistributionChannel` dropped), and a realistic mix of continuous, binary, and sparse categorical hotel attributes.
- **Why `StandardScaler` + `0/1` passthrough (and not `RobustScaler`, `QuantileTransformer`, or `MinMaxScaler`)?**
  - A baseline should establish an unskewed textbook reference (`mean=0, std=1` on numeric features, bounded `0/1` indicators on binary/one-hot columns) so Step 2 can isolate the exact benefit of domain-specific preprocessing.
  - **`RobustScaler` fails on discrete hotel counts:** It scales by `IQR = Q75 - Q25`; for `TotalGuests`, both quartiles equal `2` (`IQR = 0`), breaking uniform scaling.
  - **`QuantileTransformer` distorts true gaps:** Rank-mapping collapses natural metric differences (e.g., 14-night stays vs. 3-night stays) and creates artificial jumps on zero-heavy discrete counts (`TotalOfSpecialRequests`).
  - **`MinMaxScaler` is crushed by outliers:** Single extreme values (`LeadTime = 629`, `TotalNights = 48`) compress 99% of routine bookings into a tiny band near zero.
  - Standardizing binary/one-hot columns blows up rare categories via huge Z-scores, so leaving indicators as `0/1` prevents rare room/meal levels from dominating Euclidean distances.
- **Why `PCA = 5` (and not `6` or `7`)?**
  On the 25D matrix (`X25`), `PCA=5` is the **exact first component count crossing the standard 80% variance threshold** (`80.45%`) while already capturing **`99.14%`** of the 4 numeric features:

| PC | Individual Var | Cumulative Var | What Enters Here |
|---|---:|---:|---|
| `PC1` | `+24.79%` | `24.79%` | Dominant scaled numeric variance |
| `PC2` | `+19.14%` | `43.93%` | Dominant scaled numeric variance |
| `PC3` | `+15.14%` | `59.07%` | Core scaled numeric variance |
| `PC4` | `+14.81%` | `73.88%` | Last major numeric axis (`< 80%`) |
| **`PC5`** | **`+6.57%`** | **`80.45%`** | **Selected elbow — first cut `>= 80%`, `99.14%` of numeric kept** |
| `PC6` | `+5.09%` | `85.55%` | Diminishing returns — sparse one-hot/binary axes |
| `PC7` | `+3.35%` | `88.90%` | Sparse categorical/binary variance only |
| `PC8` | `+3.14%` | `92.03%` | Sparse categorical/binary variance only |

- **Why these baseline parameters?**
  - **`K = 5`:** Balanced mid-sized baseline partition across 53k bookings without over-fragmenting before tuning.
  - **`min_samples = 30`:** Standard density floor (`>= 2 × d` in reduced spaces) preventing 2–5 row noise islands on 53k bookings.
  - **`eps = 1.25` (No-PCA) & `eps = 0.75` (PCA=5):** Selected from 3-point sweeps (`1.00 / 1.25 / 1.50` in 25D; `0.50 / 0.75 / 1.00` in PCA=5) as the last working setting right before single-cluster collapse.

### Baseline Results (`No-PCA 25D` vs. `PCA=5`)

`PCA=5` filters the 25D feature blocks unequally—keeping **`99.14%`** of scaled numeric variance (`70.26%` of total 25D variance) while pruning **`69.26%`** of binary variance (`5.87%` share) and **`62.31%`** of one-hot categorical variance (`23.87%` share):

| Run ID | Model | Space | Params | Sil | DB | Real Clusters | Noise % | Min–Max % | Cancel Spread | ADR Spread (EUR) | Rev Spread (EUR) |
|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| **`km_nopca_25d`** | **K-Means** | `No-PCA (25D)` | `K=5, n_init=10` | `0.1591` | `1.6695` | `5` | `0.00%` | `9.60%–32.32%` | `20.1%–44.5%` | `96.4–156.6` | `233–795` |
| **`km_pca5`** | **K-Means** | `PCA=5 (80.45%)` | `K=5, n_init=10` | `0.2247` | `1.3471` | `5` | `0.00%` | `10.12%–33.05%` | `20.5%–44.3%` | `96.8–157.3` | `226–776` |
| `db_nopca_eps1.00` | DBSCAN | `No-PCA (25D)` | `eps=1.00, min=30` | `0.1647` | `1.4668` | `93` | `15.63%` | `0.05%–8.37%` | `0.0%–72.7%` | `2.4–197.4` | `5–771` |
| **`db_nopca_eps1.25`** | **DBSCAN** | `No-PCA (25D)` | `eps=1.25, min=30` | `0.0828` | `1.7122` | **`55`** | `7.85%` | `0.06%–18.41%` | `7.3%–68.5%` | `2.7–227.6` | `4–876` |
| `db_nopca_eps1.50` | DBSCAN | `No-PCA (25D)` | `eps=1.50, min=30` | `NaN` | `NaN` | **`1`** | `1.24%` | `98.76%–98.76%` | `30.0%–30.0%` | `110.8–110.8` | `342–342` |
| `db_pca5_eps0.50` | DBSCAN | `PCA=5 (80.45%)` | `eps=0.50, min=30` | `0.1591` | `1.4188` | `19` | `7.83%` | `0.06%–29.16%` | `5.0%–53.7%` | `84.2–196.1` | `117–625` |
| **`db_pca5_eps0.75`** | **DBSCAN** | `PCA=5 (80.45%)` | `eps=0.75, min=30` | `0.1726` | `1.7540` | **`16`** | `2.98%` | `0.06%–29.52%` | `11.8%–54.1%` | `83.7–194.9` | `168–1779` |
| `db_pca5_eps1.00` | DBSCAN | `PCA=5 (80.45%)` | `eps=1.00, min=30` | `0.2354` | `0.7635` | `4` | `1.42%` | `0.09%–98.20%` | `11.4%–30.0%` | `89.1–178.2` | `206–484` |

### PCA Effect & Algorithm Pros/Cons

- **PCA Effect on K-Means (`ARI = 0.9192`):** Dropping ~62–69% of sparse categorical/binary noise boosts geometry (`Sil 0.1591 -> 0.2247`, `DB 1.6695 -> 1.3471`) while keeping nearly identical cluster memberships (`ARI = 0.9192`) and business ranges—proving the sparse one-hot dims mostly added distance noise.
- **PCA Effect on DBSCAN (The $\sqrt{2} = 1.414$ One-Hot Cliff):** Flipping any single one-hot category jumps Euclidean distance by $\sqrt{2} \approx 1.414$. Below `1.414` (`eps=1.25`), 25D DBSCAN shatters into **55 micro-shards** (`Sil=0.0828`, `7.85%` noise); crossing `1.414` (`eps=1.50`) collapses categories into **1 blob (`98.76%`)**. `PCA=5` smooths that cliff (`eps=0.75`: `16` clusters, `2.98%` noise, `Sil=0.1726`), though tiny `0.06%` shards still persist because mixed discrete data is the wrong geometry for DBSCAN.

| Algorithm | Pros on Hotel Data | Cons on Mixed 25D Baseline | Resolution in Step 2 |
|---|---|---|---|
| **K-Means** | Fast `O(n·k·d)` on all 53k rows; 100% coverage; balanced centroids (`9.6%–32.3%`); strong temporal transfer. | Distorted by sparse one-hot dimensions (`Sil=0.159`); sensitive to extreme skew/outliers; forces weird rows into normal segments. | Pure 5D continuous inputs + `Clip(99%) -> Yeo-Johnson -> PCA=3` (**`K=7`, `Sil=0.3601`**). |
| **DBSCAN** | Native `-1` outlier bin; no need to pre-specify `K`; naturally detects irregular/extreme reservations. | Breaks at $\sqrt{2}$ one-hot cliff (`55` shards -> `1` blob collapse); fails when sparse binary/categoricals share one `eps`. | Pivot target to **Anomaly Screening** on 7 unclipped `StandardScaler` risk features, **No PCA** (**`eps=1.5393, min=98`**). |

---

## 2. Step 2A: Tuned K-Means — Everyday Customer Personas (`K=7`, `PCA=3`)

- **Business Target & Algorithm Match:** Assign **100% of routine bookings (`0%` noise)** into balanced, actionable marketing/overbooking personas (`9.78%–18.72%`). K-Means matches this goal because it guarantees full coverage, balanced convex groups, deterministic deployment, and high stability (**10-seed ARI = `0.9953`**, **inertia CV = `0.00058%`**, **80%-subsample ARI = `0.9900`**).
- **Why these 5 Features (`KMEANS_INPUT_FEATURES`):** `LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`.
  - **Zero collinearity:** All five have **VIF = `1.004–1.051`** (`LeadTime 1.042`, `TotalNights 1.045`, `WeekendRatio 1.004`, `TotalGuests 1.051`, `TotalOfSpecialRequests 1.030`).
  - **Strong held-out business drivers:** `TotalGuests` drives `ADR` ($r = +0.488$), `TotalNights` drives `TotalRevenue` ($\rho = +0.853$), and `LeadTime` / `TotalOfSpecialRequests` drive `IsCanceled` ($\rho = +0.216$ / $-0.176$). `WeekendRatio` has near-zero direct outcome correlation (`0.007` / `0.000`) but separates weekday corporate stays from weekend leisure, and an ablation check showed dropping it collapses behavioral DBSCAN balance (`min%` drops `3.20% -> 0.1%–0.7%`).
- **Why `UpperWinsorizer(0.99)` + `Yeo-Johnson` + `PCA=3`?**
  - **99th-percentile clipping:** Prevents extreme multi-week stays and 600-day outliers from pulling squared-Euclidean centroids away from everyday guest segments.
  - **`Yeo-Johnson`:** Handles zeros natively and transforms heavy right skew into symmetric Gaussian-like axes suited to spherical K-Means clusters.
  - **`PCA=3` (`72.52%` total variance):** Compresses the 5 continuous axes cleanly (`WeekendRatio 88.13%`, `TotalOfSpecialRequests 83.14%`, `LeadTime 72.19%`, `TotalNights 64.19%`, `TotalGuests 54.96%`).
- **Constrained Optuna Selection (`5%–40%` cluster-size guardrails):** Searching `PCA in {3, 4, None}` (`>= 70%` variance) and `5 <= K <= 8` maximizing `Sil - 0.15 * max(0, DB - 1.0)` yielded Top-3 candidates `K=6` (`Obj=0.3669`), `K=8` (`Obj=0.3663`), and **`K=7` (`Obj=0.3601`, `Sil=0.3601`, `DB=0.8922`, sizes `9.78%–18.72%`)**. Using zero-leakage held-out profiling strictly as a tie-breaker selected **`K=7`**, because it captures **`22.67%` family share** and **`EUR 579` peak revenue** (`vs. 17.74% / EUR 497` for `K=6`) without `K=8`'s redundant split (`91.74%` vs **`92.46%`** Depth-6 tree fidelity).

### 7 Canonical K-Means Personas (Unscaled Behavioral Means + Held-Out Outcomes)

| Cluster | Canonical Persona | Share | Behavioral Input Profile (Unscaled Mean / Median) | Held-Out Cancel% / ADR / Rev / Channel | Recommended Hotel Action |
|---:|---|---:|---|---|---|
| **0** | **Engaged Short-Horizon Weekend OTA** | `12.76%` | Lead `34.3d` (med `24d`), `3.09` nights, Wknd `0.55`, `1.42` req | `19.6%` / `EUR 116.7` / `EUR 355` / `83.2% OTA` | Upsell dining/late checkout; offer direct-rebooking perk. |
| **1** | **High-ADR Weekday Customizers** | `16.90%` | Lead `79.9d` (med `53d`), `2.41` nights, Wknd `0.00`, `1.40` req | `23.1%` / **`EUR 124.0`** / `EUR 294` / `82.2% OTA` | Protect ADR, fulfill requests early, convert OTA to direct loyalty. |
| **2** | **Premium Extended-Stay Families & Planners** | `15.50%` | Lead `133.8d` (med `122d`), `4.74` nights, `2.48` guests, `1.35` req | `29.3%` / `EUR 123.4` / **`EUR 579`** / **`22.7%` Family** | Bundle multi-night family perks, confirm rooms early, moderate deposit. |
| **3** | **Short-Notice Weekend Solo & Light Stays** | `9.78%` | Lead `19.0d` (med `9d`), Wknd `0.65`, `1.42` guests, `0.20` req | `22.6%` / `EUR 99.1` / `EUR 258` / `7.6% Rep, 27.3% Corp+Dir` | Target with dynamic weekend flash pricing and direct loyalty perks. |
| **4** | **High-Risk Far-Ahead Mixed Stays** | `18.72%` | Lead `111.5d` (med `96d`), `4.46` nights, Wknd `0.40`, `0.02` req | **`46.3%`** / `EUR 105.5` / `EUR 472` / `58.7% OTA` | Require partial/non-refundable deposit or 30-day reconfirmation. |
| **5** | **High-Risk Far-Ahead Weekday Couples** | `13.05%` | Lead `115.8d` (med `89d`), `2.58` nights, Wknd `0.00`, `0.03` req | **`47.6%`** / `EUR 107.1` / `EUR 277` / `54.3% OTA` | Enforce strict deposit terms, overbooking buffer, pre-stay contact. |
| **6** | **Last-Minute Corporate & Repeat Loyalists** | `13.28%` | Lead `10.0d` (med `4d`), `1.35` nights, Wknd `0.00`, `1.43` guests | **`15.4%`** / `EUR 96.1` / `EUR 133` / **`14.3% Rep, 37.5% Corp+Dir`** | Express check-in, corporate rate retention, zero-friction perks. |

*(Held-out profiling spans the 7 `HELDOUT_OUTCOME_FEATURES`: `ADR`, `TotalRevenue`, `IsCanceled`, `HasFamily`, `IsRepeatedGuest`, `BookingChanges`, and `DaysInWaitingList`.)*

---

## 3. Step 2B: Tuned DBSCAN — Operational Anomaly & Outlier Screening (`7D`, `eps=1.5393, min=98`)

- **Business Target & Algorithm Match:** Isolate a small, high-signal **`1%–6%` anomaly audit queue (`-1` noise)** for manual revenue and front-desk review while keeping routine bookings unified. DBSCAN is uniquely suited because `-1` outlier detection is built into its density core vs. border definition, without forcing extreme bookings into normal personas or needing a fixed `K`.
- **Why these 7 Features (`DBSCAN_INPUT_FEATURES` — Zero `ADR` Leakage):** `LeadTime`, `TotalNights`, `TotalGuests`, `Babies`, `BookingChanges`, `DaysInWaitingList`, `PreviousCancellations`. **`ADR` was explicitly removed from DBSCAN inputs** and kept strictly as a held-out outcome so screening targets operational/behavioral anomalies rather than expensive room rates (yet it still captures `Zero-ADR` pricing errors at **`3.03x` lift**).
- **Why Unclipped `StandardScaler` with NO PCA?**
  - **No clipping / No Yeo-Johnson:** Winsorizing or power-transforming tails would shrink the exact multi-sigma anomalies (`DaysInWaitingList`, `PreviousCancellations`, `TotalNights >= 14`, `Babies`) DBSCAN needs to isolate.
  - **No PCA:** Because `Babies`, `DaysInWaitingList`, and `PreviousCancellations` are zero on 98%+ of rows, they carry small global variance and would be discarded into dropped PCs; keeping all 7 unclipped Z-scored axes preserves 100% of every rare-event spike.
- **Constrained Optuna vs. Manual Grid Search:**
  - **Optuna Setup:** Searches `eps in [0.70, 1.55]` and `min_samples_sample in [10, 40]` under strictly unsupervised constraints (`1.0% <= noise_pct <= 6.0%` actionable queue, `2 <= clusters <= 25`, `largest >= 40%`), maximizing mean outlier Z-score distance ratio (`outlier_z_ratio`) plus non-noise Silhouette.
  - **Manual Reference (`eps=1.3000, min=50`):** `19` normal clusters (largest `54.2%`) + `1,630` anomalies (`3.06%`); `186.6x` Waitlist, `50.0x` PrevCancel, `22.8x` Babies.
  - **Optuna Winner (`eps=1.5393, min=98`, Held-Out Rank #2):** **`Sil = 0.3989, DB = 0.9054`**, **`3` normal clusters (`95.49%` main bulk) + `1,236` anomalies (`2.32%`)**, **`99.35%` Depth-6 surrogate fidelity** (beating Manual by keeping 95.5% of normal traffic in one unified core while delivering `4x` stronger Waitlist separation).

### Full-Dataset Anomaly Enrichment & Audit Triggers (`1,236` Flagged vs. `52,037` Normal)

| Metric | Normal Mean (`n=52,037`) | Outlier `-1` Mean (`n=1,236`) | Lift (`Out / Norm`) | Concrete Audit Trigger Rule | Flagged Count | `% of -1` | Cancel % | Mean Revenue (EUR) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `DaysInWaitingList` | `0.055` | `41.650` | **`756.75x`** | Waitlist Block (`Wait > 0`) | `546` | `44.17%` | `35.35%` | `235.86` |
| `PreviousCancellations` | `0.017` | `0.828` | **`48.93x`** | Serial Canceler (`PrevC >= 1`) | `293` | `23.71%` | `38.23%` | `223.80` |
| `Babies` | `0.006` | `0.085` | **`15.40x`** | Chronic Modifier (`Changes >= 3`) | `257` | `20.79%` | `17.51%` | `538.04` |
| `BookingChanges` | `0.214` | `1.405` | **`6.57x`** | Ultra-Long Stay (`Nights >= 14`) | `130` | `10.52%` | **`76.15%`** | **`2,152.82`** |
| `IsRepeatedGuest` *(held-out)* | `2.77%` | `17.48%` | **`6.31x`** | Baby / Extreme Party (`Babies >= 1` or `Guests >= 5`) | `87` | `7.04%` | `24.14%` | `582.64` |
| `IsZeroADR` *(held-out)* | `1.71%` | `5.18%` | **`3.03x`** | Zero-Rate / Pricing Error (`ADR == 0`) | `64` | `5.18%` | `12.50%` | `0.00` |
| `TotalRevenue` *(held-out)* | `EUR 348.43` | `EUR 508.37` | **`1.46x`** | Extreme Advance Hold (`Lead >= 365`) | `42` | `3.40%` | `47.62%` | `204.15` |
| `IsCanceled` *(held-out)* | `29.98%` | `35.19%` | **`1.17x`** | Multi-Factor Rare Combination | `23` | `1.86%` | `39.13%` | `1,321.52` |
| `ADR` *(held-out)* | `EUR 111.62` | `EUR 92.54` | `0.83x` | Extreme High Rate (`ADR >= 250`) | `7` | `0.57%` | `42.86%` | `1,078.43` |

---

## 4. Pre-2017 (`2015–2016`) -> Post-2017 (`Jan–Aug 2017`) Temporal Generalization

All scalers, Winsorizer caps, `PCA`, centroids, and DBSCAN core-sample `kd_tree` lookup (`<= eps`, else `-1`) were fit strictly on **Pre-2017 (`2015–2016`, `n=33,209`)** and evaluated with zero leakage on **unseen `2017` bookings (`Jan–Aug 2017`, `n=20,064`)** ([temporal_all_models_scores.png](../../outputs/clustering/temporal_all_models_scores.png), [temporal_tuned_models_profiling.png](../../outputs/clustering/temporal_tuned_models_profiling.png)):

### All 6 Models: Train (`2015–2016`) vs. Unseen `2017` Scores

| Model | Stage | Silhouette (`Tr -> 2017`) | Davies-Bouldin (`Tr -> 2017`) | Clusters (`Tr -> 17`) | Noise % (`Tr -> 17`) | Largest % (`Tr -> 17`) | 2017 D6 Tree Fidelity |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline K-Means (`No-PCA`) | Baseline | `0.1630 -> 0.1501` | `1.6366 -> 1.6853` | `5 -> 5` | `0.00% -> 0.00%` | `34.51% -> 28.96%` | `94.64%` |
| Baseline DBSCAN (`No-PCA`) | Baseline | `0.1088 -> 0.0815` | `1.6971 -> 1.7324` | `41 -> 41` | `9.81% -> 16.77%` | `19.87% -> 17.55%` | `87.81%` |
| Baseline K-Means (`PCA=5`) | Baseline | `0.2323 -> 0.2040` | `1.3214 -> 1.3924` | `5 -> 5` | `0.00% -> 0.00%` | `34.25% -> 28.85%` | `94.71%` |
| Baseline DBSCAN (`PCA=5`) | Baseline | `0.1805 -> 0.1538` | `1.6786 -> 1.7733` | `15 -> 15` | `3.47% -> 7.92%` | `30.30% -> 27.88%` | `95.28%` |
| **Tuned K-Means (`PCA=3, K=7`)** | **Tuned** | **`0.3506 -> 0.3467`** | **`0.8969 -> 0.9167`** | **`7 -> 7`** | `0.00% -> 0.00%` | `17.94% -> 22.57%` | **`92.59%`** |
| **Tuned DBSCAN (`7D Outliers`)** | **Tuned** | **`0.3756 -> 0.3131`** | **`1.0359 -> 0.6179`** | **`3 -> 3`** | **`3.32% -> 2.36%`** | `94.02% -> 96.79%` | **`98.86%`** |

### Tuned Models Only: Train (`2015–2016`) vs. `2017` Business Profiling

- **Tuned K-Means (`K=7`, Hungarian-aligned IDs, `93.49%` overlap):**
  - Preserves held-out business rank orders across unseen 2017 data (**Cancel $\rho = 0.893$**, **ADR $\rho = 0.893$**, **Revenue $\rho = 0.964$**; `TVD = 8.07%`).
  - `C6: Last-Min Loyalists` stays safest (`15.55% -> 13.24%` cancel; `13.78% -> 17.82%` repeat), `C5: High-Risk Weekday` stays highest-risk (`44.08% -> 50.45%`), and `C2: Extended Families` rises `+7.04 pp` (`15.53% -> 22.57%`, `EUR 548 -> 630` rev) because `2017` contains **January–August peak summer months only** (missing off-peak Sept–Dec).
- **Tuned DBSCAN (`7D` Outliers):**
  - Flags **`1,103` (`3.32%`)** anomalies in Train and **`474` (`2.36%`)** on unseen `2017` bookings while maintaining strong risk separation: **`140.72x` Waitlist** (`584.12x` Tr), **`75.99x` PrevCancel** (`31.16x` Tr), **`60.20x` Babies** (`31.50x` Tr), **`7.83x` BookingChanges** (`6.08x` Tr), **`5.45x` Zero-ADR**, **`5.39x` Repeat**, **`1.69x` Revenue** (`EUR 393.09 -> EUR 664.46`), and **`39.45%` vs `33.92%` Cancel**.

---

## 5. Live Prediction, Module Architecture & Generated Artifacts

`predict.py` exports and queries **one full-dataset bundle** (`artifacts/clustering/models_bundle.joblib`, **`0.68 MB`**, fit on 100% of `53,273` bookings) containing the **2 Tuned models (`tuned_kmeans` and `tuned_dbscan_outliers`)** plus their **Depth-6 Surrogate Decision Trees** (80/20 holdout fidelity: `tuned_kmeans 92.46%`, `tuned_dbscan_outliers 99.35%`). Calling `predict_booking(booking)` compares **Direct Model Assignment vs. Depth-6 Tree Rules** side-by-side in **`5.36–6.58 ms`** warm (`python -m clustering.Mostafa.predict --demo-all`).

| File | Responsibility |
|---|---|
| [`main.py`](main.py) | Self-contained end-to-end orchestrator running Step 1 Baseline -> Step 2A Tuned K-Means -> Step 2B Tuned DBSCAN -> Tuned bundle export. |
| [`utils.py`](utils.py) | Shared feature lists (`BASELINE_*`, `KMEANS_INPUT_FEATURES`, 7D `DBSCAN_INPUT_FEATURES`, 7 `HELDOUT_OUTCOME_FEATURES`), evaluation, unscaled profiling, and Depth-6 tree helpers. |
| [`baseline.py`](baseline.py) | Step 1 Shared 25D Mixed-Type Baseline (`No-PCA` vs. `PCA=5` at `80.45%`) for K-Means and DBSCAN. |
| [`kmeans_tuned.py`](kmeans_tuned.py) | Step 2A Tuned K-Means (`clip_yeo_johnson + PCA=3, K=7`), `KMEANS_PERSONAS`, `5%–40%` Constrained Optuna, and temporal/multi-seed validation. |
| [`dbscan_tuned.py`](dbscan_tuned.py) | Step 2B Tuned DBSCAN (`7D` unclipped `StandardScaler`, `eps=1.5393, min=98`), `1%–6%` Constrained Optuna, and concrete hotel audit-trigger rules. |
| [`predict.py`](predict.py) | Tuned-only full-dataset bundle export (`artifacts/clustering/models_bundle.joblib`) + Direct vs. D6 Tree live inference (`--demo-all`). |
| [`visuals.py`](visuals.py) | Generates all presentation PNGs and temporal/profiling CSVs in `outputs/clustering/`. |
| [`TESTING_NOTES.md`](TESTING_NOTES.md) | Append-only chronological experiment archive (Sections 1–18). |

### Active Output Artifacts (`outputs/clustering/`)
- **Visuals (`.png`):**
  - `baseline_mixed_25d_comparison.png`, `baseline_4model_nopca_vs_pca_comparison.png` *(Step 1 Baselines & 4-model PCA impact)*
  - `pca3_clip_yeo_johnson_kmeans_clusters.png`, `pca3_clip_yeo_johnson_kmeans_profile_summary.png`, `pca3_clip_yeo_johnson_feature_variance.png` *(Step 2A Tuned K-Means clusters, persona profiles & PCA-3 feature loadings)*
  - `stability_and_temporal_validation.png` *(Step 2A 2015–16 -> 2017 alignment + 10-seed & 80%-subsample ARI)*
  - `dbscan_anomaly_clusters_visual.png`, `dbscan_anomaly_screening_summary.png` *(Step 2B Tuned 7D DBSCAN outlier projection, lifts & audit triggers)*
  - `tuned_models_presentation_dashboard.png` *(Executive summary combining Tuned K-Means + Tuned DBSCAN)*
  - `temporal_all_models_scores.png`, `temporal_tuned_models_profiling.png` *(All-6-models 2015–16 -> 2017 generalization + Tuned-only temporal profiling)*
- **Data Tables (`.csv`):** `baseline_4model_nopca_vs_pca_summary.csv`, `cluster_profiles_mean_median.csv`, `manual_vs_optuna_best_runs.csv`, `dbscan_anomaly_normal_vs_outlier.csv`, `dbscan_anomaly_reason_breakdown.csv`, `temporal_all_models_scores.csv`, `temporal_tuned_kmeans_profiling.csv`, `temporal_tuned_dbscan_profiling.csv`.
