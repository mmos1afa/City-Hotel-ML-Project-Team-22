# Predicting the average daily rate

A booking is one row. The 22 input columns (`X`) describe the stay and guest. The answer (`y`) is `ADR`, the recorded average rate per night. We estimate that rate from the booking details available before arrival. The published data may contain later updates, so the benchmark cannot guarantee that every value was present when the booking was created.

## Follow one booking

Suppose a guest arrives on July 11, 2015 and booked four days ahead. [features.py](features.py) counts July 1 as day zero. The arrival is day 10, the booking is day 6, the month is 7 and the season is Summer. These calculations need no prices from other bookings.

```mermaid
flowchart TD
    A[H2.csv] --> B[clean_data.py]
    B --> C[preprocessing.py and features.py]
    C --> D[workflow.py and splitting.py]
    D --> E[Training rows and validation folds]
    D --> F[Reserved test rows]
    E --> G[train_baseline.py]
    E --> H[tuning.py]
    G --> I[test_baseline.py]
    H --> J[blending.py]
    H --> K[test_tuned.py]
    J --> K
    H --> L[residual_learning_baseline.py]
    L --> M[residual_tuning.py]
    E --> N[test_residual.py]
    O[Recorded hybrid settings in models.py] --> N
    F --> I
    F --> K
    F --> N
    I --> P[metrics.py and test tables]
    K --> P
    N --> P
```

Arrows show data or helper dependencies. Each script is a separate command. The residual search reuses the baseline module’s functions and rebuilds the folds. It does not need the baseline report.

## How selection works

1. [preprocessing.py](preprocessing.py) keeps rows with `ADR > 10` and a nonzero adult count. It removes duplicates after selecting the 22 inputs and ADR. [workflow.py](workflow.py) lists the exact columns in `DATASET_FEATURE_COLUMNS`. The filters limit which bookings the results describe.
2. The inputs exclude cancellation and status information, assigned room, booking changes, waiting time and deposit type. The deposit field can reflect payment and stay cost. Separate adult, child and baby counts preserve information a single guest total would hide.
3. [splitting.py](splitting.py) reserves about 20% for testing. With 100 rows and the default random split, each of five practice rounds uses 64 rows to learn and 16 to validate. The other 20 stay reserved.
4. [models.py](models.py) builds a pipeline. Each fold learns numeric medians, scaling, frequent categories and one-hot indicators from its training rows. A fitted pipeline applies those same rules to new bookings.
5. [metrics.py](metrics.py) measures errors. Choose settings with the lowest mean validation MAE. MAE averages absolute misses in ADR units. RMSE gives larger mistakes more weight. R² compares squared error with always guessing the evaluated group’s mean price.

| Strategy | What it checks |
|---|---|
| `random` | Similar historical bookings, shuffled with seed 42. Related rows can appear on both sides. |
| `group` | Generalization across estimated booking groups. Matching groups stay together. |
| `chronological` | Later bookings predicted from earlier ones. The training window grows without splitting a booking day. |

## Two ways to combine models

**Blend.** [blending.py](blending.py) averages three complete prices. Random Forest, Gradient Boosting and XGBoost have weights 1, 1 and 2 respectively. Guesses of 100, 110 and 104 give `(100 + 110 + 2 × 104) / 4 = 104.5`.

**Residual hybrid.** [residual_learning_baseline.py](residual_learning_baseline.py) first predicts ADR with tuned XGBoost. For a training booking priced at 120 and predicted at 110, the forest learns a correction of +10. For a new booking, if XGBoost predicts 110 and the forest estimates +7, the hybrid predicts 117.

- Inner folds generate the first guesses on bookings the corresponding XGBoost fit never saw. The earliest chronological rows have no earlier history and are skipped when teaching the forest.
- Outer folds check the combined prices. Both hybrid versions share the first model. [residual_tuning.py](residual_tuning.py) changes only the correction forest.
- **Check settings before reporting a new run.** The validation scripts load XGBoost settings from the tuning run. [test_residual.py](test_residual.py) uses the fixed `RESIDUAL_HYBRID_TUNED_XGBOOST` and `RESIDUAL_HYBRID_TUNED_FOREST` values in [models.py](models.py). New search results do not automatically replace them. Compare these settings before attributing a test score to a new search.

## Run from the repository root

Prepare the data from `data/precleaned/H2.csv`. These commands regenerate the cleaned and regression CSVs.

```powershell
python -m pip install -r requirements.txt
python clean_data.py
python -m regression.preprocessing
```

Train and compare candidates. The five baselines include an MLP. The four tuned families are Linear Regression, Random Forest, Gradient Boosting and XGBoost.

```powershell
python -m regression.train_baseline
python -m regression.tuning
python -m regression.blending
python -m regression.residual_learning_baseline
python -m regression.residual_tuning
```

After choosing the model using validation results, score the held-out bookings.

```powershell
python -m regression.test_baseline
python -m regression.test_tuned
python -m regression.test_residual
```

For other splits, append `--split-strategy group` or `--split-strategy chronological` to each training, comparison and test command above. Keep the dataset, row order and strategy consistent. The old spelling `python -m regression.residual_tunning` still works.

## Find the results

Default random runs use the paths below. [workflow.py](workflow.py) separates other datasets and split strategies.

| Location | Contents |
|---|---|
| `outputs/regression/random_baseline_cv_results.csv` | Baseline validation scores and fit times |
| `artifacts/regression/baseline/` | Five fitted baseline pipelines |
| `artifacts/regression/tuned/` | Optuna trials, winning settings, fitted models and blend report |
| `artifacts/regression/residual_learning/` | Hybrid validation tables, forest settings and the component models saved by the residual test |
| `outputs/regression/` | `baseline_test_results.csv`, `tuned_test_results.csv` and `residual_test_results.csv` |

The baseline and tuned test scripts load fitted pipelines. The residual test fits the components on training rows before scoring. For hybrid inference, add the XGBoost prediction to **one** forest’s correction.

## Other tools

- [profiling.py](profiling.py) summarizes bookings and draws plots. [openjoblib.py](openjoblib.py) inspects trusted saved models.
- [pca_experiment.py](pca_experiment.py) compares Linear Regression and XGBoost with and without compression retaining 95% of input variance.
- [leakage_experiments.py](leakage_experiments.py) compares fixed models across the three split strategies. It reads holdout scores, so keep it separate from model selection.
- [show_results.py](show_results.py) reads the existing [comparison report](../reports/regression/all_models_comparison.csv). It does not combine new test CSVs. [time_models.py](time_models.py) measures fits and updates the separate existing `outputs/regression/all_models_train_validation_test.csv` table.

## Historical milestone

The original Milestone 1 Linear Regression run used `H2_cleaned3.csv` with a single 80/20 training and validation split and seed 42. It reported MAE 15.19, RMSE 22.91 and R² 0.7070. The current workflow reserves a separate test set and validates across folds, so keep these earlier scores separate.
