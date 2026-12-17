# ADR benchmark with XGBoost and Random Forest residual learning

XGBoost predicts ADR. For each of five inner folds it fits a fresh
preprocessing pipeline and predicts the held-out bookings. Random Forest
trains a fresh pipeline on actual ADR minus those out-of-fold predictions.
The final XGBoost pipeline refits on the full training partition. The saved
model adds the forest's predicted correction to XGBoost's ADR prediction.

The baseline uses the existing default XGBoost and Random Forest settings.
The tuned version uses the saved Optuna settings for the same dataset and
split and performs no hybrid-specific hyperparameter search. Tuned random
XGBoost uses early stopping inside the inner training folds. Its final
refit uses all available training rows and the median tree count selected
by those folds. Chronological fits use the fixed configured tree budget.

Outer cross-validation uses five folds and evaluates the complete hybrid.
Each outer training fold generates its own inner folds and residual targets.
Random folds use seed 42. Chronological folds expand by booking day and omit
the initial training window from the forest targets because those rows lack
out-of-fold predictions. The final holdout is used for reporting after each
configuration is fixed.

## Run and inspect

Prepare the versioned dataset if needed.

```powershell
python -m clean_data
python -c "from pathlib import Path; from regression.preprocessing import build_versioned_regression_dataset; p = Path('data/cleaned'); build_versioned_regression_dataset(p / 'H2_cleaned3_v2.csv', p / 'H2_regression_v2.csv')"
```

Run the hybrid-only benchmark when matching tuned settings and standalone
artifacts are already available.

```powershell
$dataset = 'data/cleaned/H2_regression_v2.csv'
$model = 'XGBoost + RF Residual Hybrid'
foreach ($split in 'random', 'chronological') {
    python -m regression.train_baseline --dataset $dataset --split-strategy $split --models $model
    python -m regression.tuning --dataset $dataset --split-strategy $split --models $model
    python -m regression.evaluation --dataset $dataset --split-strategy $split
}
python -m unittest discover -s tests
```

For a fresh full benchmark, omit `--models $model` in both training
commands and run `python -m regression.blending --dataset $dataset --split-strategy $split --stage both --reuse-trained`
before evaluation in each split.

The new model and validation report are named
`xgboost_rf_residual_hybrid.joblib` and `xgboost_rf_residual_validation.json`.
Find them under `artifacts/regression/v2/{baseline,tuned}_{random,chronological}/`.
Load the Joblib file and call `.predict(X)` on the training feature columns.
`python -m regression.openjoblib artifacts/regression/v2/tuned_random/xgboost_rf_residual_hybrid.joblib`
shows the refit tree count and residual training coverage.

Holdout CSVs and plots are written to `outputs/regression/v2/`. Mean error
means predicted ADR minus actual ADR. CV fit times include generating the
inner predictions, fitting the forest, and refitting XGBoost. Previous
weighted-blend outputs are archived under
`outputs/regression/v2/historical_rf_xgboost_blend/`. The historical weighted
and Linear Regression residual Joblib classes remain available for inference.

## Benchmark setup and validation

The benchmark uses the 50,535-row versioned City Hotel dataset. The random
holdout contains 10,107 rows, and the chronological holdout contains 10,199 rows
booked from 2017-02-02 through 2017-08-30. Both hybrids were trained and validated
from scratch. The standalone models and three-model blends use their existing
artifacts and CV reports for the same dataset and split.

All 28 unit tests passed. A first chronological CLI smoke fixture had fewer
than six distinct booking days in its earliest outer training fold. Five
strict inner folds require at least six days in every outer training partition.
The smoke run passed with a fixture that met this requirement. The revised
day-boundary handling gives identical holdout and nested fold positions on
the benchmark dataset.

A training-only timing check found that sparse storage changed Random Forest
predictions. The benchmark uses the existing dense representation.

## Historical reference

These results came from the previous, weighted Random Forest + XGBoost
benchmark on the same dataset and splits.

| Retired model | Random CV MAE ± SD | Random holdout MAE | Chronological CV MAE ± SD | Chronological holdout MAE |
| --- | ---: | ---: | ---: | ---: |
| Two-model weighted blend, baseline | 8.5165 ± 0.1359 | 8.3129 | 12.3601 ± 1.8782 | 17.7628 |
| Two-model weighted blend, tuned | 7.9324 ± 0.1571 | 7.7735 | 11.6538 ± 1.7141 | 17.5236 |

## Random findings

The baseline hybrid achieved 7.9800 CV MAE and 7.7122 holdout MAE, compared
with 9.6812 and 9.5413 for baseline XGBoost. Its holdout MAE was lower than
the historical tuned weighted blend's 7.7735. The historical blend had the
lower CV MAE at 7.9324.

The tuned hybrid's CV MAE of 8.3730 improved on tuned standalone XGBoost's
8.7099. Random CV favored the baseline hybrid among the currently active
models, ahead of the tuned three-model blend at 8.1098.

The tuned hybrid's random holdout MAE was 8.1047, compared with 8.6473 for
tuned XGBoost and 7.7735 for the historical tuned weighted blend.

| Model | CV MAE mean ± SD | Holdout MAE | RMSE | R² | Mean error | Underprediction | CV fit seconds mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression Baseline | 17.24 ± 0.19 | 17.14 | 23.11 | 0.6629 | -0.24 | 48.5% | 12.4 ± 1.6 |
| Random Forest Baseline | 8.25 ± 0.17 | 8.00 | 14.48 | 0.8676 | -0.38 | 45.4% | 284.4 ± 3.9 |
| Gradient Boosting Baseline | 12.86 ± 0.15 | 13.06 | 18.56 | 0.7826 | -0.05 | 44.8% | 297.9 ± 73.7 |
| XGBoost Baseline | 9.68 ± 0.15 | 9.54 | 14.65 | 0.8645 | 0.00 | 47.4% | 10.0 ± 2.0 |
| XGBoost + RF Residual Hybrid Baseline | 7.98 ± 0.16 | 7.71 | 13.14 | 0.8910 | -0.07 | 47.9% | 1789.6 ± 51.8 |
| MLP Regressor Baseline | 12.40 ± 0.18 | 12.32 | 17.83 | 0.7994 | -0.14 | 47.2% | 249.4 ± 54.5 |
| Linear Regression Tuned | 17.24 ± 0.19 | 17.14 | 23.11 | 0.6629 | -0.24 | 48.5% | 12.2 ± 0.7 |
| Random Forest Tuned | 8.25 ± 0.17 | 8.00 | 14.48 | 0.8676 | -0.38 | 45.4% | 284.4 ± 3.9 |
| Gradient Boosting Tuned | 9.13 ± 0.26 | 8.85 | 14.06 | 0.8752 | -0.18 | 48.3% | 344.9 ± 100.3 |
| XGBoost Tuned | 8.71 ± 0.14 | 8.65 | 13.89 | 0.8782 | -0.09 | 48.1% | 14.5 ± 1.1 |
| XGBoost + RF Residual Hybrid Tuned | 8.37 ± 0.13 | 8.10 | 13.60 | 0.8832 | -0.14 | 49.0% | 2549.5 ± 53.6 |
| Three-model Blend (Fixed) | 9.47 ± 0.14 | 9.38 | 14.57 | 0.8660 | -0.10 | 45.7% | 592.2 ± 78.6 |
| Three-model Blend Tuned | 8.11 ± 0.14 | 7.98 | 13.28 | 0.8887 | -0.18 | 48.2% | 643.7 ± 102.4 |

## Chronological findings

Both final hybrid variants generated residual targets for 33,628 of the
40,336 training rows. The remaining 6,708 rows formed the initial training
window. The tuned hybrid's chronological holdout MAE was 17.92 versus 17.41
for tuned standalone XGBoost and 17.52 for the historical weighted blend.
Its mean error moved toward zero from −10.35 to −9.53 ADR units relative
to standalone XGBoost, while its RMSE rose from 24.52 to 25.70.

| Model | CV MAE mean ± SD | Holdout MAE | RMSE | R² | Mean error | Underprediction | CV fit seconds mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression Baseline | 18.87 ± 2.67 | 23.87 | 31.15 | 0.5267 | -15.62 | 71.7% | 6.1 ± 4.0 |
| Random Forest Baseline | 13.10 ± 2.04 | 19.28 | 27.20 | 0.6393 | -12.93 | 71.2% | 128.6 ± 97.4 |
| Gradient Boosting Baseline | 14.49 ± 1.79 | 22.91 | 30.50 | 0.5464 | -16.62 | 74.2% | 141.4 ± 86.3 |
| XGBoost Baseline | 12.92 ± 2.02 | 17.42 | 24.77 | 0.7007 | -10.03 | 68.0% | 3.4 ± 1.7 |
| XGBoost + RF Residual Hybrid Baseline | 16.40 ± 5.21 | 22.05 | 30.02 | 0.5604 | -13.81 | 70.2% | 128.3 ± 71.5 |
| MLP Regressor Baseline | 15.74 ± 2.03 | 25.93 | 34.14 | 0.4315 | -21.20 | 80.1% | 429.4 ± 215.5 |
| Linear Regression Tuned | 18.87 ± 2.67 | 23.87 | 31.15 | 0.5267 | -15.62 | 71.7% | 5.9 ± 3.9 |
| Random Forest Tuned | 13.10 ± 2.04 | 19.28 | 27.20 | 0.6393 | -12.93 | 71.2% | 128.6 ± 97.4 |
| Gradient Boosting Tuned | 13.09 ± 1.65 | 16.45 | 23.50 | 0.7306 | -8.40 | 65.3% | 439.2 ± 227.7 |
| XGBoost Tuned | 11.88 ± 1.75 | 17.41 | 24.52 | 0.7068 | -10.35 | 68.4% | 6.8 ± 3.5 |
| XGBoost + RF Residual Hybrid Tuned | 14.95 ± 3.69 | 17.92 | 25.70 | 0.6779 | -9.53 | 65.1% | 139.7 ± 76.1 |
| Three-model Blend (Fixed) | 12.47 ± 1.84 | 18.58 | 25.90 | 0.6727 | -12.40 | 70.8% | 273.4 ± 184.3 |
| Three-model Blend Tuned | 11.65 ± 1.66 | 17.09 | 24.18 | 0.7147 | -10.51 | 69.0% | 574.7 ± 326.7 |

## Training coverage and final fit time

| Split | Variant | Rows used for residuals | XGBoost refit trees | Final fit seconds |
| --- | --- | ---: | ---: | ---: |
| Random | Baseline | 40,428 / 40,428 | 100 | 618.88 |
| Random | Tuned | 40,428 / 40,428 | 279 | 477.20 |
| Chronological | Baseline | 33,628 / 40,336 | 100 | 81.53 |
| Chronological | Tuned | 33,628 / 40,336 | 400 | 121.60 |

The random baseline and tuned hybrid outer folds averaged 29.8 and 42.5
minutes of fitting per fold, respectively. Nested CV fits five inner XGBoost
models in each outer fold before fitting the residual forest and refitting
XGBoost. The comparison CSVs contain the full CV metric means, standard
deviations, and available fit-time fields.
