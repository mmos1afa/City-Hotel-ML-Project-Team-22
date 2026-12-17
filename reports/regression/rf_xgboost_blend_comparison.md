# ADR regression with Random Forest and XGBoost

Both trees predict ADR using the existing feature pipeline. The baseline averages
the two predictions equally. The tuned pair loads the settings saved by the
individual Optuna searches and searches 21 pairs of complementary weights from
0% to 100%. The objective is the mean MAE across the training validation folds.
Exact ties favor the weights closest to an equal blend.

Each model fits its own preprocessing in every training fold. Random CV uses
five shuffled folds with seed 42. Chronological CV uses five expanding folds
with strict booking-day boundaries. The tuned validation row reports the score
used to select the weights. The held-out metrics evaluate the resulting fixed
weights.

## Run the comparison

The benchmark uses Python 3.13 and the versioned regression dataset. Prepare the
dataset if needed.

```powershell
python -m clean_data
python -c "from pathlib import Path; from regression.preprocessing import build_versioned_regression_dataset; p = Path('data/cleaned'); build_versioned_regression_dataset(p / 'H2_cleaned3_v2.csv', p / 'H2_regression_v2.csv')"
```

```powershell
$dataset = 'data/cleaned/H2_regression_v2.csv'
foreach ($split in 'random', 'chronological') {
    python -m regression.train_baseline --dataset $dataset --split-strategy $split
    python -m regression.tuning --dataset $dataset --split-strategy $split
    python -m regression.blending --dataset $dataset --split-strategy $split --stage both --ensemble three --reuse-trained
    python -m regression.evaluation --dataset $dataset --split-strategy $split
}
```

To reuse the saved individual tuning runs and rebuild the blends, run
`python -m regression.blending --dataset $dataset --split-strategy random --stage both --reuse-trained`.
Repeat with the chronological split for the additional experiment. For the
two-model artifacts alone, add `--ensemble rf-xgboost`. Final standalone fits
from matching artifacts can be reused. Validation predictions always come
from fresh fits inside the corresponding folds.

The pair artifacts and weight reports are in
`artifacts/regression/v2/{baseline,tuned}_{random,chronological}/`. The model
file is `rf_xgboost_blend.joblib` and the report is
`rf_xgboost_blend_validation.json`. Load either variant with
`joblib.load(path)` and call `.predict(X)` on the training feature columns.
For an example of inspecting the saved weights, run
`python -m regression.openjoblib artifacts/regression/v2/tuned_random/rf_xgboost_blend.joblib`.

The holdout comparison CSVs and plots are in `outputs/regression/v2/`.
Mean error is predicted ADR minus actual ADR. CV fit time for an ensemble
sums the member fit times within each fold. Final fit time is recorded when
all members are fitted during that run.

## City Hotel benchmark

The 50,535-row versioned dataset produced 10,107 random holdout bookings and
10,199 chronological holdout bookings. The chronological holdout covered booking
dates from 2017-02-02 through 2017-08-30. The individual model settings came from
the saved Optuna runs for each split. Python 3.13, scikit-learn 1.9.1, and
XGBoost 3.4.1 were used for the comparison.

| Split | Variant | RF / XGBoost weights | CV MAE mean ± SD | Holdout MAE | Final fit seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | Baseline | 50% / 50% | 8.5165 ± 0.1359 | 8.3129 | 126.63 |
| Random | Tuned | 60% / 40% | 7.9324 ± 0.1571 | 7.7735 | 131.03 |
| Chronological | Baseline | 50% / 50% | 12.3601 ± 1.8782 | 17.7628 | 105.02 |
| Chronological | Tuned | 25% / 75% | 11.6538 ± 1.7141 | 17.5236 | 110.59 |

The tuned pair reduced random holdout MAE by 0.21 ADR units, about 2.6%, compared
with the previously measured tuned three-model blend MAE of 7.98. Its random
holdout RMSE was 13.53 compared with 13.28 for that blend. The chronological
experiment gives a separate comparison for forward-in-time predictions. The
weight search for each split used training CV, and the holdout comparison was
made after the weights were fixed. [Historical benchmark](hybrid_comparison.md)

The tuned pair had the lowest random CV MAE among the models compared, at
7.9324 versus 8.1098 for the tuned three-model blend. The chronological CV
scores were nearly equal at 11.6538 and 11.6548. On the chronological holdout,
the tuned pair's MAE was 17.52 and the tuned three-model blend's was 17.09.

The chronological MLP reached its existing 500-iteration limit on several fits
and produced convergence warnings. Its configured model was retained. The
earlier hybrid tables and plots are preserved locally in
`outputs/regression/v2/historical_hybrid/`. Archived hybrid Joblib files can
still predict through their compatibility module.

### Random

| Model | CV MAE mean ± SD | Holdout MAE | RMSE | R² | Mean error | Underprediction | CV fit seconds mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression Baseline | 17.24 ± 0.19 | 17.14 | 23.11 | 0.6629 | -0.24 | 48.5% | 12.4 ± 1.6 |
| Random Forest Baseline | 8.25 ± 0.17 | 8.00 | 14.48 | 0.8676 | -0.38 | 45.4% | 284.4 ± 3.9 |
| Gradient Boosting Baseline | 12.86 ± 0.15 | 13.06 | 18.56 | 0.7826 | -0.05 | 44.8% | 297.9 ± 73.7 |
| XGBoost Baseline | 9.68 ± 0.15 | 9.54 | 14.65 | 0.8645 | 0.00 | 47.4% | 10.0 ± 2.0 |
| RF + XGBoost Blend Baseline | 8.52 ± 0.14 | 8.31 | 13.81 | 0.8797 | -0.19 | 47.1% | 294.4 ± 5.0 |
| MLP Regressor Baseline | 12.40 ± 0.18 | 12.32 | 17.83 | 0.7994 | -0.14 | 47.2% | 249.4 ± 54.5 |
| Linear Regression Tuned | 17.24 ± 0.19 | 17.14 | 23.11 | 0.6629 | -0.24 | 48.5% | 12.2 ± 0.7 |
| Random Forest Tuned | 8.25 ± 0.17 | 8.00 | 14.48 | 0.8676 | -0.38 | 45.4% | 284.4 ± 3.9 |
| Gradient Boosting Tuned | 9.13 ± 0.26 | 8.85 | 14.06 | 0.8752 | -0.18 | 48.3% | 344.9 ± 100.3 |
| XGBoost Tuned | 8.71 ± 0.14 | 8.65 | 13.89 | 0.8782 | -0.09 | 48.1% | 14.5 ± 1.1 |
| RF + XGBoost Blend Tuned | 7.93 ± 0.16 | 7.77 | 13.53 | 0.8846 | -0.26 | 47.2% | 298.8 ± 5.0 |
| Three-model Blend (Fixed) | 9.47 ± 0.14 | 9.38 | 14.57 | 0.8660 | -0.10 | 45.7% | 592.2 ± 78.6 |
| Three-model Blend Tuned | 8.11 ± 0.14 | 7.98 | 13.28 | 0.8887 | -0.18 | 48.2% | 643.7 ± 102.4 |

### Chronological

| Model | CV MAE mean ± SD | Holdout MAE | RMSE | R² | Mean error | Underprediction | CV fit seconds mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression Baseline | 18.87 ± 2.67 | 23.87 | 31.15 | 0.5267 | -15.62 | 71.7% | 6.1 ± 4.0 |
| Random Forest Baseline | 13.10 ± 2.04 | 19.28 | 27.20 | 0.6393 | -12.93 | 71.2% | 128.6 ± 97.4 |
| Gradient Boosting Baseline | 14.49 ± 1.79 | 22.91 | 30.50 | 0.5464 | -16.62 | 74.2% | 141.4 ± 86.3 |
| XGBoost Baseline | 12.92 ± 2.02 | 17.42 | 24.77 | 0.7007 | -10.03 | 68.0% | 3.4 ± 1.7 |
| RF + XGBoost Blend Baseline | 12.36 ± 1.88 | 17.76 | 25.14 | 0.6917 | -11.48 | 69.8% | 132.0 ± 99.1 |
| MLP Regressor Baseline | 15.74 ± 2.03 | 25.93 | 34.14 | 0.4315 | -21.20 | 80.1% | 429.4 ± 215.5 |
| Linear Regression Tuned | 18.87 ± 2.67 | 23.87 | 31.15 | 0.5267 | -15.62 | 71.7% | 5.9 ± 3.9 |
| Random Forest Tuned | 13.10 ± 2.04 | 19.28 | 27.20 | 0.6393 | -12.93 | 71.2% | 128.6 ± 97.4 |
| Gradient Boosting Tuned | 13.09 ± 1.65 | 16.45 | 23.50 | 0.7306 | -8.40 | 65.3% | 439.2 ± 227.7 |
| XGBoost Tuned | 11.88 ± 1.75 | 17.41 | 24.52 | 0.7068 | -10.35 | 68.4% | 6.8 ± 3.5 |
| RF + XGBoost Blend Tuned | 11.65 ± 1.71 | 17.52 | 24.65 | 0.7036 | -10.99 | 69.6% | 135.4 ± 100.8 |
| Three-model Blend (Fixed) | 12.47 ± 1.84 | 18.58 | 25.90 | 0.6727 | -12.40 | 70.8% | 273.4 ± 184.3 |
| Three-model Blend Tuned | 11.65 ± 1.66 | 17.09 | 24.18 | 0.7147 | -10.51 | 69.0% | 574.7 ± 326.7 |
