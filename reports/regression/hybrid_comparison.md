# ADR residual hybrid

Linear Regression estimates ADR. XGBoost learns the difference between actual ADR and that estimate on the same training rows. At prediction time, the pipeline adds the predicted difference to the linear estimate. The saved pipeline contains the fitted preprocessor and both fitted regressors.

Hybrid Baseline uses the existing Linear Regression and XGBoost baseline configurations. Hybrid Tuned reads the best parameters for both individual models from the split's `best_hyperparameters.json` and fits a fresh XGBoost regressor on residuals. The individual searches use validation MAE. Each validation fold fits its own preprocessing and both hybrid components.

The random split uses the project's seed of 42 and five shuffled CV folds. The chronological split holds out the newest bookings by booking day (`DaysSinceDay0 - LeadTime`) and uses five expanding CV folds with strict day boundaries. For chronological runs, the individual tuning folds select the boosting tree budget and fits use that budget to avoid a shuffled early-stopping holdout. Random training retains the original early-stopping behavior for the tuned estimators.

## Train and evaluate

Run from the project root with a Python interpreter that has `requirements.txt` installed. Generate the versioned data if it is missing.

```powershell
python -m clean_data
python -c "from pathlib import Path; from regression.preprocessing import build_versioned_regression_dataset; p = Path('data/cleaned'); build_versioned_regression_dataset(p / 'H2_cleaned3_v2.csv', p / 'H2_regression_v2.csv')"
```

```powershell
$dataset = 'data/cleaned/H2_regression_v2.csv'
foreach ($split in 'random', 'chronological') {
    python -m regression.train_baseline --dataset $dataset --split-strategy $split
    python -m regression.tuning --dataset $dataset --split-strategy $split
    python -m regression.evaluation --dataset $dataset --split-strategy $split
}
```

Pass `--models Hybrid` to either training command to fit only that stage's hybrid. For the tuned hybrid this uses the saved individual search results for the same dataset and split. Use `--reuse-parameters` to refit named individual models as well. Pass `--models Hybrid` to evaluation to score both saved hybrids. Run `python -m regression.blending --dataset $dataset --split-strategy <split>` to save the tuned voting ensemble as a standalone artifact. The evaluator can also compute its default-weight predictions from the saved individual models.

The hybrid pipelines are saved as `artifacts/regression/v2/baseline_<split>/hybrid.joblib` and `artifacts/regression/v2/tuned_<split>/hybrid.joblib`. Load either with `joblib.load(path)` and call `.predict(X)` with the same feature columns used in training.

Baseline CV tables and holdout comparison tables and plots are written under `outputs/regression/v2/`. Tuned CV results are written to `tuning_summary.json` in the tuned artifact directory. Mean error is predicted ADR minus actual ADR. Negative values indicate systematic underestimation. The monthly plot groups errors by booking month.

## City Hotel holdout results

Both runs used the same 50,535-row versioned dataset, with median imputation for missing `Children` values inside each training pipeline. The random test set contained 10,107 bookings. The chronological test set covered booking dates from 2017-02-02 through 2017-08-30 and contained 10,199 bookings.

This benchmark used Python 3.13, scikit-learn 1.9.1, and XGBoost 3.4.1. The Optuna searches used five trials each for Linear Regression and XGBoost and two each for Random Forest and Gradient Boosting. Both ensembles used weights of 25%, 25%, and 50% for Random Forest, Gradient Boosting, and XGBoost, respectively. The benchmark excluded the optional MLP baseline.

| Model | Random MAE | Random RMSE | Random R² | Chronological MAE | Chronological RMSE | Chronological R² | Chronological mean error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression Baseline | 17.14 | 23.11 | 0.6629 | 23.87 | 31.15 | 0.5267 | -15.62 |
| Linear Regression Tuned | 17.14 | 23.11 | 0.6629 | 23.87 | 31.15 | 0.5267 | -15.62 |
| Random Forest Baseline | 8.00 | 14.48 | 0.8676 | 19.28 | 27.20 | 0.6393 | -12.93 |
| Random Forest Tuned | 8.00 | 14.48 | 0.8676 | 19.28 | 27.20 | 0.6393 | -12.93 |
| Gradient Boosting Baseline | 13.06 | 18.56 | 0.7826 | 22.91 | 30.50 | 0.5464 | -16.62 |
| Gradient Boosting Tuned | 8.85 | 14.06 | 0.8752 | 16.45 | 23.50 | 0.7306 | -8.40 |
| XGBoost Baseline | 9.54 | 14.65 | 0.8645 | 17.42 | 24.77 | 0.7007 | -10.03 |
| XGBoost Tuned | 8.65 | 13.89 | 0.8782 | 17.41 | 24.52 | 0.7068 | -10.35 |
| Hybrid Baseline | 9.38 | 14.55 | 0.8665 | 16.79 | 23.93 | 0.7207 | -8.57 |
| Hybrid Tuned | 8.48 | 13.71 | 0.8814 | 17.35 | 24.11 | 0.7164 | -8.84 |
| Three-model Blend (Fixed) | 9.38 | 14.57 | 0.8660 | 18.58 | 25.90 | 0.6727 | -12.40 |
| Three-model Blend Tuned | 7.98 | 13.28 | 0.8887 | 17.09 | 24.18 | 0.7147 | -10.51 |

Both hybrids improved chronological holdout MAE, RMSE, and R² relative to their respective standalone XGBoost models and the fixed blend. Mean underprediction fell by about 1.5 ADR units versus standalone XGBoost. For August bookings, Hybrid Baseline reduced the mean shortfall from 14.65 to 0.91 ADR units, and Hybrid Tuned reduced it from 11.44 to 7.11. Both hybrids still underpredicted ADR on average over the full chronological test window. Chronological CV MAE for the tuned hybrid was 12.51, compared with 12.10 for tuned XGBoost. The holdout results were used for reporting.

Tuned Gradient Boosting had the lowest chronological holdout MAE at 16.45. Hybrid Baseline had lower chronological MAE than either blend. The tuned blend had the lowest random holdout MAE at 7.98.
