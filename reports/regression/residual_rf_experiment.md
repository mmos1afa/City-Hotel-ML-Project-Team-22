# Residual Hybrid Optimized RF

This experiment uses the baseline hybrid's XGBoost to predict ADR. Optuna
searches only the forest that predicts the correction. Its objective is the
mean outer-fold MAE of the combined ADR prediction.

Each outer training fold generates its own inner XGBoost out-of-fold
predictions and residuals. The forest preprocessor is fitted on the rows
with residual targets. The full-fold XGBoost predictor and both sets of
preprocessed forest features are prepared once per outer fold. Subsequent
trials reuse that cache and fit a fresh forest for each candidate and fold.
Chronological folds preserve strict booking-day boundaries and omit rows
without inner out-of-fold predictions from residual training.

The first five forest parameters use the existing standalone search ranges.
The study adds a bootstrap switch and searches full or partial sampling
when bootstrap is enabled. The standalone baseline and split-specific tuned
settings are enqueued first. Identical settings share one trial credited
to both sources. The default budget is 30 trials and the seed is 42.

| Parameter | Search values |
| --- | --- |
| `n_estimators` | 100–700 in increments of 100 |
| `max_depth` | Unlimited, 10, 20, 30 |
| `min_samples_split` | Integers 2–10 |
| `min_samples_leaf` | Integers 1–5 |
| `max_features` | `sqrt`, `log2`, all features |
| `bootstrap` | Enabled or disabled |
| `max_samples` | Full-size bootstrap or fractions 0.50, 0.65, 0.80, 0.90 when enabled |

## Run the experiment

Run from the repository root with the cleaned versioned data and saved
standalone Random Forest settings. The dataset preparation commands are in
the [prior residual-hybrid report](xgboost_rf_residual_comparison.md).

```powershell
python -m regression.tune_residual_rf --dataset data/cleaned/H2_regression_v2.csv --split-strategy random --trials 30
python -m regression.tune_residual_rf --dataset data/cleaned/H2_regression_v2.csv --split-strategy chronological --trials 30
python -m unittest discover -s tests
```

Use `--jobs` for the number of parallel outer folds and `--forest-jobs`
for the tree threads per fold. The experiment has its own command and output
directory. It refuses to overwrite a previous run for the same dataset and
split. Select the trial budget before starting because the chosen model is
refit once and scored on the final holdout once.

On the versioned data, outputs are under
`outputs/regression/residual_rf_experiment/v2/{random,chronological}/`.

| Output | Contents |
| --- | --- |
| `residual_rf_best_hyperparameters.json` | Selected Random Forest settings |
| `residual_rf_optuna_results.csv` | Trial parameters and combined-ADR CV metrics |
| `residual_hybrid_optimized_rf.joblib` | Fitted XGBoost and residual Random Forest pipelines |
| `residual_rf_comparison.csv` | Historical references, experimental CV and holdout metrics, and timings |

Load the artifact with `joblib.load(path)` and call `.predict(X)`. The
comparison separates fixed-fold preparation, forest fit time, search time,
and final refit time for the experiment.
