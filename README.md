# City-Hotel-ML-Project-Team-22

## ADR regression

See the [regression pipeline diagram and worked example](regression/RegressionREADME.md).

All regression runs default to `data/cleaned/H2_regression_without_duplicates.csv`.
The CSV contains 22 model inputs, including integer `ArrivalMonth` (1 to 12) and
categorical `ArrivalSeason`. Both are derived from `DaysSinceDay0` when
`regression.preprocessing` builds the CSV. The target is `ADR`.
`DepositType` is excluded because the source derives it from payments and the
cost of the stay.

The default `random` strategy uses an 80/20 train/test split and five shuffled
training folds with seed `42`. `group` uses an 80/20 split of booking groups and
five group-aware folds. Its grouping key uses the total of weekend and weekday
nights. `chronological` uses a booking-day boundary near the 80/20 cutoff and
five expanding-window folds. Use the same strategy throughout a model comparison.

From the project root, install the dependencies and rebuild the benchmark CSV
from the tracked H2 data. The versioned cleaner preserves missing `Children`
values for fold-local imputation.

```powershell
python -m pip install -r requirements.txt
python clean_data.py
python -m regression.preprocessing
```

Then run these training and validation commands in order.

```powershell
python -m regression.train_baseline   # 1. 5-fold CV of every model, baseline settings
python -m regression.tuning           # 2. Optuna: Linear Regression 2 trials, tree models 10 each
python -m regression.blending         # 3. blend Random Forest 1, Gradient Boosting 1, XGBoost 2
python -m regression.residual_learning_baseline   # 4. residual hybrid CV (training data only)
python -m regression.residual_tuning # 5. tune the residual Random Forest for 10 trials
```

### Test-set evaluation

Choose the final model using validation MAE before running the three holdout
commands. Each script saves `Model, MAE, RMSE, R2` to a CSV. The baseline and tuned
scripts load fitted models. The residual script fits both hybrids on the training
partition using the settings recorded in `regression/models.py` before scoring.

```powershell
python -m regression.test_baseline
python -m regression.test_tuned
python -m regression.test_residual
```

| Script | Models scored | Results file |
|---|---|---|
| `test_baseline` | Linear Regression, Random Forest, Gradient Boosting, XGBoost, MLP (baseline) | `outputs/regression/baseline_test_results.csv` |
| `test_tuned` | Linear Regression, Random Forest, Gradient Boosting, XGBoost (tuned) + blend | `outputs/regression/tuned_test_results.csv` |
| `test_residual` | Residual Hybrid Baseline, Residual Hybrid Tuned | `outputs/regression/residual_test_results.csv` |

For a group or chronological run, append `--split-strategy group` or
`--split-strategy chronological` to every training, tuning, and evaluation command.
For example, `python -m regression.tuning --split-strategy chronological` tunes on
the same CSV with chronological folds. Optional `--dataset` overrides must contain
the same 22 model inputs and `ADR`. Use the same override throughout the run.

Group and chronological model directories include the dataset and strategy in
their paths. Their test results are saved under
`outputs/regression/H2_regression_without_duplicates/<strategy>/`.

| Other result | File |
|---|---|
| Baseline CV scores | `outputs/regression/random_baseline_cv_results.csv` |
| Best hyperparameters | `artifacts/regression/tuned/best_hyperparameters.json` |
| All Optuna trials | `artifacts/regression/tuned/optuna_results.csv` |
| Blend CV scores | `artifacts/regression/tuned/blending_validation_results.json` |

The models use their configured iteration limits without validation-based early
stopping. Step 2 is the longest step.
`--max-trials 2` caps tree trials for a quick check and overwrites the saved
settings. Use the default trial counts for the final benchmark.
Standalone Random Forest tuning tests depths 4, 6, 8 and 10. Its first trial uses
the baseline settings at depth 10, while the standalone baseline uses depth 6.

The benchmark estimates ADR from the published pre-arrival booking snapshot.
The source can contain updates made after initial booking. The random split also
allows related bookings to straddle partitions, so its scores describe this
historical split. See [the original dataset paper](https://www.sciencedirect.com/science/article/pii/S2352340918315191).

See the [submission audit and benchmark report](reports/regression/final_benchmark.md)
for the dataset checks, evaluation protocol, and benchmark record.

### Residual hybrid

The hybrid is a tuned XGBoost that predicts ADR plus a Random Forest that predicts
XGBoost's errors (residuals). The baseline hybrid uses a default Random Forest; the
tuned hybrid uses the settings in `residual_rf_best_params.json`, found by step 5.
Residuals come from inner out-of-fold XGBoost predictions, so the forest never learns
from errors XGBoost made on rows it was trained on.

Steps 4 and 5 use only the training partition. The tuned CV score is a model-selection
score. The project's XGBoost tuning also selects settings by CV on the training
partition, so these comparisons are conditional on the saved XGBoost settings and do
not independently estimate the full tuning process.

`test_residual` fits the hybrids on the training split and scores them on the test
split. It saves the fitted pipelines under `artifacts/regression/residual_learning/`
for the default run. For inference, load `residual_xgb_model.joblib` and either
`residual_rf_baseline.joblib` or `residual_rf_tuned.joblib`, pass the same booking
features to both pipelines, and add their predictions.

`python -m regression.leakage_experiments` compares the three strategies using the
shared dataset and feature set. The original leakage audit and its ablation results
remain in `reports/regression/` as historical results. Other historical runs include the
[residual hybrid benchmark](reports/regression/xgboost_rf_residual_comparison.md),
[two-model blend report](reports/regression/rf_xgboost_blend_comparison.md) and
[Linear Regression residual report](reports/regression/hybrid_comparison.md).

University CSE382 machine learning project for City Hotel booking data.

## Clustering scaffold

```text
City-Hotel-ML-Project-Team-23/
|-- data/
|   |-- precleaned/
|   `-- cleaned/
|-- clustering/
|   |-- __init__.py
|   |-- features.py
|   |-- preprocessing.py
|   |-- models.py
|   |-- evaluation.py
|   |-- profiling.py
|   |-- tuning.py
|   `-- visualization.py
|-- classification/__init__.py
|-- regression/__init__.py
|-- artifacts/clustering/
|-- outputs/clustering/
|-- tests/test_clustering.py
|-- clean_data.py
|-- main.py
|-- config.yaml
|-- requirements.txt
|-- .gitignore
`-- CLUSTERING_PLAN.md
```

See [CLUSTERING_PLAN.md](CLUSTERING_PLAN.md) for the architecture, booking-time
feature decisions, proposed functions, and milestones. Classification is an empty
package reserved for the other team members.

The layout follows the plan's precleaned, artifact, output, and test directories.
Empty directories use `.gitkeep` so they survive cloning. Generated cleaned data,
fitted artifacts, and outputs are ignored. Fitted artifacts must also be excluded
from the submitted ZIP.

## GMM booking profiles and weekly Ward

See the [GMM and Ward README](clustering/GMM_WARD_README.md) for setup, CSV formats,
model results, and graph commands. The [workflow guide](clustering/WORKFLOW_GUIDE.md)
explains the code and walks through the live demos. The K-Means and DBSCAN
workflow has its own [guide](clustering/Mostafa/README.md).

From the repository root, run the GMM and Ward evaluation and generate the
local report with:

```powershell
python main.py report
```
