# City-Hotel-ML-Project-Team-23

## ADR regression

Run these from the project root, in this order.

```powershell
python -m regression.train_baseline   # 1. 5-fold CV of every model, baseline settings
python -m regression.tuning           # 2. Optuna: Linear Regression 10 trials, tree models 30 each
python -m regression.blending         # 3. blend Random Forest 2, Gradient Boosting 1, XGBoost 1
python -m regression.hybrid_model     # 4. XGBoost (best settings) + baseline Random Forest on its errors
python -m regression.evaluation       # 5. blend vs hybrid on the test split, with an MAE graph
```

To see test scores (run the matching training step first):

```powershell
python -m regression.evaluation --models baseline   # after train_baseline
python -m regression.evaluation --models tuned      # after tuning
python -m regression.evaluation --models blend      # after blending
python -m regression.evaluation --models hybrid     # after hybrid_model
python -m regression.evaluation --models baseline tuned blend hybrid
```

| Result | File |
|---|---|
| Baseline CV scores | `reports/regression/baseline_cv_results.csv` |
| Best hyperparameters | `artifacts/regression/tuned/best_hyperparameters.json` |
| All Optuna trials | `artifacts/regression/tuned/optuna_results.csv` |
| Blend CV scores | `artifacts/regression/tuned/blending_validation_results.json` |
| Hybrid CV scores | `artifacts/regression/tuned/hybrid_validation.json` |
| Test scores | `outputs/regression/random_hybrid_vs_ensemble.csv` |
| MAE graph | `outputs/regression/random_hybrid_vs_ensemble_mae.png` |

No model uses early stopping. Step 2 takes several hours; use
`--max-trials 2` for a quick check (it overwrites the saved settings), or `--models "XGBoost"` to tune one model.
Every script also accepts `--split-strategy` and `--dataset`.

Older results are in the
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

`clean_data.py` is the one-time shared cleaning script placeholder, separate from
clustering preprocessing. Its intended input is `data/precleaned/H2.csv` and output
is `data/cleaned/H2_cleaned.csv`. No datasets are included in this restored scaffold.

The layout follows the plan's precleaned, artifact, output, and test directories.
Empty directories use `.gitkeep` so they survive cloning. Generated cleaned data,
fitted artifacts, and outputs are ignored. Fitted artifacts must also be excluded
from the submitted ZIP.

Dependencies are listed but have not been installed. A documented parameter grid
is planned, so Optuna is not required. All functions, including tests, are stubs;
placeholder tests do not establish correctness. Run commands and the submitted
commit SHA will be documented when implementation and submission exist.
