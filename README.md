# City-Hotel-ML-Project-Team-23

## ADR regression

The Random Forest + XGBoost baseline blend uses equal weights. The tuned blend
uses the saved Optuna settings and selects the weights by mean validation MAE
over a 5-percentage-point grid on the training folds. The default split is random.
Use `--split-strategy chronological` for the forward-in-time experiment.

Run the full comparison on the versioned dataset after preparing it with the
commands in the [regression report](reports/regression/rf_xgboost_blend_comparison.md).

```powershell
$dataset = 'data/cleaned/H2_regression_v2.csv'
python -m regression.train_baseline --dataset $dataset
python -m regression.tuning --dataset $dataset
python -m regression.blending --dataset $dataset --stage both --ensemble three --reuse-trained
python -m regression.evaluation --dataset $dataset
```

Use `--models "RF + XGBoost Blend"` with either training command to train only
that stage's pair. The tuned command reads saved individual tuning results.
With saved individual models and settings, `regression.blending --stage both
--reuse-trained` validates and saves both pairs and both three-model blends.
The blending command's optional `--weights RF GB XGB` applies to the tuned
three-model blend.

Load `rf_xgboost_blend.joblib` with `joblib.load(path)` and call `.predict(X)`.
The saved model contains each fitted preprocessing pipeline and regressor.
Selected weights and CV metrics are in `rf_xgboost_blend_validation.json`
beside each model. The earlier residual benchmark remains available for
historical comparison. [Archived benchmark](reports/regression/hybrid_comparison.md)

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
