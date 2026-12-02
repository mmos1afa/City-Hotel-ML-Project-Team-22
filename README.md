# City-Hotel-ML-Project-Team-23

Regression prediction blending is available for Random Forest, Gradient Boosting,
and XGBoost. Tune the models, then run a 5-fold cross-validation blend on the
training split:

```powershell
python -m regression.tuning
python -m regression.blending
```

The validation run does not read the held-out test split. It reports the mean
and standard deviation of each fold's MAE, RMSE, and R2 for each model and the
blend. It saves the validation report to
`artifacts/regression/tuned/blending_validation_results.json` and the fitted
VotingRegressor to `artifacts/regression/tuned/voting_regressor.joblib` for
inference.

Optional weights follow the order Random Forest, Gradient Boosting, XGBoost and
are normalized to sum to one: `python -m regression.blending --weights 2 1 1`.
If you try multiple weight settings and choose one based on these validation
scores, the validation folds have become part of weight selection; do not treat
that VotingRegressor score as an independent estimate. Reserve the held-out
test split for one final evaluation.

University CSE382 machine learning project for City Hotel booking data.
This repository is a skeleton only: no data loading, cleaning, preprocessing,
training, evaluation, or plotting has been implemented.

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
feature decisions, proposed functions, and milestones. Classification and regression
are empty packages reserved for the other team members.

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
