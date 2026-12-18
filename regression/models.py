"""Construct ADR learners and their preprocessing pipelines.

Baseline training uses BASELINE_PARAMETERS. The timing and hybrid test
scripts use recorded settings. Optuna writes new search results to disk.
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


def build_regression_model(model_name, parameters=None):
    """Build one untrained model. No tree model uses early stopping."""
    parameters = parameters or {}
    if model_name == "Linear Regression":
        return LinearRegression(**parameters)
    if model_name == "Random Forest":
        return RandomForestRegressor(random_state=42, n_jobs=-1, **parameters)
    if model_name == "Gradient Boosting":
        return GradientBoostingRegressor(random_state=42, **parameters)
    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            **parameters,
        )
    raise ValueError(f"Unknown regression model: {model_name}")


# Baseline (untuned) settings. Library defaults except Random Forest max_depth=6,
# written out so they can be read in one place. random_state=42 is set where models are built.
BASELINE_PARAMETERS = {
    "Linear Regression": {
        "fit_intercept": True,
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 6,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
    "Gradient Boosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "subsample": 1.0,
    },
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.3,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    "MLP Regressor": {
        "hidden_layer_sizes": (100,),
        "activation": "relu",
        "solver": "adam",
        "alpha": 0.0001,
        "learning_rate_init": 0.001,
        "max_iter": 500,
        "early_stopping": False,
    },
}


# Snapshot of the 22-feature random split used by time_models.py.
# New tuning runs update best_hyperparameters.json independently.
TUNED_PARAMETERS = {
    "Linear Regression": {
        "fit_intercept": False,
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
    "Gradient Boosting": {
        "n_estimators": 300,
        "learning_rate": 0.17254716573280354,
        "max_depth": 5,
        "min_samples_split": 10,
        "min_samples_leaf": 2,
        "subsample": 0.662397808134481,
    },
    "XGBoost": {
        "n_estimators": 200,
        "learning_rate": 0.2536999076681772,
        "max_depth": 5,
        "min_child_weight": 6,
        "subsample": 0.6624074561769746,
        "colsample_bytree": 0.662397808134481,
        "reg_alpha": 0.2904180608409973,
        "reg_lambda": 5.3994844097874335,
    },
}


# The hybrid starts with the same tuned XGBoost price estimate.
RESIDUAL_HYBRID_TUNED_XGBOOST = TUNED_PARAMETERS["XGBoost"].copy()

# Model 2: Random Forest predicts XGBoost's errors. Found by regression.residual_tuning,
# with max_depth searched over 6 and 12.
RESIDUAL_HYBRID_TUNED_FOREST = {
    "n_estimators": 150,
    "max_depth": 12,
    "min_samples_split": 6,
    "min_samples_leaf": 3,
    "max_features": 'sqrt',
}


# Build the baseline learners and shared preprocessing
def get_regression_models():
    """Baseline versions of the models that Optuna tunes."""
    return {
        name: build_regression_model(name, parameters)
        for name, parameters in BASELINE_PARAMETERS.items()
        if name != "MLP Regressor"
    }


def get_baseline_regression_models():
    """Models for baseline cross-validation; MLP is not tuned or blended."""
    models = get_regression_models()
    models["MLP Regressor"] = MLPRegressor(
        random_state=42, **BASELINE_PARAMETERS["MLP Regressor"]
    )
    return models


def build_regression_pipeline(X_train, model=None):
    """Prepare numeric and categorical booking details before predicting ADR.

    Parameters
    ----------
    X_train
        Training features used to identify column types. Each fold learns missing-value
        replacements, scaling and category labels during fit.
    model
        Untrained regressor. Defaults to Linear Regression.

    Returns
    -------
    An unfitted pipeline. After fitting, predict expects booking columns in the training
    schema and applies the same preparation rules.
    """
    if model is None:
        model = LinearRegression()

    numeric_columns = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_columns = X_train.select_dtypes(
        include=['object', 'category', 'string']
    ).columns.tolist()

    # A missing count gets the training median before scaling.
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # An unseen category produces zeros in that feature's indicator columns.
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_pipeline, numeric_columns),
        ('cat', categorical_pipeline, categorical_columns)
    ])

    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
