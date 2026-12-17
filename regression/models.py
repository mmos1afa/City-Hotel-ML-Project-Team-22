from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

RANDOM_FOREST_DEPTHS = (4, 6, 8, 10)


def suggest_regression_parameters(trial, model_name):
    if model_name == "Linear Regression":
        return {
            "fit_intercept": trial.suggest_categorical(
                "fit_intercept", [True, False]
            ),
        }
    if model_name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=100
            ),
            "max_depth": trial.suggest_categorical(
                "max_depth", RANDOM_FOREST_DEPTHS
            ),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", 1.0]
            ),
        }
    if model_name == "Gradient Boosting":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 700, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    raise ValueError(f"Unknown regression model: {model_name}")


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


def get_regression_models():
    """Baseline versions of the models that Optuna tunes."""
    return {
        "Linear Regression": build_regression_model("Linear Regression"),
        "Random Forest": build_regression_model(
            "Random Forest", {"n_estimators": 100}
        ),
        "Gradient Boosting": build_regression_model(
            "Gradient Boosting",
            {
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 3,
            },
        ),
        "XGBoost": build_regression_model("XGBoost"),
    }


def get_baseline_regression_models():
    """Models for baseline cross-validation; MLP is not tuned or blended."""
    models = get_regression_models()
    models["MLP Regressor"] = MLPRegressor(
        hidden_layer_sizes=(100,),
        max_iter=500,
        early_stopping=False,
        random_state=42,
    )
    return models


def build_regression_pipeline(X_train, model=None):
    """
    Builds a full ML pipeline with preprocessing and an baseline regressor.
    Ensures preprocessing parameters are fitted ONLY on training data.
    """
    if model is None:
        model = LinearRegression()

    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    return full_pipeline
