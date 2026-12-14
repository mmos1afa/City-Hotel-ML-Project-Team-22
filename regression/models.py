import sys
from pathlib import Path

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

# Older joblib artifacts import this file as the top-level "models" module.
if not __package__:
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
else:
    sys.modules.setdefault("models", sys.modules[__name__])

# Upper limit on trees for the tree models; early stopping can use fewer.
MAX_TREES = 700
# Gradient Boosting early stopping: hold out 10% of the training fold and
# stop once its loss has not improved by tol for n_iter_no_change rounds.
GRADIENT_BOOSTING_EARLY_STOPPING = {
    "n_iter_no_change": 10,
    "validation_fraction": 0.1,
    "tol": 1e-4,
}
XGBOOST_EARLY_STOPPING_ROUNDS = 50


class EarlyStoppingXGBRegressor(RegressorMixin, BaseEstimator):
    """XGBRegressor that holds out part of its own training data for early stopping.

    It is the last step of the regression Pipeline, so it receives data that
    the preprocessing was fitted on (the current training fold only). It keeps
    ``validation_fraction`` of those rows aside as ``eval_set`` and stops
    adding trees after ``early_stopping_rounds`` rounds without an MAE
    improvement on them. The outer validation fold is never seen here.
    ``n_estimators`` is only the upper limit, and predictions use the best
    iteration, not the last tree that was built.
    """

    def __init__(
        self,
        n_estimators=MAX_TREES,
        learning_rate=None,
        max_depth=None,
        min_child_weight=None,
        subsample=None,
        colsample_bytree=None,
        early_stopping_rounds=XGBOOST_EARLY_STOPPING_ROUNDS,
        validation_fraction=0.1,
        eval_metric="mae",
        random_state=42,
        n_jobs=-1,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.eval_metric = eval_metric
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X,
            y,
            test_size=self.validation_fraction,
            random_state=self.random_state,
        )
        self.model_ = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            early_stopping_rounds=self.early_stopping_rounds,
            eval_metric=self.eval_metric,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
        self.best_iteration_ = int(self.model_.best_iteration)
        # Trees used for prediction (best iteration is 0-based)
        self.n_trees_ = self.best_iteration_ + 1
        self.n_trees_built_ = int(self.model_.get_booster().num_boosted_rounds())
        self.stopped_early_ = self.n_trees_built_ < self.n_estimators
        return self

    def predict(self, X):
        return self.model_.predict(X, iteration_range=(0, self.n_trees_))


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
                "n_estimators", 100, MAX_TREES, step=100
            ),
            "max_depth": trial.suggest_categorical(
                "max_depth", [None, 10, 20, 30]
            ),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", 1.0]
            ),
        }
    if model_name == "Gradient Boosting":
        return {
            # Upper limit only: early stopping usually stops sooner.
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, MAX_TREES, step=50
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_name == "XGBoost":
        return {
            # Upper limit only: early stopping usually stops sooner.
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, MAX_TREES, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
        }
    raise ValueError(f"Unknown regression model: {model_name}")


def build_regression_model(model_name, parameters=None, early_stopping=True):
    """Build a model; early_stopping only affects Gradient Boosting and XGBoost.

    Random-split tuning and blending use early stopping. Baselines and
    chronological boosting runs pass early_stopping=False.
    """
    parameters = parameters or {}
    if model_name == "Linear Regression":
        return LinearRegression(**parameters)
    if model_name == "Random Forest":
        return RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **parameters,
        )
    if model_name == "Gradient Boosting":
        early_stopping_parameters = (
            GRADIENT_BOOSTING_EARLY_STOPPING if early_stopping else {}
        )
        return GradientBoostingRegressor(
            random_state=42,
            **early_stopping_parameters,
            **parameters,
        )
    if model_name == "XGBoost" and early_stopping:
        return EarlyStoppingXGBRegressor(
            random_state=42,
            n_jobs=-1,
            **parameters,
        )
    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            **parameters,
        )
    raise ValueError(f"Unknown regression model: {model_name}")


def get_regression_models():
    """Baseline models (no early stopping, same settings as before)."""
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
            early_stopping=False,
        ),
        "XGBoost": build_regression_model("XGBoost", early_stopping=False),
    }


def get_tree_count(model):
    """Return (trees used for prediction, whether early stopping cut training short)."""
    if hasattr(model, "n_trees_"):  # EarlyStoppingXGBRegressor
        return model.n_trees_, model.stopped_early_
    if isinstance(model, GradientBoostingRegressor):
        used = int(model.n_estimators_)
        return used, used < model.n_estimators
    if hasattr(model, "estimators_") and isinstance(model.estimators_, list):
        return len(model.estimators_), False  # Random Forest: no early stopping
    if isinstance(model, XGBRegressor):
        return int(model.get_booster().num_boosted_rounds()), False
    return None, False


def get_baseline_regression_models():
    """Models for baseline cross-validation; MLP is not tuned or blended."""
    models = get_regression_models()
    models["MLP Regressor"] = MLPRegressor(
        hidden_layer_sizes=(100,),
        max_iter=500,
        early_stopping=True,
        random_state=42,
    )
    return models


def build_tuned_regression_model(model_name, parameters, split_strategy):
    """Use the CV-selected tree budget for chronological training."""
    # The existing early-stopping implementations take a shuffled holdout.
    # Chronological searches select n_estimators in the expanding CV folds.
    return build_regression_model(
        model_name, parameters, early_stopping=split_strategy != "chronological"
    )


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
