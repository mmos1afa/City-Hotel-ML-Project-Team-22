"""Inference compatibility for archived residual-regression Joblib files."""

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class ResidualHybridRegressor(RegressorMixin, BaseEstimator):
    """Predict using the fitted components stored in a historical artifact."""

    def __init__(self, linear_model, residual_model):
        self.linear_model = linear_model
        self.residual_model = residual_model

    def fit(self, X, y):
        raise NotImplementedError("This estimator is available for historical inference only.")

    def predict(self, X):
        check_is_fitted(self, ("linear_model_", "residual_model_"))
        return self.linear_model_.predict(X) + self.residual_model_.predict(X)
