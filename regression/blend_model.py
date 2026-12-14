import numpy as np

RF_XGBOOST_NAME = "RF + XGBoost Blend"
RF_XGBOOST_MODELS = ("Random Forest", "XGBoost")
RF_XGBOOST_WEIGHTS = (0.5, 0.5)
RF_XGBOOST_ARTIFACT = "rf_xgboost_blend.joblib"
RF_XGBOOST_REPORT = "rf_xgboost_blend_validation.json"


class FittedPredictionBlend:
    """Store independently fitted ADR pipelines and their voting weights."""

    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def predict(self, X):
        predictions = np.column_stack([estimator.predict(X) for _, estimator in self.estimators])
        return np.average(predictions, axis=1, weights=self.weights)


def normalize_weights(weights=None):
    normalized_weights = np.asarray(
        [1, 1, 1] if weights is None else weights,
        dtype=float,
    )
    if (
        normalized_weights.shape != (3,)
        or not np.all(np.isfinite(normalized_weights))
        or np.any(normalized_weights < 0)
        or not np.isfinite(normalized_weights.sum())
        or normalized_weights.sum() <= 0
    ):
        raise ValueError("Supply three finite, nonnegative weights with a positive sum.")
    return normalized_weights / normalized_weights.sum()
