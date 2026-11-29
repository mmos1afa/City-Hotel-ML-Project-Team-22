import numpy as np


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


class PredictionBlend:
    """Average predictions from three fitted models using normalized weights."""

    def __init__(self, models, weights=None):
        self.models = tuple(models)
        if len(self.models) != 3:
            raise ValueError("The blend requires exactly three fitted models.")
        self.weights = normalize_weights(weights)

    def predict(self, X):
        predictions = [np.asarray(model.predict(X)) for model in self.models]
        if any(prediction.shape != (len(X),) for prediction in predictions):
            raise ValueError("Each model must return one prediction per input row.")
        if not all(np.all(np.isfinite(prediction)) for prediction in predictions):
            raise ValueError("Model predictions must all be finite.")
        return np.column_stack(predictions) @ self.weights
