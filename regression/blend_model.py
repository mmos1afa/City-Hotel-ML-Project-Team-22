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
