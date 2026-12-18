import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from classification.features import (
    ALL_CANDIDATE_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    EXTRA_NUMERIC_FEATURES,
    EXTRA_CATEGORICAL_FEATURES,
    ADDITIONAL_NUMERIC_CANDIDATES,
)


def prepare_catboost_frame(X, categorical_features):
    """Preserve raw categorical strings and numeric values; no fitted statistics."""
    X = X.copy()
    for column in categorical_features:
        X[column] = X[column].astype("string").str.strip().fillna("Unknown").astype(object)
    return X


def build_preprocessor(
    scale_numeric=True,
    selected_features=None,
    encoding="onehot",
):
    """Return a fresh, unfitted preprocessing pipeline."""

    if encoding not in {"onehot", "native", "categorical"}:
        raise ValueError(f"Unknown encoding: {encoding}")

    if selected_features is None:
        selected_features = ALL_CANDIDATE_FEATURES

    all_numeric = (
        NUMERIC_FEATURES + EXTRA_NUMERIC_FEATURES + ADDITIONAL_NUMERIC_CANDIDATES
    )

    all_categorical = (
        CATEGORICAL_FEATURES + EXTRA_CATEGORICAL_FEATURES
    )

    known_features = set(
        all_numeric
        + all_categorical
        + BINARY_FEATURES
    )

    unknown = set(selected_features) - known_features

    if unknown:
        raise ValueError(
            f"Unrecognized features: {sorted(unknown)}"
        )

    # Preserve the original transformer column order.
    numeric = [
        column for column in all_numeric
        if column in selected_features
    ]

    categorical = [
        column for column in all_categorical
        if column in selected_features
    ]

    binary = [
        column for column in BINARY_FEATURES
        if column in selected_features
    ]

    if encoding == "categorical":
        # CatBoost handles numeric missing values and native categorical strings.
        return FunctionTransformer(prepare_catboost_frame,
                                   kw_args={"categorical_features": categorical},
                                   validate=False)

    # Numerical preprocessing.
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    # Categorical preprocessing.
    if encoding == "native":

        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            max_categories=255,
        )

    else:

        encoder = OneHotEncoder(
            handle_unknown="ignore"
        )

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown",
            ),
        ),
        ("encoder", encoder),
    ])

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
            ("binary", "passthrough", binary),
        ],
        sparse_threshold=(
            0.0 if encoding == "native" else 0.3
        ),
    )
