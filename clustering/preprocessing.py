"""Prepare clustering features, data splits, and fitted preprocessing artifacts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler

from clustering.features import (
    BASELINE_BINARY_FEATURES,
    BASELINE_CATEGORICAL_FEATURES,
    BASELINE_NUMERIC_FEATURES,
    GMM_CANDIDATE_SOURCE_COLUMNS,
    GMM_CATEGORICAL_CANDIDATES,
    GMM_SOURCE_COLUMNS,
    GMM_SEARCH_CATEGORIES,
    GMM_SEARCH_FLAGS,
    GMM_SUBSET_INPUTS,
    GMM_SUBSET_SOURCE_COLUMNS,
    HISTORY_COLUMNS,
    PREFIX,
    get_feature_config,
    select_gmm_candidate_features,
    select_gmm_features,
    select_gmm_subset_profiles,
)


def build_baseline_preprocessor() -> ColumnTransformer:
    """Scale numeric counts, keep binary flags, and one-hot encode categories."""
    return ColumnTransformer([
        ("numeric", StandardScaler(), BASELINE_NUMERIC_FEATURES),
        ("binary", "passthrough", BASELINE_BINARY_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         BASELINE_CATEGORICAL_FEATURES),
    ])


def build_preprocessor() -> ColumnTransformer:
    """Create the encoding and scaling pipeline for clustering."""
    config = get_feature_config()

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), config["numeric"]),
            ("binary", "passthrough", config["binary"]),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                config["categorical"],
            ),
        ],
        remainder="drop",
    )


def fit_transform_features(
    df: pd.DataFrame,
) -> tuple[ColumnTransformer, pd.DataFrame]:
    """Fit preprocessing and return the fitted transformer and numerical features."""

    preprocessor = build_preprocessor()

    X = preprocessor.fit_transform(df)

    feature_names = preprocessor.get_feature_names_out()

    X_processed = pd.DataFrame(
        X.toarray() if hasattr(X, "toarray") else X,
        columns=feature_names,
        index=df.index,
    )

    return preprocessor, X_processed


def transform_features(
    X_new: pd.DataFrame, fitted_preprocessor: ColumnTransformer
) -> Any:
    """Transform new bookings using previously fitted preprocessing rules."""
    return fitted_preprocessor.transform(X_new)


def save_clustering_artifacts(
    artifacts: dict[str, Any], artifact_dir: str | Path
) -> None:
    """Save fitted models, preprocessing state, and metadata locally."""

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    for name, artifact in artifacts.items():
        joblib.dump(artifact, artifact_dir / f"{name}.joblib")


def load_clustering_artifacts(
    artifact_dir: str | Path,
) -> dict[str, Any]:
    """Load previously saved clustering objects."""

    artifact_dir = Path(artifact_dir)

    artifacts = {}

    for file_path in sorted(artifact_dir.glob("*.joblib")):
        artifacts[file_path.stem] = joblib.load(file_path)

    return artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GMM_DATA_PATH = PROJECT_ROOT / "data" / "cleaned" / "H2_cleaned3.csv"
VALIDATION_YEAR = 2017
TEST_START = pd.Timestamp(year=VALIDATION_YEAR, month=1, day=1)
VALIDATION_MONTHS = ("January", "February", "March", "April")


def _gmm_booking_period(row) -> str:
    year = int(row["ArrivalDateYear"])
    if year < VALIDATION_YEAR:
        return "training"
    if year == VALIDATION_YEAR and row["ArrivalDateMonth"] in VALIDATION_MONTHS:
        return "validation"
    return "later"


def _iter_booking_fields(
    data_path: str | Path, columns, *, include_validation: bool, include_later: bool = False
):
    """Yield selected fields only after checking the arrival date."""
    with Path(data_path).open(encoding="utf-8-sig", newline="") as source:
        for index, row in enumerate(csv.DictReader(source)):
            period = _gmm_booking_period(row)
            if period == "training" or (
                include_validation and period == "validation"
            ) or (include_later and period == "later"):
                yield index, period, tuple(row[column] for column in columns)


def load_experiment_features(data_path: str | Path, *, preserve_source_index: bool = False):
    """Stream the shared CSV, retaining feature fields only for eligible dates."""
    training_rows = {}
    validation_rows = {}
    for index, period, values in _iter_booking_fields(
        data_path, GMM_SOURCE_COLUMNS, include_validation=True
    ):
        (training_rows if period == "training" else validation_rows)[index] = values
    training = pd.DataFrame.from_dict(
        training_rows, orient="index", columns=GMM_SOURCE_COLUMNS
    ).apply(pd.to_numeric)
    validation = pd.DataFrame.from_dict(
        validation_rows, orient="index", columns=GMM_SOURCE_COLUMNS
    ).apply(pd.to_numeric)
    if not preserve_source_index:
        training = training.reset_index(drop=True)
        validation = validation.reset_index(drop=True)
    return select_gmm_features(training), select_gmm_features(validation)


def _parse_gmm_profile_fields(rows, columns) -> pd.DataFrame:
    bookings = pd.DataFrame(rows, columns=columns).replace(r"^\s*$", pd.NA, regex=True)
    for column in columns:
        if column in GMM_CATEGORICAL_CANDIDATES:
            bookings[column] = bookings[column].str.strip()
        else:
            bookings[column] = pd.to_numeric(bookings[column])
    return bookings


def load_training_feature_candidates(data_path: str | Path = GMM_DATA_PATH) -> pd.DataFrame:
    """Read candidate values for training arrivals, without fitting transformations."""
    rows = _iter_booking_fields(data_path, GMM_CANDIDATE_SOURCE_COLUMNS, include_validation=False)
    bookings = _parse_gmm_profile_fields(
        (values for _, _, values in rows), GMM_CANDIDATE_SOURCE_COLUMNS
    )
    return select_gmm_candidate_features(bookings)


def load_gmm_subset_profiles(data_path: str | Path = GMM_DATA_PATH, *, extra_categories=()):
    """Read profile fields from the existing training and validation windows."""
    training, validation = [], []
    columns = (*GMM_SUBSET_SOURCE_COLUMNS, *extra_categories)
    for _, period, values in _iter_booking_fields(
        data_path, columns, include_validation=True
    ):
        (training if period == "training" else validation).append(values)
    splits = []
    for rows in (training, validation):
        bookings = _parse_gmm_profile_fields(rows, columns)
        features = select_gmm_subset_profiles(bookings)
        for name in extra_categories:
            features[name] = bookings[name]
        splits.append(features)
    return tuple(splits)


def load_gmm_selected_evaluation_profiles(data_path: str | Path = GMM_DATA_PATH, *, extra_categories=()):
    """Load disjoint training, validation, and later-arrival booking profiles."""
    feature_columns = (*GMM_SUBSET_SOURCE_COLUMNS, *extra_categories)
    date_columns = ("ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth")
    columns = (*feature_columns, *date_columns)
    rows_by_period = {"training": [], "validation": [], "later": []}
    for index, period, values in _iter_booking_fields(
        data_path, columns, include_validation=True, include_later=True
    ):
        rows_by_period[period].append((index, values))

    splits = []
    for period in ("training", "validation", "later"):
        rows = rows_by_period[period]
        raw = pd.DataFrame((values for _, values in rows), columns=columns)
        bookings = _parse_gmm_profile_fields(raw[list(feature_columns)], feature_columns)
        features = select_gmm_subset_profiles(bookings)
        for name in extra_categories:
            features[name] = bookings[name]
        features["arrival_date"] = pd.to_datetime(
            raw["ArrivalDateYear"].astype(str)
            + " " + raw["ArrivalDateMonth"]
            + " " + raw["ArrivalDateDayOfMonth"].astype(str),
            format="%Y %B %d",
        )
        features["_source_index"] = [index for index, _ in rows]
        splits.append(features)
    return tuple(splits)


def fit_feature_scaler(training: pd.DataFrame) -> StandardScaler:
    """Fit a standard scaler using only the supplied training features."""
    return StandardScaler().fit(training)


def standardize_gmm_splits(training: pd.DataFrame, validation: pd.DataFrame):
    """Fit one scaler on training rows and apply it to both feature tables."""
    scaler = fit_feature_scaler(training).set_output(transform="pandas")
    return scaler, scaler.transform(training), scaler.transform(validation)


def fit_gmm_pca(training: pd.DataFrame, validation: pd.DataFrame):
    """Learn all PCA directions on training data and retain the first two for fitting."""
    pca = PCA(svd_solver="full", whiten=False).fit(training)
    columns = ["PC1", "PC2"]
    return (
        pca,
        pd.DataFrame(pca.transform(training)[:, :2], columns=columns, index=training.index),
        pd.DataFrame(pca.transform(validation)[:, :2], columns=columns, index=validation.index),
    )


def gmm_projected_unit_moments(model, pca: PCA, scaler: StandardScaler):
    """Map a Gaussian from retained PC coordinates back to projected booking units."""
    basis = pca.components_[:model.n_features_in_]
    standardized_means = model.means_ @ basis + pca.mean_
    standardized_covariances = basis.T @ model.covariances_ @ basis
    spreads = np.sqrt(standardized_covariances.diagonal(axis1=1, axis2=2))
    return scaler.inverse_transform(standardized_means), spreads * scaler.scale_


def log1p_gmm_features(features: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Apply log1p only to the requested, nonnegative booking counts."""
    transformed = features.copy()
    selected = features.loc[:, list(columns)]
    if selected.lt(0).any().any():
        raise ValueError("Log-transformed booking features must be nonnegative.")
    transformed[list(columns)] = np.log1p(selected.astype(float))
    return transformed


def gmm_component_coordinates(model, scaler, *, fitted_on_standardized):
    """Return original-unit means and spreads and standardized means."""
    original_spreads = np.sqrt(model.covariances_.diagonal(axis1=1, axis2=2))
    if fitted_on_standardized:
        return (
            scaler.inverse_transform(model.means_),
            original_spreads * scaler.scale_,
            model.means_,
        )

    mean_frame = pd.DataFrame(model.means_, columns=scaler.feature_names_in_)
    return model.means_, original_spreads, scaler.transform(mean_frame).to_numpy()


def gmm_original_unit_moments(model, scaler, log_columns: tuple[str, ...]):
    """Undo scaling and recover the marginal moments of logged features."""
    means, spreads, _ = gmm_component_coordinates(model, scaler, fitted_on_standardized=True)
    for column in log_columns:
        index = list(scaler.feature_names_in_).index(column)
        variance = np.square(spreads[:, index])
        log_expected = means[:, index] + variance / 2
        means[:, index] = np.expm1(log_expected)
        spreads[:, index] = np.exp(log_expected) * np.sqrt(np.expm1(variance))
    return means, spreads


def encode_gmm_category(training: pd.Series, validation: pd.Series, weight: float):
    """Make a compact nominal block where a change between known levels has distance weight."""
    encode, contrast = fit_country_coordinates(training, weight)
    return (
        encode.transform(training.fillna("__missing__").to_frame()) @ contrast,
        encode.transform(validation.fillna("__missing__").to_frame()) @ contrast,
    )


def fit_country_coordinates(training, weight):
    """Fit an encoder and its weighted contrasts for a categorical field."""
    encode = OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist", sparse_output=False)
    encode.fit(training.fillna("__missing__").to_frame())
    levels = len(encode.get_feature_names_out())
    contrast = helmert(levels, full=False).T * (weight / np.sqrt(2))
    return encode, contrast


def gmm_search_spaces(
    training: pd.DataFrame, validation: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Build the numeric and mixed reference spaces using only training fits."""
    spec = {
        "scaler": "standard",
        "transform": "none",
        "clip": False,
        "pca": None,
        "cat_weight": 0.5,
    }
    numeric_fields = GMM_SUBSET_INPUTS["B"]
    mixed_fields = (*numeric_fields, "HasMinor", "IsRepeatedGuest", *GMM_SEARCH_CATEGORIES)
    _, mixed, _ = prepare_gmm_search_inputs(training, validation, mixed_fields, spec)
    return mixed[:, :len(numeric_fields)].copy(), mixed


def prepare_gmm_search_inputs(
    training, validation, fields, spec, *, additional_validation=None, deduplicate_training=False,
):
    """Fit preprocessing on training and apply it to one or two validation splits."""
    if deduplicate_training:
        training = training.drop_duplicates(subset=list(fields))
    categories = [name for name in fields if name in GMM_SEARCH_CATEGORIES]
    flags = [name for name in fields if name in GMM_SEARCH_FLAGS]
    numeric = [name for name in fields if name not in (*categories, *flags)]
    validation_frames = [validation]
    if additional_validation is not None:
        validation_frames.append(additional_validation)
    train_numeric = training[numeric].copy()
    validation_numeric = [frame[numeric].copy() for frame in validation_frames]
    timing = [name for name in ("LeadTime", "TotalNights") if name in numeric]
    diagnostics = {"training_rows_clipped": 0, "validation_rows_clipped": 0, "clipping_bounds": ""}
    if additional_validation is not None:
        diagnostics["additional_validation_rows_clipped"] = 0
    if spec["clip"]:
        q1, q3 = (train_numeric[timing].quantile(q) for q in (0.25, 0.75))
        upper = (q3 + spec.get("clip_iqr_multiplier", 3) * (q3 - q1)).where(q3 > q1).dropna()
        diagnostics["clipping_bounds"] = "|".join(f"{name}={limit:g}" for name, limit in upper.items())
        clipping_splits = [("training", train_numeric), ("validation", validation_numeric[0])]
        if additional_validation is not None:
            clipping_splits.append(("additional_validation", validation_numeric[1]))
        for split, values in clipping_splits:
            diagnostics[f"{split}_rows_clipped"] = int(values[upper.index].gt(upper).any(axis=1).sum())
            values[upper.index] = values[upper.index].clip(upper=upper, axis=1)

    if spec["transform"] == "log1p":
        train_numeric = log1p_gmm_features(train_numeric, tuple(timing))
        validation_numeric = [
            log1p_gmm_features(values, tuple(timing)) for values in validation_numeric
        ]
    elif spec["transform"] == "yeo-johnson":
        power = PowerTransformer(method="yeo-johnson", standardize=False)
        train_numeric[timing] = power.fit_transform(train_numeric[timing])
        for values in validation_numeric:
            values[timing] = power.transform(values[timing])

    scaler = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}[spec["scaler"]]()
    train_scaled = scaler.fit_transform(train_numeric)
    validation_scaled = [scaler.transform(values) for values in validation_numeric]
    if "TotalGuests" in numeric:
        guest_index = numeric.index("TotalGuests")
        train_scaled[:, guest_index] *= spec.get("guest_weight", 1.0)
        for values in validation_scaled:
            values[:, guest_index] *= spec.get("guest_weight", 1.0)
    retained_variance = 1.0
    if spec["pca"] is not None:
        pca = PCA(n_components=spec["pca"], svd_solver="full").fit(train_scaled)
        if pca.n_components_ < len(numeric):
            train_scaled = pca.transform(train_scaled)
            validation_scaled = [pca.transform(values) for values in validation_scaled]
            retained_variance = float(pca.explained_variance_ratio_.sum())
    diagnostics.update(numeric_fit_dimensions=train_scaled.shape[1], retained_numeric_variance=retained_variance)

    train_blocks = [train_scaled, training[flags].to_numpy(dtype=float)]
    validation_blocks = [
        [values, frame[flags].to_numpy(dtype=float)]
        for values, frame in zip(validation_scaled, validation_frames)
    ]
    for name in categories:
        heldout = pd.concat([frame[name] for frame in validation_frames], ignore_index=True)
        train_block, heldout_block = encode_gmm_category(
            training[name], heldout, spec["cat_weight"]
        )
        train_blocks.append(train_block)
        offset = 0
        for index, frame in enumerate(validation_frames):
            end = offset + len(frame)
            validation_blocks[index].append(heldout_block[offset:end])
            offset = end
    training_features = np.column_stack(train_blocks)
    validation_features = [np.column_stack(blocks) for blocks in validation_blocks]
    if additional_validation is not None:
        return training_features, validation_features[0], validation_features[1], diagnostics
    return training_features, validation_features[0], diagnostics


# Tuned GMM preprocessing

GMM_BOOKING_COUNTRY_WEIGHT = 0.75
GMM_BOOKING_NUMERIC_WEIGHTS = (1.0, 1.0, 1.0)


def prepare_booking_segment_inputs(
    training, validation, country, *, later=None, deduplicate_training=False,
    timing_powers=(1.0, 1.0), timing_iqr_multipliers=(3.0, 3.0), return_state=False,
):
    """Fit booking preprocessing at its reference weights using training rows."""
    held_out = [validation] if later is None else [validation, later]
    fields = GMM_SUBSET_INPUTS["B"]
    if deduplicate_training:
        selected = training.loc[:, list(fields)].assign(
            Country=country.loc[training["_source_index"]].to_numpy()
        )
        training = training.loc[~selected.duplicated().to_numpy()]
    training_country = country.loc[training["_source_index"]].reset_index(drop=True)
    evaluation_country = pd.concat(
        [country.loc[frame["_source_index"]] for frame in held_out], ignore_index=True
    )
    encoder, contrast = fit_country_coordinates(training_country, GMM_BOOKING_COUNTRY_WEIGHT)
    country_train = encoder.transform(training_country.fillna("__missing__").to_frame()) @ contrast
    country_evaluation = encoder.transform(evaluation_country.fillna("__missing__").to_frame()) @ contrast
    raw = [frame[list(fields)].to_numpy(dtype=float, copy=True) for frame in (training, *held_out)]
    reference = timing_powers == (1.0, 1.0) and timing_iqr_multipliers == (3.0, 3.0)
    q1, q3 = (training[list(fields[:2])].quantile([.25, .75]).to_numpy() if reference
              else np.quantile(raw[0][:, :2], [.25, .75], axis=0))
    caps = q3 + (q3 - q1) * timing_iqr_multipliers
    if reference:
        caps = np.where(q3 > q1, caps, np.inf)
    preprocessing = {
        "clipping_bounds": "|".join(
            f"{field}={cap:g}" for field, cap in zip(fields[:2], caps) if not reference or np.isfinite(cap)
        ),
        "numeric_fit_dimensions": len(fields),
        "retained_numeric_variance": 1.0,
    }
    for values, split in zip(raw, ("training", "validation", "additional_validation")):
        preprocessing[f"{split}_rows_clipped"] = int((values[:, :2] > caps).any(axis=1).sum())
        apply_booking_timing(values, caps, timing_powers)
    scaler = StandardScaler()
    train_numeric = scaler.fit_transform(raw[0])
    held_numeric = [scaler.transform(values) for values in raw[1:]]
    evaluation_blocks = np.split(country_evaluation, [len(validation)]) if later is not None else (
        country_evaluation,
    )
    matrices = [np.column_stack((train_numeric, country_train))]
    matrices.extend(
        np.column_stack((numeric, country_block))
        for numeric, country_block in zip(held_numeric, evaluation_blocks)
    )
    if return_state:
        return matrices, preprocessing, {
            "numeric_fields": fields, "caps": caps, "timing_powers": timing_powers,
            "scaler": scaler, "country_encoder": encoder, "country_contrast": contrast,
        }
    return matrices, preprocessing


def apply_booking_timing(values, caps, powers):
    """Cap and power-transform the two timing columns in place."""
    timing = np.minimum(values[:, :2], caps)
    values[:, :2] = timing if powers == (1.0, 1.0) else (timing + 1) ** powers - 1


def transform_saved_gmm_inputs(bookings, state):
    """Apply the saved tuned GMM transformations to validated booking rows."""
    numeric = bookings[list(state["numeric_fields"])].to_numpy(dtype=float, copy=True)
    apply_booking_timing(numeric, state["caps"], state["timing_powers"])
    country = state["country_encoder"].transform(bookings[["Country"]].fillna("__missing__"))
    features = np.column_stack((state["scaler"].transform(numeric), country @ state["country_contrast"]))
    return features * state["weights"]


def booking_segment_feature_weights(dimensions, numeric_weights, country_weight):
    """Convert requested booking weights to factors on the prepared matrices."""
    return np.concatenate((
        numeric_weights,
        np.full(dimensions - len(GMM_SUBSET_INPUTS["B"]), country_weight / GMM_BOOKING_COUNTRY_WEIGHT),
    ))


# Weekly Ward preprocessing

def lookback(data, record, horizon):
    decision=record.week-pd.Timedelta(days=horizon)
    return data[data.available.le(decision)].copy()


def pre_2017_weeks(weeks):
    """Use only arrival weeks whose completed outcomes were available before 2017."""
    return weeks.loc[weeks.week.lt(TEST_START) & weeks.available.lt(TEST_START)]


def season_coordinates(dates):
    angles = 2 * np.pi * pd.to_datetime(dates).dt.day_of_year.to_numpy() / 365.2425
    return np.column_stack((np.sin(angles), np.cos(angles)))


def scaled_season(history, incoming):
    past = season_coordinates(history)
    current = season_coordinates(incoming)
    scaler = StandardScaler().fit(past)
    return scaler.transform(past) / np.sqrt(2), scaler.transform(current) / np.sqrt(2)


def seasonal_ward_matrices(history, incoming, *, season_weight=1.0):
    """Full past curves for clustering and cutoff-only features for routing."""
    active = history[HISTORY_COLUMNS].to_numpy(dtype=float)
    final = np.maximum(active[:, -1], 1.)
    shape_volume = np.column_stack((active[:, :-1] / final[:, None], np.log1p(final)))
    full = StandardScaler().fit_transform(shape_volume)
    prefix_scaler = StandardScaler().fit(history[PREFIX])
    past = prefix_scaler.transform(history[PREFIX])
    current = prefix_scaler.transform(incoming[PREFIX])
    past_season, current_season = scaled_season(history.week, incoming.week)
    return (
        np.column_stack((full, season_weight * past_season)),
        np.column_stack((past, season_weight * past_season)),
        np.column_stack((current, season_weight * current_season)),
    )
