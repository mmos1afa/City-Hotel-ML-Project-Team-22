"""One common holdout and two stages of grouped development cross-validation."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from classification.features import (
    ALL_CANDIDATE_FEATURES,
    DATA_PATH,
    select_classification_features,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "outputs/classification/tables/grouped_split_manifest.csv"
SEED = 42
N_FOLDS = 5


def current_data_fingerprints():
    return {
        "dataset_sha256": sha256(DATA_PATH.read_bytes()).hexdigest(),
        "manifest_sha256": sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
    }


def read_dataset(path=DATA_PATH):
    source_bytes = Path(path).read_bytes()
    source = pd.read_csv(BytesIO(source_bytes), skipinitialspace=True)
    X, y = select_classification_features(source)
    return X, y, sha256(source_bytes).hexdigest()


def get_feature_groups(X):
    """Assign identical raw predictor patterns the same group ID."""
    groups, _ = pd.factorize(pd.MultiIndex.from_frame(X), sort=False)
    return groups


def validate_grouped_folds(X, y, folds, features):
    """Verify exact pattern separation and one validation assignment per row."""
    groups = get_feature_groups(X[features])
    coverage = np.zeros(len(X), dtype=int)
    for train, val in folds:
        if len(train) + len(val) != len(X) or np.intersect1d(train, val).size:
            raise ValueError("Invalid training/validation row assignments")
        if np.intersect1d(groups[train], groups[val]).size:
            raise ValueError("Predictor-pattern overlap across folds")
        if set(y.iloc[train]) != {0, 1} or set(y.iloc[val]) != {0, 1}:
            raise ValueError("Both classes are required in every partition")
        coverage[val] += 1
    if not np.all(coverage == 1):
        raise ValueError("Every row must appear in validation exactly once")


def make_grouped_folds(X, y, features, n_splits=N_FOLDS, seed=SEED):
    """Generate CV using all candidates initially, or a model's selected features."""
    if not features or len(features) != len(set(features)) or not set(features).issubset(ALL_CANDIDATE_FEATURES):
        raise ValueError("Invalid grouping features")
    groups = get_feature_groups(X[features])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, groups))
    validate_grouped_folds(X, y, folds, features)
    return folds


def fold_fingerprint(X, folds):
    """Hash source row IDs and validation assignments (training is the complement)."""
    assignments = np.zeros(len(X), dtype=np.int64)
    for number, (_, val) in enumerate(folds, 1):
        assignments[val] = number
    values = np.column_stack((X.index.to_numpy(dtype=np.int64), assignments)).astype("<i8")
    return sha256(values.tobytes()).hexdigest()


def build_manifest(X, y, digest):
    """Create an approximately stratified 80/20 holdout only for a fresh dataset."""
    totals = np.bincount(y, minlength=2)

    def deviation(candidate):
        counts = np.bincount(y.iloc[candidate[1]], minlength=2)
        errors = abs(N_FOLDS * counts - totals)
        return errors[0] * totals[1] + errors[1] * totals[0]

    _, test = min(make_grouped_folds(X, y, ALL_CANDIDATE_FEATURES), key=deviation)
    manifest = pd.DataFrame({
        "source_row_index": X.index,
        "subset": "development",
        "source_sha256": digest,
    })
    manifest.loc[test, "subset"] = "test"
    return manifest


def load_partitions(data_path=DATA_PATH, manifest_path=MANIFEST_PATH):
    """Lock common holdout membership; validate all-candidate pattern separation.

    Existing manifests may contain historical group IDs and fold assignments.
    Only their source identity and holdout membership are used now.
    """
    X, y, digest = read_dataset(data_path)
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest = pd.read_csv(BytesIO(manifest_bytes))

    if not manifest["source_sha256"].eq(digest).all():
        raise ValueError("Source CSV fingerprint changed; do not silently resplit.")
    if not X.index.is_unique or not np.array_equal(manifest["source_row_index"], X.index):
        raise ValueError("Manifest must contain every source row once in source order.")

    dev = np.flatnonzero(manifest["subset"].eq("development").to_numpy())
    test = np.flatnonzero(manifest["subset"].eq("test").to_numpy())
    if len(dev) + len(test) != len(X):
        raise ValueError("Invalid holdout membership")
    if set(y.iloc[dev]) != {0, 1} or set(y.iloc[test]) != {0, 1}:
        raise ValueError("Both classes are required in development and test")

    groups = get_feature_groups(X[ALL_CANDIDATE_FEATURES])
    if np.intersect1d(groups[dev], groups[test]).size:
        raise ValueError("All-candidate predictor patterns cross the common holdout")

    fingerprints = {
        "dataset_sha256": digest,
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
    }
    return X.iloc[dev], y.iloc[dev], X.iloc[test], y.iloc[test], fingerprints


def load_development(data_path=DATA_PATH, manifest_path=MANIFEST_PATH):
    """Stage 1: use all 25 candidates for initial feature-selection CV."""
    X_dev, y_dev, _, _, _ = load_partitions(data_path, manifest_path)
    folds = make_grouped_folds(X_dev, y_dev, ALL_CANDIDATE_FEATURES)
    return X_dev, y_dev, folds


def main():
    if not MANIFEST_PATH.exists():
        X, y, digest = read_dataset()
        manifest = build_manifest(X, y, digest)
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=MANIFEST_PATH.parent, suffix=".tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            manifest.to_csv(temp_path, index=False)
            temp_path.replace(MANIFEST_PATH)
        finally:
            temp_path.unlink(missing_ok=True)
        print("Created a common grouped holdout using all candidates.")
    else:
        print("Preserving existing holdout membership.")

    X_dev, y_dev, X_test, y_test, _ = load_partitions()
    folds = make_grouped_folds(X_dev, y_dev, ALL_CANDIDATE_FEATURES)
    print(f"Development: {len(X_dev):,}; reserved test: {len(X_test):,}")
    print(f"Development cancellation rate: {y_dev.mean():.4%}")
    for number, (train, val) in enumerate(folds, 1):
        print(f"Selection fold {number}: train={len(train):,}, validation={len(val):,}, "
              f"cancellation rate={y_dev.iloc[val].mean():.4%}")
    print("PASS: All-candidate groups separated; model-specific folds will be generated after selection.")


if __name__ == "__main__":
    main()
