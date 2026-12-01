"""Generate and verify the classification assignments with python -m classification.split."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from classification.features import DATA_PATH, select_classification_features

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "outputs/classification/tables/grouped_split_manifest.csv"
SEED = 42
N_FOLDS = 5


def read_source(path):
    """Hash the exact CSV bytes used for feature extraction, including row order."""
    source = path.read_bytes()
    X, y = select_classification_features(pd.read_csv(BytesIO(source), skipinitialspace=True))
    return X, y, sha256(source).hexdigest()


def get_feature_groups(X):
    """Give identical rows of selected predictors the same group ID."""
    patterns = pd.MultiIndex.from_frame(X)
    group_ids, _ = pd.factorize(patterns, sort=False)
    return group_ids


def grouped_folds(X, y, groups):
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return cv.split(X, y, groups)


def build_manifest(X, y, digest):
    groups = get_feature_groups(X)
    totals = np.bincount(y, minlength=2)

    def deviation(candidate):
        counts = np.bincount(y.iloc[candidate[1]], minlength=2)
        # Sum |count / total - 1/5| with the common denominator removed.
        # Integer arithmetic preserves exact ties for min's first-candidate rule.
        errors = abs(N_FOLDS * counts - totals)
        return errors[0] * totals[1] + errors[1] * totals[0]

    dev, test = min(grouped_folds(X, y, groups), key=deviation)
    manifest = pd.DataFrame({
        "source_row_index": X.index,
        "group_id": groups,
        "subset": "development",
        "validation_fold": pd.array([pd.NA] * len(X), dtype="Int64"),
        "source_sha256": digest,
    })
    manifest.loc[test, "subset"] = "test"
    for number, (_, val) in enumerate(grouped_folds(X.iloc[dev], y.iloc[dev], groups[dev]), 1):
        manifest.loc[dev[val], "validation_fold"] = number
    return manifest


def development_partitions(X, y, digest, manifest):
    """Validate saved source assignments, then convert folds to development positions."""
    if not manifest["source_sha256"].eq(digest).all():
        raise ValueError("Source CSV fingerprint changed. Regenerate the grouped split.")
    if not np.array_equal(manifest["source_row_index"], X.index):
        raise ValueError("Manifest must contain every source row once in source order.")
    groups = get_feature_groups(X)
    if not np.array_equal(groups, manifest["group_id"]):
        raise ValueError("Manifest groups differ from the extracted predictors.")

    subset = manifest["subset"]
    dev = np.flatnonzero(subset == "development")
    test = np.flatnonzero(subset == "test")
    numbers = manifest["validation_fold"]
    if (len(dev) + len(test) != len(X) or numbers.iloc[test].notna().any()
            or not numbers.iloc[dev].isin(range(1, N_FOLDS + 1)).all()):
        raise ValueError("Invalid subset or validation fold assignment.")

    def check_pair(left, right):
        if np.intersect1d(groups[left], groups[right]).size:
            raise ValueError("A predictor group crosses the partition boundary.")
        if set(y.iloc[left]) != {0, 1} or set(y.iloc[right]) != {0, 1}:
            raise ValueError("Each partition must contain both cancellation classes.")

    check_pair(dev, test)
    folds = []
    for number in range(1, N_FOLDS + 1):
        is_val = numbers.iloc[dev].eq(number)
        train, val = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        check_pair(dev[train], dev[val])
        folds.append((train, val))
    return X.iloc[dev], y.iloc[dev], folds


def load_development(data_path=DATA_PATH, manifest_path=MANIFEST_PATH):
    X, y, digest = read_source(data_path)
    return development_partitions(X, y, digest, pd.read_csv(manifest_path))


def main():
    X, y, digest = read_source(DATA_PATH)
    manifest = build_manifest(X, y, digest)
    _, y_dev, folds = development_partitions(X, y, digest, manifest)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MANIFEST_PATH.parent, suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        manifest.to_csv(temp_path, index=False)
        temp_path.replace(MANIFEST_PATH)
    finally:
        temp_path.unlink(missing_ok=True)

    for label, labels in [("Development", y_dev), ("Test", y[manifest["subset"] == "test"])]:
        print(f"{label}: {len(labels):,} rows, {labels.sum():,} canceled ({labels.mean():.4%})")
    for number, (_, val) in enumerate(folds, 1):
        labels = y_dev.iloc[val]
        print(f"Validation {number}: {len(labels):,} rows, {labels.sum():,} canceled ({labels.mean():.4%})")
    print(f"Saved {len(manifest):,} assignments to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
