"""Shared paths, feature lists, data prep, evaluation, profiling, and surrogate tree helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, _tree

# --- Paths & Reproducibility ---
DATA_PATH = Path("data/cleaned/H2_cleaned3.csv")
OUTPUT_DIR = Path("outputs/clustering")
BUNDLE_PATH = Path("artifacts/clustering/models_bundle.joblib")
DEFAULT_SEED = 42

# --- 1. Model Input Features (what each model actually trains on) ---
# Step 1 Baseline (baseline.py): 4 numeric inputs Z-scored with StandardScaler.
BASELINE_NUMERIC_FEATURES = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "TotalOfSpecialRequests",
]
# Step 1 Baseline (baseline.py): 2 binary 0/1 flags passed through without scaling.
BASELINE_BINARY_FEATURES = ["HasWeekend", "HasFamily"]
# Step 1 Baseline (baseline.py): 3 text columns one-hot encoded into 19 cols (total = 25D).
BASELINE_CATEGORICAL_FEATURES = ["MarketSegment", "Meal", "ReservedRoomType"]

# Step 2A Tuned K-Means (kmeans_tuned.py): 5 pure booking-time behaviors -> clip_yeo_johnson -> PCA=3.
KMEANS_INPUT_FEATURES = [
    "LeadTime",
    "TotalNights",
    "WeekendRatio",
    "TotalGuests",
    "TotalOfSpecialRequests",
]
# Step 2B Tuned DBSCAN (dbscan_tuned.py): 7 unclipped operational risk inputs (no ADR -- zero pricing leakage) -> StandardScaler (no PCA) to spot -1 outliers.
DBSCAN_INPUT_FEATURES = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "Babies",
    "BookingChanges",
    "DaysInWaitingList",
    "PreviousCancellations",
]

# --- 2. Profiling Features (strictly post-clustering, never K-Means inputs) ---
# Post-clustering business outcomes (hidden from clustering models during training to avoid leakage).
HELDOUT_OUTCOME_FEATURES = [
    "ADR",
    "TotalRevenue",
    "IsCanceled",
    "HasFamily",
    "IsRepeatedGuest",
    "BookingChanges",
    "DaysInWaitingList",
]
# Tuned K-Means profiling table: its 5 raw inputs (WHO they are) + 8 held-out outcomes (WHY they matter).
KMEANS_PROFILE_NUMERIC_FEATURES = KMEANS_INPUT_FEATURES + HELDOUT_OUTCOME_FEATURES
# Tuned DBSCAN lift table: (raw column, readable row label, unit scale x100 for %) comparing Normal (>=0) vs Outliers (-1).
DBSCAN_PROFILE_NUMERIC_SPECS: list[tuple[str, str, float]] = [
    ("DaysInWaitingList", "DaysInWaitingList (mean)", 1.0),
    ("PreviousCancellations", "PreviousCancellations (mean)", 1.0),
    ("Babies", "Babies (mean)", 1.0),
    ("BookingChanges", "BookingChanges (mean)", 1.0),
    ("IsZeroADR", "Zero-ADR Rate (%)", 100.0),
    ("TotalNights", "TotalNights (mean)", 1.0),
    ("LeadTime", "LeadTime (days, mean)", 1.0),
    ("TotalGuests", "TotalGuests (mean)", 1.0),
    ("ADR", "ADR (EUR, mean)", 1.0),
    ("TotalRevenue", "TotalRevenue (EUR, mean)", 1.0),
    ("IsCanceled", "Cancel Rate (%)", 100.0),
    ("HasFamily", "Family Share (%)", 100.0),
    ("IsRepeatedGuest", "Repeat Guest Share (%)", 100.0),
]
# Plain column names derived from DBSCAN_PROFILE_NUMERIC_SPECS for profile_clusters().
DBSCAN_PROFILE_NUMERIC_FEATURES = [col for col, _, _ in DBSCAN_PROFILE_NUMERIC_SPECS]
# Post-clustering profiling only: text columns summarized by top category % (mode) per cluster.
PROFILE_CATEGORICAL_FEATURES = [
    "MarketSegment",
    "CustomerType",
    "Country",
    "ReservedRoomType",
    "Meal",
    "ArrivalDateMonth",
]


def load_bookings(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned hotel bookings CSV from disk."""
    return pd.read_csv(data_path)


def add_engineered_features(bookings: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns (nights, ratios, guests, revenue) and strip text whitespace."""
    df = bookings.copy()
    if {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(df.columns):
        nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
        if "TotalNights" not in df.columns:
            df["TotalNights"] = nights
        if "WeekendRatio" not in df.columns:
            df["WeekendRatio"] = df["StaysInWeekendNights"] / nights.clip(lower=1)
        if "HasWeekend" not in df.columns:
            df["HasWeekend"] = (df["StaysInWeekendNights"] > 0).astype(float)

    if {"Adults", "Children", "Babies"}.issubset(df.columns):
        if "TotalGuests" not in df.columns:
            df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
        if "HasFamily" not in df.columns:
            df["HasFamily"] = (
                (df["Children"].fillna(0) > 0) | (df["Babies"] > 0)
            ).astype(float)

    if {"ADR", "TotalNights"}.issubset(df.columns) and "TotalRevenue" not in df.columns:
        df["TotalRevenue"] = df["ADR"] * df["TotalNights"]
    if "ADR" in df.columns and "IsZeroADR" not in df.columns:
        df["IsZeroADR"] = (df["ADR"] == 0).astype(float)

    for col in set(BASELINE_CATEGORICAL_FEATURES + PROFILE_CATEGORICAL_FEATURES):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def evaluate_clustering(
    X: Any,
    labels: Any,
    model: Any = None,
    *,
    sample_size: int | None = 5000,
    seed: int = DEFAULT_SEED,
    compute_scores: bool = True,
) -> dict[str, Any]:
    """Shared scorecard for all models: Silhouette, Davies-Bouldin (no -1), Inertia, and sizes."""
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1 or len(labels_arr) != X.shape[0]:
        raise ValueError("Labels must be a 1D array matching feature row count.")

    # Separate DBSCAN noise (-1) from real clusters so scores judge real clusters only.
    noise_mask = labels_arr == -1
    assigned_lbls = labels_arr[~noise_mask]
    assigned_X = X.iloc[~noise_mask] if isinstance(X, pd.DataFrame) else X[~noise_mask]
    n_clusters = len(np.unique(assigned_lbls))

    # Sample Silhouette up to 5,000 rows for speed; skip geometry scores when compute_scores=False.
    if compute_scores and 2 <= n_clusters < len(assigned_lbls):
        s_n = min(sample_size, len(assigned_lbls)) if sample_size is not None else None
        sil = float(
            silhouette_score(
                assigned_X, assigned_lbls, sample_size=s_n, random_state=seed
            )
        )
        db = float(davies_bouldin_score(assigned_X, assigned_lbls))
    else:
        sil, db = float("nan"), float("nan")

    # Count rows and % share per cluster, then extract smallest/largest real cluster balance.
    counts = pd.Series(labels_arr, name="cluster").value_counts().sort_index()
    cluster_sizes = counts.rename("count").rename_axis("cluster").reset_index()
    cluster_sizes["percentage"] = cluster_sizes["count"] / len(labels_arr) * 100.0
    real_pcts = cluster_sizes.loc[cluster_sizes["cluster"] != -1, "percentage"]
    noise_cnt = int(noise_mask.sum())

    metrics = {
        "silhouette": sil,
        "davies_bouldin": db,
        "inertia": float(model.inertia_)
        if model is not None and hasattr(model, "inertia_")
        else None,
        "n_clusters": int(n_clusters),
        "noise_count": noise_cnt,
        "noise_percentage": float(noise_cnt / len(labels_arr) * 100.0),
        "smallest_cluster_percentage": float(real_pcts.min())
        if not real_pcts.empty
        else 0.0,
        "largest_cluster_percentage": float(real_pcts.max())
        if not real_pcts.empty
        else 0.0,
    }
    return {"metrics": metrics, "cluster_sizes": cluster_sizes}


def compute_channel_ranges(
    bookings: pd.DataFrame, labels: np.ndarray
) -> tuple[str, str]:
    """Compute min-max Online TA% and Corporate+Direct% ranges across real clusters."""
    segs = bookings["MarketSegment"].astype(str).str.strip()
    df = pd.DataFrame(
        {
            "cluster": np.asarray(labels),
            "ota": (segs == "Online TA").astype(float),
            "cd": segs.isin(["Corporate", "Direct"]).astype(float),
        }
    )
    df = df[df["cluster"] != -1]
    if df.empty:
        return "0.0%-0.0%", "0.0%-0.0%"
    grp = df.groupby("cluster")[["ota", "cd"]].mean() * 100.0
    return (
        f"{grp['ota'].min():.1f}%-{grp['ota'].max():.1f}%",
        f"{grp['cd'].min():.1f}%-{grp['cd'].max():.1f}%",
    )


def profile_clusters(
    bookings: pd.DataFrame,
    labels: Any,
    *,
    numeric_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Profile clusters strictly on raw unscaled data (sizes, means, medians, top categories)."""
    labels_arr = np.asarray(labels)
    if len(bookings) != len(labels_arr):
        raise ValueError("Label count must match booking rows.")

    # 1) Attach cluster IDs to raw unscaled data and pick numeric columns to summarize.
    labeled_df = add_engineered_features(bookings)
    labeled_df["cluster"] = labels_arr
    cols = [
        c
        for c in (
            KMEANS_PROFILE_NUMERIC_FEATURES
            if numeric_columns is None
            else numeric_columns
        )
        if c in labeled_df.columns
    ]

    # 2) Count rows and % share per cluster.
    cluster_sizes = (
        labeled_df.groupby("cluster")
        .size()
        .rename("count")
        .reset_index()
        .sort_values("cluster")
        .reset_index(drop=True)
    )
    cluster_sizes["percentage"] = cluster_sizes["count"] / len(labeled_df) * 100.0

    # 3) Compute per-cluster numeric means and medians.
    grouped = labeled_df.groupby("cluster")[cols]
    numeric_means = (
        grouped.mean().reset_index().sort_values("cluster").reset_index(drop=True)
    )
    numeric_medians = (
        grouped.median().reset_index().sort_values("cluster").reset_index(drop=True)
    )

    # 4) Find top category (mode + %) per cluster, then merge everything into one summary CSV table.
    combined = cluster_sizes.copy()
    m_idx, med_idx = (
        numeric_means.set_index("cluster"),
        numeric_medians.set_index("cluster"),
    )
    for c in cols:
        combined[f"{c}_mean"] = combined["cluster"].map(m_idx[c])
        combined[f"{c}_median"] = combined["cluster"].map(med_idx[c])

    cat_cols = [c for c in PROFILE_CATEGORICAL_FEATURES if c in labeled_df.columns]
    if cat_cols:
        mode_rows = [
            {
                "cluster": cid,
                **{
                    f"{col}_mode": f"{vc.index[0]} ({vc.iloc[0] * 100:.1f}%)"
                    for col in cat_cols
                    for vc in [grp[col].value_counts(normalize=True)]
                },
            }
            for cid, grp in labeled_df.groupby("cluster")
        ]
        combined = combined.merge(pd.DataFrame(mode_rows), on="cluster", how="left")

    return {
        "cluster_sizes": cluster_sizes,
        "numeric_means": numeric_means,
        "numeric_medians": numeric_medians,
        "combined_summary": combined,
    }


def profile_outliers_vs_normal(
    bookings: pd.DataFrame, labels: np.ndarray
) -> pd.DataFrame:
    """Compare Normal Bulk (>=0) vs. Flagged Anomalies (-1) across anomaly signals and lifts."""
    df = add_engineered_features(bookings)
    is_out = np.asarray(labels) == -1
    norm, out = df[~is_out], df[is_out]

    rows = []
    for col, label, scale in DBSCAN_PROFILE_NUMERIC_SPECS:
        n_mean, o_mean = float(norm[col].mean() * scale), float(out[col].mean() * scale)
        lift = o_mean / n_mean if n_mean > 1e-6 else float("inf")
        rows.append(
            {
                "metric": label,
                "column": col,
                "normal_count": int(len(norm)),
                "outlier_count": int(len(out)),
                "normal_mean": round(n_mean, 3),
                "normal_median": round(float(norm[col].median() * scale), 3),
                "normal_max": round(float(norm[col].max() * scale), 3),
                "outlier_mean": round(o_mean, 3),
                "outlier_median": round(float(out[col].median() * scale), 3),
                "outlier_max": round(float(out[col].max() * scale), 3),
                "outlier_vs_normal_lift": round(lift, 2)
                if np.isfinite(lift)
                else 999.0,
            }
        )
    return pd.DataFrame(rows)


def fit_surrogate_tree(
    X_raw: pd.DataFrame,
    labels: Any,
    *,
    max_depth: int | None = 6,
    min_samples_leaf: int = 25,
    random_state: int = DEFAULT_SEED,
) -> tuple[DecisionTreeClassifier, list[str]]:
    """Train a depth-limited DecisionTreeClassifier on unscaled features to mimic clusters."""
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    tree.fit(X_raw, np.asarray(labels))
    return tree, list(X_raw.columns)


def train_and_score_surrogate_tree(
    X_raw: pd.DataFrame,
    labels: Any,
    *,
    max_depth: int | None = 6,
    min_samples_leaf: int = 25,
    test_size: float = 0.2,
    random_state: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """1) Run an 80/20 mock exam for honest fidelity; 2) Refit final tree on 100% of rows."""
    labels_arr = np.asarray(labels)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw,
        labels_arr,
        test_size=test_size,
        random_state=random_state,
        stratify=labels_arr,
    )
    eval_tree, _ = fit_surrogate_tree(
        X_tr,
        y_tr,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    te_pred = eval_tree.predict(X_te)

    # Fit the final 100%-data production tree used by predict.py for live explanations.
    full_tree, feat_names = fit_surrogate_tree(
        X_raw,
        labels_arr,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    return {
        "tree": full_tree,
        "feature_names": feat_names,
        "holdout_accuracy_pct": float(accuracy_score(y_te, te_pred) * 100.0),
        "holdout_macro_f1": float(f1_score(y_te, te_pred, average="macro")),
    }


def explain_tree_row(
    X_row_df: pd.DataFrame, tree: DecisionTreeClassifier, feature_names: list[str]
) -> dict[str, Any]:
    """Walk 1 booking down the surrogate tree to get its predicted cluster, purity, and rule path."""
    X_sub = X_row_df[feature_names]
    ts = tree.tree_
    leaf_id = int(tree.apply(X_sub)[0])
    nodes = tree.decision_path(X_sub).indices

    # Convert each split node visited by this booking into a readable condition string.
    vals = X_sub.iloc[0]
    rules = []
    for nid in nodes:
        if nid == leaf_id or int(ts.feature[nid]) == _tree.TREE_UNDEFINED:
            continue
        col = feature_names[int(ts.feature[nid])]
        thr, v = float(ts.threshold[nid]), float(vals[col])
        rules.append(f"{col} ({v:.2f}) {'<=' if v <= thr else '>'} {thr:.2f}")

    counts = ts.value[leaf_id][0]
    best = int(np.argmax(counts))
    return {
        "predicted_cluster": int(tree.classes_[best]),
        "leaf_purity_pct": float(counts[best] / max(float(counts.sum()), 1.0) * 100.0),
        "leaf_samples": int(ts.n_node_samples[leaf_id]),
        "rule_path": " AND ".join(rules) if rules else "ROOT",
    }
