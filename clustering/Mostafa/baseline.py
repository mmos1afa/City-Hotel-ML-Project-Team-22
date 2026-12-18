"""Step 1 Baseline: Shared 25D Mixed-Type Space (No-PCA vs. PCA=5) for K-Means & DBSCAN."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clustering.Mostafa.utils import (
    BASELINE_BINARY_FEATURES,
    BASELINE_CATEGORICAL_FEATURES,
    BASELINE_NUMERIC_FEATURES,
    DATA_PATH,
    DEFAULT_SEED,
    add_engineered_features,
    compute_channel_ranges,
    evaluate_clustering,
    load_bookings,
    profile_clusters,
)

# Fixed baseline hyperparameters shared across the Step 1 algorithm comparison.
BASELINE_K = 5
BASELINE_PCA_COMPONENTS = 5
BASELINE_DBSCAN_MIN_SAMPLES = 30
BASELINE_DBSCAN_NOPCA_EPS = 1.25
BASELINE_DBSCAN_PCA5_EPS = 0.75


def build_baseline_25d_space(bookings: pd.DataFrame, *, pca_components: int = BASELINE_PCA_COMPONENTS, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Build the 25D mixed matrix (4 scaled numeric + 2 binary + 19 one-hot) and PCA=5."""
    df = add_engineered_features(bookings)

    # Scaled encoder feeds K-Means/DBSCAN; unscaled readable encoder feeds surrogate trees.
    scaled_ct = ColumnTransformer([
        ("num", StandardScaler(), BASELINE_NUMERIC_FEATURES),
        ("bin", "passthrough", BASELINE_BINARY_FEATURES),
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), BASELINE_CATEGORICAL_FEATURES),
    ], remainder="drop", sparse_threshold=0.0)
    readable_ct = ColumnTransformer([
        ("num", "passthrough", BASELINE_NUMERIC_FEATURES),
        ("bin", "passthrough", BASELINE_BINARY_FEATURES),
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), BASELINE_CATEGORICAL_FEATURES),
    ], remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=False)

    X25 = np.asarray(scaled_ct.fit_transform(df), dtype=float)
    X25_read = pd.DataFrame(readable_ct.fit_transform(df), columns=list(readable_ct.get_feature_names_out()))

    # Fit PCA=5 and reconstruct back to measure variance kept vs lost per feature type.
    pca5 = PCA(n_components=pca_components, random_state=seed)
    X_pca5 = pca5.fit_transform(X25)
    X_hat5 = pca5.inverse_transform(X_pca5)

    slices = {"Numeric (4 scaled)": slice(0, 4), "Binary (2 passthrough)": slice(4, 6), "Categorical (19 one-hot)": slice(6, 25)}
    raw_vars = {k: float(np.var(X25[:, sl], axis=0).sum()) for k, sl in slices.items()}
    tot_var = sum(raw_vars.values())
    var_rows = []
    for k, sl in slices.items():
        kept_pct = float(np.var(X_hat5[:, sl], axis=0).sum()) / raw_vars[k] * 100.0
        var_rows.append({"feature_type": k, "n_dims": sl.stop - sl.start, "share_of_25d_var_pct": round(raw_vars[k] / tot_var * 100.0, 2), "pca5_kept_pct": round(kept_pct, 2), "pca5_lost_pct": round(100.0 - kept_pct, 2)})

    return {
        "df": df, "scaled_ct": scaled_ct, "readable_ct": readable_ct, "readable_cols": list(X25_read.columns),
        "X25": X25, "X25_readable": X25_read, "pca5": pca5, "X_pca5": X_pca5,
        "total_pca_var_pct": float(pca5.explained_variance_ratio_.sum() * 100.0), "variance_df": pd.DataFrame(var_rows),
    }


def fit_primary_baseline_models(bookings: pd.DataFrame) -> dict[str, Any]:
    """Fit all 4 primary Baseline models (K-Means + DBSCAN on No-PCA 25D and PCA-5) once."""
    space = build_baseline_25d_space(bookings)
    X25, X_pca5 = space["X25"], space["X_pca5"]

    km_nopca = KMeans(n_clusters=BASELINE_K, init="k-means++", n_init=10, max_iter=300, random_state=DEFAULT_SEED).fit(X25)
    km_pca5 = KMeans(n_clusters=BASELINE_K, init="k-means++", n_init=10, max_iter=300, random_state=DEFAULT_SEED).fit(X_pca5)
    # n_jobs=1 avoids Windows loky hangs during DBSCAN neighbor lookups.
    db_nopca = DBSCAN(eps=BASELINE_DBSCAN_NOPCA_EPS, min_samples=BASELINE_DBSCAN_MIN_SAMPLES, n_jobs=1).fit(X25)
    db_pca5 = DBSCAN(eps=BASELINE_DBSCAN_PCA5_EPS, min_samples=BASELINE_DBSCAN_MIN_SAMPLES, n_jobs=1).fit(X_pca5)

    return {
        "space": space, "km_nopca": km_nopca, "km_nopca_labels": km_nopca.labels_,
        "km_pca5": km_pca5, "km_pca5_labels": km_pca5.labels_, "db_nopca": db_nopca, "db_pca5": db_pca5,
        "km_ari": float(adjusted_rand_score(km_nopca.labels_, km_pca5.labels_)),
    }


def _summarize_baseline_run(run_id: str, model_name: str, space_lbl: str, params: str, X: np.ndarray, df: pd.DataFrame, labels: np.ndarray, *, is_primary: bool) -> dict[str, Any]:
    """Evaluate geometry scores and unscaled business spreads for one baseline run."""
    ev = evaluate_clustering(X, labels, sample_size=5000, seed=DEFAULT_SEED)["metrics"]
    nm = profile_clusters(df, labels)["numeric_means"].set_index("cluster")
    real = nm.loc[[c for c in nm.index if c != -1]] if any(c != -1 for c in nm.index) else nm
    ota_rng, cd_rng = compute_channel_ranges(df, labels)

    return {
        "run_id": run_id, "model": model_name, "representation": space_lbl, "params": params, "is_primary_baseline": is_primary,
        "silhouette": round(float(ev["silhouette"]), 4) if np.isfinite(ev["silhouette"]) else float("nan"),
        "davies_bouldin": round(float(ev["davies_bouldin"]), 4) if np.isfinite(ev["davies_bouldin"]) else float("nan"),
        "n_real_clusters": int(ev["n_clusters"]), "noise_pct": round(float(ev["noise_percentage"]), 2),
        "min_real_cluster_pct": round(float(ev["smallest_cluster_percentage"]), 2), "max_real_cluster_pct": round(float(ev["largest_cluster_percentage"]), 2),
        "cancel_range_pct": f"{real['IsCanceled'].min()*100:.1f}%-{real['IsCanceled'].max()*100:.1f}%",
        "cancel_spread_pp": round(float((real["IsCanceled"].max() - real["IsCanceled"].min()) * 100.0), 2),
        "adr_range_eur": f"{real['ADR'].min():.1f}-{real['ADR'].max():.1f}",
        "rev_range_eur": f"{real['TotalRevenue'].min():.0f}-{real['TotalRevenue'].max():.0f}",
        "max_family_pct": round(float(real["HasFamily"].max() * 100.0), 2), "ota_range": ota_rng, "corp_dir_range": cd_rng,
    }


def run_baseline(bookings: pd.DataFrame | None = None, *, data_path: Any = DATA_PATH) -> dict[str, Any]:
    """Run Step 1 Baseline K-Means (K=5) and DBSCAN eps sweeps across No-PCA (25D) and PCA-5."""
    raw_df = load_bookings(data_path) if bookings is None else bookings
    primary = fit_primary_baseline_models(raw_df)
    sp = primary["space"]
    df, X25, X_pca5 = sp["df"], sp["X25"], sp["X_pca5"]
    pca_lbl = f"PCA=5 ({sp['total_pca_var_pct']:.2f}% var)"

    rows = [
        _summarize_baseline_run("km_nopca_25d", "K-Means", "No-PCA (25D)", f"K={BASELINE_K}, n_init=10", X25, df, primary["km_nopca_labels"], is_primary=True),
        _summarize_baseline_run("km_pca5", "K-Means", pca_lbl, f"K={BASELINE_K}, n_init=10", X_pca5, df, primary["km_pca5_labels"], is_primary=True),
    ]

    # Sweep DBSCAN around the sqrt(2)=1.414 one-hot jump in 25D, and on PCA-5, reusing primary fits.
    for eps_list, X_mat, space_lbl, prim_eps, prim_mod, prefix in [
        ([1.00, 1.25, 1.50], X25, "No-PCA (25D)", BASELINE_DBSCAN_NOPCA_EPS, primary["db_nopca"], "db_nopca"),
        ([0.50, 0.75, 1.00], X_pca5, pca_lbl, BASELINE_DBSCAN_PCA5_EPS, primary["db_pca5"], "db_pca5"),
    ]:
        for eps in eps_list:
            is_prim = abs(eps - prim_eps) < 1e-6
            lbls = prim_mod.labels_ if is_prim else DBSCAN(eps=eps, min_samples=BASELINE_DBSCAN_MIN_SAMPLES, n_jobs=1).fit_predict(X_mat)
            rows.append(_summarize_baseline_run(f"{prefix}_eps{eps:.2f}", "DBSCAN", space_lbl, f"eps={eps:.2f}, min={BASELINE_DBSCAN_MIN_SAMPLES}", X_mat, df, lbls, is_primary=is_prim))

    summary_df = pd.DataFrame(rows)
    show_cols = ["run_id", "model", "representation", "params", "silhouette", "davies_bouldin", "n_real_clusters", "noise_pct", "min_real_cluster_pct", "max_real_cluster_pct", "cancel_range_pct", "adr_range_eur", "rev_range_eur"]
    print("=== STEP 1 SHARED 25D MIXED-TYPE BASELINE (No-PCA vs. PCA-5) ===")
    print(f"Encoded Shape: {X25.shape} | PCA=5 Total Variance Kept: {sp['total_pca_var_pct']:.2f}%")
    print(sp["variance_df"].to_string(index=False))
    print("\n--- Baseline Model Metrics & Unscaled Business Spreads ---")
    print(summary_df[show_cols].to_string(index=False))
    print(f"\nBaseline K-Means Agreement (No-PCA 25D vs. PCA-5): ARI = {primary['km_ari']:.4f}")

    return {"space": sp, "primary": primary, "summary_df": summary_df, "km_nopca_labels": primary["km_nopca_labels"], "km_pca5_labels": primary["km_pca5_labels"], "km_ari": primary["km_ari"]}


if __name__ == "__main__":
    run_baseline()
