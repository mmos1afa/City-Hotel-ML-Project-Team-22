"""Unified presentation visual generator for Baseline, Tuned K-Means, Validation, and Tuned DBSCAN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

# Headless Agg backend exports PNGs cleanly without opening interactive GUI windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from clustering.Mostafa.baseline import (
    BASELINE_DBSCAN_MIN_SAMPLES,
    BASELINE_DBSCAN_NOPCA_EPS,
    BASELINE_DBSCAN_PCA5_EPS,
    BASELINE_K,
    BASELINE_PCA_COMPONENTS,
    build_baseline_25d_space,
    run_baseline,
)
from clustering.Mostafa.dbscan_tuned import (
    MANUAL_DBSCAN_EPS,
    MANUAL_DBSCAN_MIN_SAMPLES,
    TUNED_DBSCAN_EPS,
    TUNED_DBSCAN_MIN_SAMPLES,
    fit_tuned_dbscan,
)
from clustering.Mostafa.kmeans_tuned import (
    KMEANS_PERSONAS,
    build_kmeans_preprocessor,
    fit_tuned_kmeans,
    validate_kmeans_stability,
)
from clustering.Mostafa.utils import (
    DATA_PATH,
    DBSCAN_INPUT_FEATURES,
    DEFAULT_SEED,
    KMEANS_INPUT_FEATURES,
    OUTPUT_DIR,
    add_engineered_features,
    evaluate_clustering,
    fit_surrogate_tree,
    load_bookings,
    profile_clusters,
    profile_outliers_vs_normal,
)


def _plot_baseline_comparison(
    variance_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    total_pca_var_pct: float,
    out_path: Path,
) -> None:
    """Plot shared 25D mixed-type variance loss, Baseline vs Tuned geometry, and DBSCAN sqrt(2) cliff."""
    # Panel 1: compare how much variance PCA=5 retains for Numeric vs Binary vs Categorical blocks.
    # Panel 1 scatter: 8D scaled bookings projected to 2D PCA with extreme anomalies annotated.
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=150)

    ftypes = ["Numeric\n(4 scaled)", "Binary\n(2 pass)", "Categorical\n(19 one-hot)"]
    shares_25d = variance_df["share_of_25d_var_pct"].tolist()
    kept_pca5 = variance_df["pca5_kept_pct"].tolist()
    x1, w = np.arange(len(ftypes)), 0.36

    ax1.bar(x1 - w / 2, shares_25d, width=w, color="#4a7fb5", label="Share of 25D Variance (%)")
    ax1.bar(x1 + w / 2, kept_pca5, width=w, color="#d95f02", label=f"Retained by PCA=5 ({total_pca_var_pct:.1f}% total)")
    for i, (sh, kp) in enumerate(zip(shares_25d, kept_pca5)):
        ax1.text(i - w / 2, sh + 1.8, f"{sh:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1f4e79")
        ax1.text(i + w / 2, kp + 1.8, f"{kp:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9c3f00")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ftypes, fontsize=9.2)
    ax1.set_ylabel("Percentage (%)", fontsize=9.8)
    ax1.set_ylim(0, 114)
    ax1.set_title("1. Mixed Feature Types & PCA-5 Loss\n(PCA keeps numerics, drops ~62-69% binary/cat)", fontsize=10.3, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.95)
    ax1.grid(axis="y", linestyle="--", alpha=0.28)

    # Panel 2: compare internal Silhouette and Davies-Bouldin between Mixed Baseline and Tuned K-Means.
    primary = summary_df[summary_df["is_primary_baseline"] == True].set_index("run_id")  # noqa: E712
    labels2 = ["KM Base\nNo-PCA\n(25D)", "KM Base\nPCA=5\n(80.5%)", "KM Tuned\nclip-YJ\n(PCA=3)", "DB Base\nNo-PCA\n(eps=1.25)", "DB Base\nPCA=5\n(eps=0.75)"]
    sil_vals = [float(primary.loc["km_nopca_25d", "silhouette"]), float(primary.loc["km_pca5", "silhouette"]), 0.3601, float(primary.loc["db_nopca_eps1.25", "silhouette"]), float(primary.loc["db_pca5_eps0.75", "silhouette"])]
    db_vals = [float(primary.loc["km_nopca_25d", "davies_bouldin"]), float(primary.loc["km_pca5", "davies_bouldin"]), 0.8922, float(primary.loc["db_nopca_eps1.25", "davies_bouldin"]), float(primary.loc["db_pca5_eps0.75", "davies_bouldin"])]
    x2 = np.arange(len(labels2))
    ax2.bar(x2 - w / 2, sil_vals, width=w, color="#2ca02c", label="Silhouette (higher = better)")
    ax2.bar(x2 + w / 2, db_vals, width=w, color="#7b4f9d", label="Davies-Bouldin (lower = better)")
    for i, (sv, dv) in enumerate(zip(sil_vals, db_vals)):
        ax2.text(i - w / 2, sv + 0.03, f"{sv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1b6b1b")
        ax2.text(i + w / 2, dv + 0.03, f"{dv:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#532d73")
    ax2.axvline(2.5, color="#64748b", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=8.3)
    ax2.set_ylabel("Internal Score Value", fontsize=9.8)
    ax2.set_ylim(0, 2.08)
    ax2.set_title("2. Cluster Separation: Mixed Baseline vs. Tuned\n(Mixed binary/one-hot noise degrades Euclidean geometry)", fontsize=10.3, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)

    # Panel 3: show DBSCAN fracturing at eps<=1.25 and collapsing at eps=1.50 due to the sqrt(2) one-hot jump.
    sweep_ids = [("db_nopca_eps1.00", "No-PCA\neps=1.00", "#c94c4c"), ("db_nopca_eps1.25", "No-PCA\neps=1.25", "#c94c4c"), ("db_nopca_eps1.50", "No-PCA\neps=1.50", "#8b0000"), ("db_pca5_eps0.50", "PCA-5\neps=0.50", "#3b76a8"), ("db_pca5_eps0.75", "PCA-5\neps=0.75", "#3b76a8"), ("db_pca5_eps1.00", "PCA-5\neps=1.00", "#1f4e79")]
    all_idx = summary_df.set_index("run_id")
    x3 = np.arange(len(sweep_ids))
    k_counts = [int(all_idx.loc[r, "n_real_clusters"]) for r, _, _ in sweep_ids]
    max_pcts = [float(all_idx.loc[r, "max_real_cluster_pct"]) for r, _, _ in sweep_ids]
    noise_pcts = [float(all_idx.loc[r, "noise_pct"]) for r, _, _ in sweep_ids]
    ax3.bar(x3, k_counts, width=0.56, color=[c for _, _, c in sweep_ids], alpha=0.88)
    for i, (kc, mp, npct) in enumerate(zip(k_counts, max_pcts, noise_pcts)):
        ax3.text(i, kc + 2.2, f"K={kc}\nmax {mp:.0f}%\nn={npct:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.axvline(2.5, color="#334155", linestyle="--", linewidth=1.1)
    ax3.annotate("One-hot cliff\n(sqrt(2) = 1.414):\n55 shards -> 98.8% blob", xy=(2.0, 19.0), xytext=(1.58, 72.0), fontsize=7.9, fontweight="bold", color="#8b0000", ha="center", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff5f5", "edgecolor": "#e0a0a0"}, arrowprops={"arrowstyle": "->", "color": "#8b0000", "lw": 1.0})
    ax3.set_xticks(x3)
    ax3.set_xticklabels([l for _, l, _ in sweep_ids], fontsize=8.3)
    ax3.set_ylabel("Number of DBSCAN Clusters Found", fontsize=9.8)
    ax3.set_ylim(0, 114)
    ax3.set_title("3. DBSCAN Mixed-Type Cliff (No-PCA vs. PCA-5)\n(25D discrete jumps cause fragmentation then sudden collapse)", fontsize=10.3, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.28)

    fig.suptitle("Shared 25D Mixed-Type Baseline: 4 StandardScaled Numeric + 2 Binary + 19 One-Hot Categorical (H2_cleaned3, 53,273 Rows)", fontsize=12.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.83, bottom=0.14, wspace=0.23)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_kmeans_pca3_and_profiles(
    bookings: pd.DataFrame,
    km_res: dict[str, Any],
    output_dir: Path,
) -> None:
    """Plot Tuned K-Means PCA=3 clusters, companion profile table, and per-feature variance breakdown."""
    X_raw, X_pca3 = km_res["X_raw"], km_res["X_proc"]
    pca3 = km_res["preprocessor"].named_steps["pca"]
    labels, model = km_res["labels"], km_res["model"]
    met = km_res["evaluation"]["metrics"]

    # 1) 2D + 3D PCA Cluster Grid (sample 12,000 points so scatter plots stay fast and readable)
    coords = np.asarray(X_pca3, dtype=float)
    rng = np.random.default_rng(DEFAULT_SEED)
    idx = rng.choice(len(coords), size=min(12000, len(coords)), replace=False)
    plot_coords, plot_lbls = coords[idx], labels[idx]
    evr = pca3.explained_variance_ratio_ * 100.0
    pc_names = [f"PC1 ({evr[0]:.1f}%)", f"PC2 ({evr[1]:.1f}%)", f"PC3 ({evr[2]:.1f}%)"]
    cmap = plt.get_cmap("tab10")
    u_lbls = sorted(set(labels.tolist()))
    cmap_map = {c: cmap(i % 10) for i, c in enumerate(u_lbls)}

    fig = plt.figure(figsize=(13.5, 10.8), dpi=150)
    for i, j, pos in [(0, 1, 1), (0, 2, 2), (1, 2, 3)]:
        ax = fig.add_subplot(2, 2, pos)
        for c in u_lbls:
            m = plot_lbls == c
            pct = float(np.mean(labels == c) * 100.0)
            ax.scatter(plot_coords[m, i], plot_coords[m, j], s=9, alpha=0.35, color=cmap_map[c], label=f"C{c} ({pct:.1f}%)", edgecolors="none")
        ax.scatter(model.cluster_centers_[:, i], model.cluster_centers_[:, j], s=140, marker="*", color="black", edgecolor="white", linewidth=0.9, zorder=15, label="Centroids")
        ax.set_xlabel(pc_names[i], fontsize=9.5)
        ax.set_ylabel(pc_names[j], fontsize=9.5)
        ax.set_title(f"{pc_names[i]} vs {pc_names[j]}", fontsize=10.5, fontweight="bold")
        ax.grid(linestyle="--", alpha=0.25)
        if pos == 1:
            ax.legend(loc="best", fontsize=7.5, markerscale=1.4, framealpha=0.92, ncol=2)

    # Bottom-right subplot: 3D view of all 3 PCA axes together.
    ax3d = fig.add_subplot(2, 2, 4, projection="3d")
    for c in u_lbls:
        m = plot_lbls == c
        ax3d.scatter(plot_coords[m, 0], plot_coords[m, 1], plot_coords[m, 2], s=6, alpha=0.28, color=cmap_map[c])
    ax3d.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], model.cluster_centers_[:, 2], s=160, marker="*", color="black", edgecolor="white", linewidth=0.9, zorder=15)
    ax3d.set_xlabel(pc_names[0], fontsize=8.5)
    ax3d.set_ylabel(pc_names[1], fontsize=8.5)
    ax3d.set_zlabel(pc_names[2], fontsize=8.5)
    ax3d.set_title("3D PCA Space (72.5% Var Kept)", fontsize=10.5, fontweight="bold")
    ax3d.view_init(elev=22, azim=132)
    fig.suptitle(f"Tuned K-Means (K=7) on clip_yeo_johnson + PCA=3 ({pca3.explained_variance_ratio_.sum()*100:.1f}% var) | Sil={met['silhouette']:.4f}, DB={met['davies_bouldin']:.4f}", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_dir / "pca3_clip_yeo_johnson_kmeans_clusters.png", dpi=150)
    plt.close(fig)

    # 2) Companion Profile Summary Table + Cancel% / ADR Bars (uses OTA% and Corp+Dir% instead of mode)
    prof = profile_clusters(bookings, labels)
    sz, mn = prof["cluster_sizes"].set_index("cluster"), prof["numeric_means"].set_index("cluster")
    segs = bookings["MarketSegment"].astype(str).str.strip()
    ch = pd.DataFrame({"cluster": labels, "is_ota": (segs == "Online TA").to_numpy(dtype=float), "is_cd": segs.isin(["Corporate", "Direct"]).to_numpy(dtype=float)}).groupby("cluster")[["is_ota", "is_cd"]].mean() * 100.0

    rows_txt, c_names, c_vals, a_vals = [], [], [], []
    for cid in sorted(sz.index):
        r = mn.loc[cid]
        c_pct, a_val = float(r["IsCanceled"] * 100.0), float(r["ADR"])
        rows_txt.append([f"Cluster {cid}", f"{sz.loc[cid, 'percentage']:.2f}%", f"{r['LeadTime']:.1f}d", f"{r['TotalNights']:.2f}", f"{r['WeekendRatio']:.2f}", f"{r['TotalGuests']:.2f}", f"{r['TotalOfSpecialRequests']:.2f}", f"{c_pct:.1f}%", f"€{a_val:.1f}", f"€{r['TotalRevenue']:.0f}", f"{r['HasFamily']*100:.1f}%", f"{r['IsRepeatedGuest']*100:.1f}%", f"{ch.loc[cid, 'is_ota']:.1f}%", f"{ch.loc[cid, 'is_cd']:.1f}%"])
        c_names.append(f"Cluster {cid}")
        c_vals.append(c_pct)
        a_vals.append(a_val)

    fig = plt.figure(figsize=(15.5, 8.6), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28)
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")
    ax_tbl.set_title(f"Tuned K-Means (clip_yeo_johnson + PCA=3, K=7) — Sil={met['silhouette']:.4f}, DB={met['davies_bouldin']:.4f}, Range={met['smallest_cluster_percentage']:.1f}%-{met['largest_cluster_percentage']:.1f}%", fontsize=12.5, fontweight="bold", pad=10)
    tbl = ax_tbl.table(cellText=rows_txt, colLabels=["Cluster", "Share", "Lead", "Nights", "Wknd", "Guests", "Req", "Cancel%", "ADR", "Revenue", "Family%", "Repeat%", "OTA%", "Corp+Dir%"], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    tbl.scale(1.0, 1.45)
    # Style header row dark slate and alternate zebra shading on data rows.
    for (ri, _), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor("#1f2e3d")
            cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 0:
            cell.set_facecolor("#f4f6f9")

    # Horizontal Cancel% bar chart (left) and ADR EUR bar chart (right) below the table.
    y = np.arange(len(c_names))
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.barh(y, c_vals, color="#d95f02", height=0.64)
    ax_c.axvline(float(bookings["IsCanceled"].mean() * 100.0), color="#444444", linestyle="--", linewidth=1.2, label="Dataset avg (30.1%)")
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(c_names, fontsize=8.5)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Held-Out Cancellation Rate (%)", fontsize=9.5)
    ax_c.set_title(f"Cancellation Risk Spread ({min(c_vals):.1f}% - {max(c_vals):.1f}%)", fontsize=10.5, fontweight="bold")
    ax_c.set_xlim(0, max(52.0, max(c_vals) + 6.0))
    ax_c.legend(loc="lower right", fontsize=8)
    ax_c.grid(axis="x", linestyle="--", alpha=0.3)

    ax_a = fig.add_subplot(gs[1, 1])
    ax_a.barh(y, a_vals, color="#1b9e77", height=0.64)
    ax_a.axvline(float(bookings["ADR"].mean()), color="#444444", linestyle="--", linewidth=1.2, label="Dataset avg (€111.2)")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(c_names, fontsize=8.5)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Held-Out Mean ADR (€)", fontsize=9.5)
    ax_a.set_title(f"Mean Daily Rate Spread (€{min(a_vals):.1f} - €{max(a_vals):.1f})", fontsize=10.5, fontweight="bold")
    ax_a.set_xlim(0, max(150.0, max(a_vals) + 18.0))
    ax_a.legend(loc="lower right", fontsize=8)
    ax_a.grid(axis="x", linestyle="--", alpha=0.3)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.08)
    fig.savefig(output_dir / "pca3_clip_yeo_johnson_kmeans_profile_summary.png", dpi=150)
    plt.close(fig)

    # 3) Feature Variance Breakdown + Loadings Heatmap (kept in aligned top-to-bottom feature order)
    vals = np.asarray(build_kmeans_preprocessor(pca_components=None).fit_transform(X_raw), dtype=float)
    f_var = np.var(vals, axis=0, ddof=1)
    pc_contrib = ((pca3.components_ ** 2) * pca3.explained_variance_[:, None] / f_var[None, :]) * 100.0
    var_df = pd.DataFrame(
        {
            "feature": KMEANS_INPUT_FEATURES,
            "pc1_var_pct": pc_contrib[0],
            "pc2_var_pct": pc_contrib[1],
            "pc3_var_pct": pc_contrib[2],
            "total_kept_pct": pc_contrib.sum(axis=0),
            "lost_pct": 100.0 - pc_contrib.sum(axis=0),
            "pc1_loading": pca3.components_[0],
            "pc2_loading": pca3.components_[1],
            "pc3_loading": pca3.components_[2],
        }
    ).sort_values("total_kept_pct", ascending=False).reset_index(drop=True)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=150)
    yf = np.arange(len(var_df))
    p1, p2, p3, lst = var_df["pc1_var_pct"].to_numpy(), var_df["pc2_var_pct"].to_numpy(), var_df["pc3_var_pct"].to_numpy(), var_df["lost_pct"].to_numpy()
    ax_l.barh(yf, p1, color="#1f77b4", label="PC1 (32.3%)")
    ax_l.barh(yf, p2, left=p1, color="#ff7f0e", label="PC2 (21.7%)")
    ax_l.barh(yf, p3, left=p1 + p2, color="#2ca02c", label="PC3 (18.6%)")
    ax_l.barh(yf, lst, left=p1 + p2 + p3, color="#e0e0e0", hatch="//", edgecolor="#bdbdbd", label="Lost in PC4+PC5")
    for idx_y, row in var_df.iterrows():
        ax_l.text(101.5, idx_y, f"{row['total_kept_pct']:.1f}% kept", va="center", ha="left", fontsize=9, fontweight="bold", color="#222222")
    ax_l.set_yticks(yf)
    ax_l.set_yticklabels(var_df["feature"], fontsize=10)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0, 124)
    ax_l.set_xlabel("Percentage of Feature Variance (%)", fontsize=10)
    ax_l.set_title("Per-Feature Variance Kept vs. Lost (PCA=3 -> 72.5% Total)", fontsize=11, fontweight="bold")
    ax_l.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax_l.grid(axis="x", linestyle="--", alpha=0.25)

    # Draw PCA feature loadings heatmap so positive/negative feature weights are easy to scan.
    load_mat = var_df[["pc1_loading", "pc2_loading", "pc3_loading"]].to_numpy()
    im = ax_r.imshow(load_mat, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax_r.set_xticks([0, 1, 2])
    ax_r.set_xticklabels([f"PC1\n({evr[0]:.1f}%)", f"PC2\n({evr[1]:.1f}%)", f"PC3\n({evr[2]:.1f}%)"], fontsize=9.5)
    ax_r.set_yticks(yf)
    ax_r.set_yticklabels(var_df["feature"], fontsize=10)
    ax_r.set_title("PCA(3) Feature Loadings Heatmap", fontsize=11, fontweight="bold")
    for r_i in range(load_mat.shape[0]):
        for c_i in range(load_mat.shape[1]):
            v = load_mat[r_i, c_i]
            ax_r.text(c_i, r_i, f"{v:+.3f}", ha="center", va="center", color="white" if abs(v) > 0.45 else "black", fontsize=9.5, fontweight="bold")
    fig.colorbar(im, ax=ax_r, fraction=0.046, pad=0.04, label="Loading")
    fig.suptitle("clip_yeo_johnson + PCA=3 Variance Breakdown (Aligned Feature Order)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_dir / "pca3_clip_yeo_johnson_feature_variance.png", dpi=150)
    plt.close(fig)


def _plot_stability_validation(val: dict[str, Any], out_path: Path) -> None:
    """Plot 2015-2016 vs Jan-Aug 2017 generalization and 10-seed / subsample ARI stability."""
    df = val["comparison_df"]
    # Left: Train vs 2017 share drift; Middle: held-out Cancel% rank consistency; Right: 10-seed/subsample ARI boxplots.
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.6), dpi=150)
    x, w = np.arange(len(df)), 0.36

    # Panel 1: compare cluster share percentages between 2015-2016 and Jan-Aug 2017.
    ax1.bar(x - w / 2, df["train_pct"], width=w, color="#1f77b4", label="Train (2015-2016)")
    ax1.bar(x + w / 2, df["test_pct"], width=w, color="#ff7f0e", label="Unseen Test (2017 Jan-Aug)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"C{c}" for c in df["cluster"]], fontsize=9.5)
    ax1.set_ylabel("Cluster Share (%)", fontsize=10)
    ax1.set_ylim(0, max(df["train_pct"].max(), df["test_pct"].max()) + 4.8)
    ax1.set_title(f"Aligned Share Stability (2015-16 vs Jan-Aug 2017)\nMax drift: {val['max_abs_share_drift_pp']:.2f} pp (C2 peak summer) | TVD: {val['tvd_pct']:.2f}%", fontsize=10.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.95)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 2: sort clusters by Train Cancel% to verify risk ordering stays consistent in 2017.
    df_c = df.sort_values("train_cancel_pct").reset_index(drop=True)
    y = np.arange(len(df_c))
    ax2.barh(y - w / 2, df_c["train_cancel_pct"], height=w, color="#2b5c8f", label="Train (2015-2016)")
    ax2.barh(y + w / 2, df_c["test_cancel_pct"], height=w, color="#d95f02", label="Unseen Test (2017 Jan-Aug)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"C{c} ({KMEANS_PERSONAS[int(c)]['short_name']})" for c in df_c["cluster"]], fontsize=8.5)
    ax2.set_xlabel("Held-Out Cancellation Rate (%)", fontsize=10)
    ax2.set_xlim(0, max(df_c["train_cancel_pct"].max(), df_c["test_cancel_pct"].max()) + 8.0)
    ax2.set_title(f"Held-Out Rank Consistency (2015-16 -> 2017)\nSpearman rho: Cancel={val['spearman_cancel_rho']:.3f}, ADR={val['spearman_adr_rho']:.3f}, Rev={val['spearman_rev_rho']:.3f}", fontsize=10.0, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.3, framealpha=0.95)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.text(0.98, 0.24, f"2017 Tree D6 fidelity: {val['test_2017_tree_d6_acc']*100:.2f}%\n2017 Tree D10 fidelity: {val['test_2017_tree_d10_acc']*100:.2f}%", transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.2, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"})

    data_bp = [val["pairwise_seed_aris"], val["sub_vs_full_aris"], val["pairwise_sub_aris"]]
    # Use showfliers=False so hollow outlier rings do not overlap our jittered ARI points.
    bp = ax3.boxplot(data_bp, patch_artist=True, widths=0.45, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#2ca02c", "#1f77b4", "#9467bd"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for idx_bp, vals_bp in enumerate(data_bp, start=1):
        ax3.scatter(np.linspace(idx_bp - 0.12, idx_bp + 0.12, len(vals_bp)), vals_bp, s=16, color="#222222", alpha=0.65, zorder=5)
        ax3.text(idx_bp, min(vals_bp) - 0.015, f"mean {np.mean(vals_bp):.3f}\nmin {np.min(vals_bp):.3f}", ha="center", va="top", fontsize=8.0, fontweight="bold")
    low_y = min(min(v) for v in data_bp)
    ax3.set_xticks([1, 2, 3])
    ax3.set_xticklabels(["10-Seed\nPairwise ARI\n(45 pairs)", "80% Subsample\nvs Full Seed-42\n(5 fits)", "80% Subsample\nPairwise ARI\n(10 pairs)"], fontsize=8.8)
    ax3.set_ylabel("Adjusted Rand Index (ARI)", fontsize=10)
    ax3.set_ylim(max(0.0, low_y - 0.06), 1.03)
    ax3.set_title(f"K-Means (K=7) Initialization & Subsample Stability\nInertia CV across 10 seeds: {val['inertia_cv_pct']:.4f}%", fontsize=10.2, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Locked Pipeline Audit: behavioral_num_5 -> clip_yeo_johnson -> PCA(3) -> K-Means(K=7)", fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_dbscan_visuals(db_res: dict[str, Any], output_dir: Path) -> None:
    """Generate both DBSCAN Outlier Screening visuals (3-panel scatter + lift/triggers bar)."""
    df_anom, X_std, labels = db_res["df_anom"], db_res["X_std"], db_res["labels"]
    nvo, reasons_df = db_res["norm_vs_out"], db_res["reasons_df"]

    # 1) 3-Panel Cluster vs Outlier Scatter (2D PCA display + raw LeadTime/Nights + Changes/Waitlist)
    pca2 = PCA(n_components=2, random_state=DEFAULT_SEED)
    coords2 = pca2.fit_transform(X_std)
    evr = pca2.explained_variance_ratio_ * 100.0
    is_out = labels == -1
    norm_idx = np.flatnonzero(~is_out)
    norm_s = np.random.default_rng(DEFAULT_SEED).choice(norm_idx, size=min(12000, len(norm_idx)), replace=False)
    out_idx = np.flatnonzero(is_out)

    # Panel 1 scatter: 7D scaled bookings projected to 2D PCA with extreme anomalies annotated.
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=150)
    ax1.scatter(coords2[norm_s, 0], coords2[norm_s, 1], s=9, color="#4a7fb5", alpha=0.22, edgecolors="none", label=f"Normal Bulk (>=0, {len(norm_idx):,} | {100.0 - is_out.mean()*100:.2f}%)")
    ax1.scatter(coords2[out_idx, 0], coords2[out_idx, 1], s=20, color="#c91d2b", marker="x", linewidths=1.0, alpha=0.72, zorder=10, label=f"Flagged Anomalies (-1, {len(out_idx):,} | {is_out.mean()*100:.2f}%)")
    for lbl_txt, pos_i, (dx, dy) in [("10 Babies", int(df_anom["Babies"].idxmax()), (-58, 16)), ("21 Prev Cancels", int(df_anom["PreviousCancellations"].idxmax()), (12, 16)), ("391d Waitlist", int(df_anom["DaysInWaitingList"].idxmax()), (10, -24))]:
        ax1.annotate(lbl_txt, xy=(float(coords2[pos_i, 0]), float(coords2[pos_i, 1])), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold", color="#8b0000", arrowprops={"arrowstyle": "->", "color": "#8b0000", "lw": 0.9}, zorder=12)
    ax1.set_xlabel(f"PCA Display PC1 ({evr[0]:.1f}% var)", fontsize=9.5)
    ax1.set_ylabel(f"PCA Display PC2 ({evr[1]:.1f}% var)", fontsize=9.5)
    ax1.set_xlim(-13.5, 32.0)
    ax1.set_ylim(-6.5, 22.0)
    ax1.set_title("7D Unclipped Space (2D PCA Display)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    ax1.grid(linestyle="--", alpha=0.25)

    # Panel 2 scatter: unclipped LeadTime vs TotalNights highlighting >=14n stays and >=365d holds.
    lookup = nvo.set_index("column")
    rc = reasons_df.set_index("audit_trigger")
    lead, nights = df_anom["LeadTime"].to_numpy(), df_anom["TotalNights"].to_numpy()
    ax2.scatter(lead[norm_s], nights[norm_s], s=9, color="#4a7fb5", alpha=0.22, edgecolors="none")
    ax2.scatter(lead[out_idx], nights[out_idx], s=20, color="#c91d2b", marker="x", linewidths=1.0, alpha=0.72, zorder=10)
    ax2.axhline(14, color="#6a1b9a", linestyle="--", linewidth=1.1, alpha=0.85)
    ax2.axvline(365, color="#b26a00", linestyle="--", linewidth=1.1, alpha=0.85)
    ax2.text(18, 45.5, f"Ultra-Long Stays (>=14 nights)\n{int(rc.loc['Ultra-Long Stay (TotalNights >= 14)', 'flagged_count']):,} flagged | {float(rc.loc['Ultra-Long Stay (TotalNights >= 14)', 'cancel_pct']):.1f}% cancel", fontsize=8.0, color="#4a148c", fontweight="bold", va="top", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8f5fc", "edgecolor": "#c5b3e6"})
    ax2.text(376, 33.5, f"Advance Holds\n(>=365d)\n{float(rc.loc['Extreme Advance Hold (LeadTime >= 365)', 'cancel_pct']):.1f}% cancel", fontsize=8.0, color="#8a5200", fontweight="bold", va="top", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff9ef", "edgecolor": "#e6c99c"})
    ax2.set_xlabel("LeadTime (days, unclipped)", fontsize=9.5)
    ax2.set_ylabel("TotalNights (unclipped)", fontsize=9.5)
    ax2.set_xlim(-15, 650)
    ax2.set_ylim(-1.5, 51)
    ax2.set_title("Real Features: LeadTime vs. TotalNights", fontsize=10.5, fontweight="bold")
    ax2.grid(linestyle="--", alpha=0.25)

    # Panel 3 scatter: unclipped BookingChanges vs DaysInWaitingList highlighting heavy modifiers.
    chg, wait = df_anom["BookingChanges"].to_numpy(), df_anom["DaysInWaitingList"].to_numpy()
    ax3.scatter(chg[norm_s], wait[norm_s], s=9, color="#4a7fb5", alpha=0.22, edgecolors="none")
    ax3.scatter(chg[out_idx], wait[out_idx], s=20, color="#c91d2b", marker="x", linewidths=1.0, alpha=0.72, zorder=10)
    ax3.axvline(3, color="#2e7d32", linestyle="--", linewidth=1.1, alpha=0.85)
    ax3.axhline(10, color="#00695c", linestyle="--", linewidth=1.1, alpha=0.85)
    ax3.text(3.4, 365, f"Chronic Modifiers (>=3 changes)\n{int(rc.loc['Chronic Modifier (BookingChanges >= 3)', 'flagged_count']):,} flagged | {float(lookup.loc['BookingChanges', 'outlier_vs_normal_lift']):.2f}x lift", fontsize=8.0, color="#1b5e20", fontweight="bold", va="top", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f2faf2", "edgecolor": "#b7deb9"})
    ax3.text(6.5, 190, f"Waitlist Blocks (>0d)\n{int(rc.loc['Waitlist Block (DaysInWaitingList > 0)', 'flagged_count']):,} flagged | {float(lookup.loc['DaysInWaitingList', 'outlier_vs_normal_lift']):.1f}x lift", fontsize=8.0, color="#004d40", fontweight="bold", va="center", bbox={"boxstyle": "round,pad=0.25", "facecolor": "#effaf8", "edgecolor": "#a6dbd3"})
    ax3.set_xlabel("BookingChanges (unclipped)", fontsize=9.5)
    ax3.set_ylabel("DaysInWaitingList (unclipped)", fontsize=9.5)
    ax3.set_xlim(-0.8, 19.5)
    ax3.set_ylim(-15, 415)
    ax3.set_title("Real Features: BookingChanges vs. Waitlist", fontsize=10.5, fontweight="bold")
    ax3.grid(linestyle="--", alpha=0.25)

    fig.suptitle(f"Tuned DBSCAN Outlier Screening (eps={TUNED_DBSCAN_EPS:.4f}, min_samples={TUNED_DBSCAN_MIN_SAMPLES}): Normal Bulk ({100.0 - db_res['noise_pct']:.2f}%) vs. Flagged Suspicious/Extreme Outliers (-1, {db_res['noise_pct']:.2f}%)", fontsize=12.4, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.85, bottom=0.12, wspace=0.22)
    fig.savefig(output_dir / "dbscan_anomaly_clusters_visual.png", dpi=150)
    plt.close(fig)

    # 2) Lift Multiplier + Audit Trigger Bar Chart (log-scale mean multipliers on left, trigger counts on right)
    plot_lifts = sorted([(lbl, float(lookup.loc[c, "outlier_vs_normal_lift"]), float(lookup.loc[c, "outlier_mean"]), float(lookup.loc[c, "normal_mean"])) for c, lbl in [("DaysInWaitingList", "DaysInWaitingList"), ("PreviousCancellations", "PreviousCancellations"), ("Babies", "Babies"), ("BookingChanges", "BookingChanges"), ("IsZeroADR", "Zero-ADR Rate (ADR=0)"), ("TotalNights", "TotalNights"), ("LeadTime", "LeadTime"), ("IsCanceled", "Cancel Rate (Held-Out)")]], key=lambda item: item[1], reverse=True)
    # Left subplot: log-scale multiplier bars (outlier mean / normal mean).
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=150)
    yl = np.arange(len(plot_lifts))
    lifts = [it[1] for it in plot_lifts]
    axl.barh(yl, lifts, color=["#b2182b" if v >= 5 else "#ef8a62" if v >= 2 else "#4393c3" for v in lifts], height=0.62)
    axl.set_xscale("log")
    axl.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="1.0x (Same as Normal)")
    axl.set_yticks(yl)
    axl.set_yticklabels([it[0] for it in plot_lifts], fontsize=9.5)
    axl.invert_yaxis()
    axl.set_xlabel("Outlier (-1) / Normal (>=0) Mean Multiplier (Log Scale)", fontsize=10)
    axl.set_xlim(0.7, max(lifts) * 18.0)
    axl.set_title(f"Anomaly Signal Strength (-1 vs Normal)\nOutliers = {db_res['n_outliers']:,} / {len(df_anom):,} ({db_res['noise_pct']:.2f}%)", fontsize=10.8, fontweight="bold")
    axl.legend(loc="lower right", fontsize=8.5)
    axl.grid(axis="x", linestyle="--", alpha=0.3)
    for idx_y, (_, lv, om, nm) in enumerate(plot_lifts):
        axl.text(lv * 1.12, idx_y, f"{lv:.1f}x ({om:.2f} vs {nm:.2f})", va="center", ha="left", fontsize=8.3, fontweight="bold")

    # Right subplot: count and Cancel% of flagged bookings per concrete audit trigger.
    y2 = np.arange(len(reasons_df))
    c2 = reasons_df["flagged_count"].to_numpy()
    axr.barh(y2, c2, color="#2b5c8f", height=0.62)
    axr.set_yticks(y2)
    axr.set_yticklabels([t.replace("DaysInWaitingList > 0", "Wait > 0").replace("BookingChanges >= 3", "Changes >= 3").replace("PreviousCancellations >= 1", "PrevCancel >= 1").replace("Babies >= 1 or Guests >= 5", "Babies >= 1 / Guests >= 5").replace("ADR >= 250", "ADR >= EUR 250").replace("ADR == 0", "ADR = 0").replace("TotalNights >= 14", "Nights >= 14").replace("LeadTime >= 365", "Lead >= 365d") for t in reasons_df["audit_trigger"]], fontsize=8.8)
    axr.invert_yaxis()
    axr.set_xlabel("Flagged Anomalies (Bookings Count; tags can overlap)", fontsize=10)
    axr.set_xlim(0, max(c2) * 1.55)
    axr.set_title("What DBSCAN (-1) Catches: Concrete Audit Triggers\n(Held-Out Cancel % annotated per trigger)", fontsize=10.8, fontweight="bold")
    axr.grid(axis="x", linestyle="--", alpha=0.3)
    for idx_y, row in reasons_df.iterrows():
        axr.text(int(row["flagged_count"]) + max(c2) * 0.02, idx_y, f"{int(row['flagged_count']):,} ({float(row['pct_of_anomalies']):.1f}%) | Cancel {float(row['cancel_pct']):.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold")

    fig.suptitle(f"Step 2 Tuned DBSCAN (Constrained Optuna): Outlier & Suspicious-Booking Screening (eps={TUNED_DBSCAN_EPS:.4f}, min_samples={TUNED_DBSCAN_MIN_SAMPLES}, 7 Unclipped Features)", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_dir / "dbscan_anomaly_screening_summary.png", dpi=150)
    plt.close(fig)


def _plot_dashboard_and_manual_table(
    bookings: pd.DataFrame,
    km_res: dict[str, Any],
    db_res: dict[str, Any],
    output_dir: Path,
) -> None:
    """Create executive dashboard PNG + manual_vs_optuna_best_runs.csv comparison table."""
    km_labels, km_met = km_res["labels"], km_res["evaluation"]["metrics"]
    df_anom, X_std, db_labels, reasons_df = db_res["df_anom"], db_res["X_std"], db_res["labels"], db_res["reasons_df"]

    # Export Manual vs. Constrained-Optuna comparison CSV reusing fit_tuned_dbscan instead of re-implementing stats.
    km_prof = profile_clusters(bookings, km_labels)
    km_nm = km_prof["numeric_means"]
    manual_db = fit_tuned_dbscan(bookings, eps=MANUAL_DBSCAN_EPS, min_samples=MANUAL_DBSCAN_MIN_SAMPLES)

    def _sum_db(db_out: dict[str, Any]) -> dict[str, Any]:
        lbls, d_anom = db_out["labels"], db_out["df_anom"]
        nm_mask = lbls == -1
        nvo_t = db_out["norm_vs_out"].set_index("column")
        n_df, o_df = d_anom[~nm_mask], d_anom[nm_mask]
        u_df = o_df[o_df["TotalNights"] >= 14]
        return {
            "k": db_out["n_clusters"],
            "max_p": db_out["largest_pct"],
            "cnt": db_out["n_outliers"],
            "pct": db_out["noise_pct"],
            "nc": float(n_df["IsCanceled"].mean() * 100.0),
            "oc": float(o_df["IsCanceled"].mean() * 100.0),
            "nr": float(n_df["TotalRevenue"].mean()),
            "or": float(o_df["TotalRevenue"].mean()),
            "wl": float(nvo_t.loc["DaysInWaitingList", "outlier_vs_normal_lift"]),
            "pl": float(nvo_t.loc["PreviousCancellations", "outlier_vs_normal_lift"]),
            "bl": float(nvo_t.loc["Babies", "outlier_vs_normal_lift"]),
            "uc": float(u_df["IsCanceled"].mean() * 100.0),
        }

    mdb, odb = _sum_db(manual_db), _sum_db(db_res)
    c_rng = f"{km_nm['IsCanceled'].min()*100:.1f}%-{km_nm['IsCanceled'].max()*100:.1f}%"
    r_rng = f"EUR {km_nm['TotalRevenue'].min():.0f}-{km_nm['TotalRevenue'].max():.0f}"
    pd.DataFrame(
        [
            {"run_label": "Manual Best K-Means", "model": "K-Means", "selection_method": "Manual PCA-3 ablation + profiling", "features": "behavioral_num_5 (5 features)", "preprocessing": "clip_yeo_johnson + PCA=3 (72.52% var)", "hyperparameters": "K=7, n_init=20, seed=42", "structure_summary": f"7 balanced clusters ({km_met['smallest_cluster_percentage']:.2f}%-{km_met['largest_cluster_percentage']:.2f}%)", "quality_or_lift": f"Sil={km_met['silhouette']:.4f}, DB={km_met['davies_bouldin']:.4f}", "business_insight": f"Cancel {c_rng} | Rev {r_rng} | Fam {km_nm['HasFamily'].max()*100:.1f}%, Rep {km_nm['IsRepeatedGuest'].max()*100:.1f}%"},
            {"run_label": "Optuna Tuned K-Means", "model": "K-Means", "selection_method": "Constrained Optuna (5%-40% size) Top-3 [K=6,8,7]", "features": "behavioral_num_5 (5 features)", "preprocessing": "clip_yeo_johnson + PCA=3 (72.52% var)", "hyperparameters": "K=7, n_init=20, seed=42", "structure_summary": f"7 balanced clusters ({km_met['smallest_cluster_percentage']:.2f}%-{km_met['largest_cluster_percentage']:.2f}%)", "quality_or_lift": f"Sil={km_met['silhouette']:.4f}, DB={km_met['davies_bouldin']:.4f}", "business_insight": f"Cancel {c_rng} | Rev {r_rng} | 10-seed ARI=0.9953, 2017 Sil=0.3467"},
            {"run_label": "Manual Best DBSCAN (Outliers)", "model": "DBSCAN", "selection_method": "Manual k-distance grid search", "features": "7 unclipped anomaly features", "preprocessing": "StandardScaler (No clip, No PCA)", "hyperparameters": f"eps={MANUAL_DBSCAN_EPS:.4f}, min_samples={MANUAL_DBSCAN_MIN_SAMPLES}", "structure_summary": f"{mdb['k']} normal clusters (max {mdb['max_p']:.1f}%) + {mdb['cnt']:,} anomalies ({mdb['pct']:.2f}%)", "quality_or_lift": f"Wait {mdb['wl']:.1f}x, PrevC {mdb['pl']:.1f}x, Babies {mdb['bl']:.1f}x", "business_insight": f"Cancel {mdb['oc']:.2f}% vs {mdb['nc']:.2f}% | Rev EUR {mdb['or']:.0f} vs {mdb['nr']:.0f} | Ultra-Long {mdb['uc']:.2f}%"},
            {"run_label": "Optuna Tuned DBSCAN (Outliers)", "model": "DBSCAN", "selection_method": "Constrained Optuna (1%-6% queue) -> held-out Rank #2", "features": "7 unclipped anomaly features", "preprocessing": "StandardScaler (No clip, No PCA)", "hyperparameters": f"eps={TUNED_DBSCAN_EPS:.4f}, min_samples={TUNED_DBSCAN_MIN_SAMPLES}", "structure_summary": f"{odb['k']} normal clusters (max {odb['max_p']:.2f}%) + {odb['cnt']:,} anomalies ({odb['pct']:.2f}%)", "quality_or_lift": f"Wait {odb['wl']:.1f}x, PrevC {odb['pl']:.1f}x, Babies {odb['bl']:.1f}x", "business_insight": f"Cancel {odb['oc']:.2f}% vs {odb['nc']:.2f}% | Rev EUR {odb['or']:.0f} vs {odb['nr']:.0f} | Ultra-Long {odb['uc']:.2f}%"},
        ]
    ).to_csv(output_dir / "manual_vs_optuna_best_runs.csv", index=False)

    # Render 2-Row Executive Dashboard PNG
    fig = plt.figure(figsize=(17.6, 9.4), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.37, 0.63], hspace=0.28, wspace=0.22)

    # Draw styled summary cards on row 0 describing K-Means personas and DBSCAN outlier setup.
    def _card(ax: plt.Axes, title: str, clr: str, lines: list[tuple[str, str]]) -> None:
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.94, boxstyle="round,pad=0.015,rounding_size=0.03", facecolor="#f9fafc", edgecolor="#cbd5e1", linewidth=1.3))
        ax.add_patch(FancyBboxPatch((0.01, 0.77), 0.98, 0.20, boxstyle="round,pad=0.015,rounding_size=0.025", facecolor=clr, edgecolor=clr, linewidth=1.0))
        ax.text(0.04, 0.87, title, color="white", fontsize=11.0, fontweight="bold", va="center")
        y_p = 0.65
        for kl, vt in lines:
            ax.text(0.04, y_p, f"{kl}:", color="#1e293b", fontsize=9.1, fontweight="bold", va="center")
            ax.text(0.24, y_p, vt, color="#334155", fontsize=8.5, va="center")
            y_p -= 0.145

    # Render top summary cards summarizing hyperparameters and headline impact for both tuned models.
    _card(fig.add_subplot(gs[0, 0]), "Tuned Model 1: K-Means — Everyday Guest Personas & Policy Buckets", "#1f4e79", [("Inputs (5)", "LeadTime, TotalNights, WeekendRatio, TotalGuests, SpecialRequests"), ("Preprocessing", "UpperWinsorizer(0.99) -> Yeo-Johnson -> PCA(3) [72.52% var kept]"), ("Tuning", "Constrained Optuna (5<=K<=8, 5-40% sizes) -> K=7 [n_init=20]"), ("Structure", f"Sil={km_met['silhouette']:.4f} | DB={km_met['davies_bouldin']:.4f} | Balanced 9.78%-18.72%"), ("Stability & Impact", "10-seed ARI=0.995 | 2017 Sil=0.347 | D6 Tree=92.5% | 32.2pp Cancel & EUR 446 Rev spread")])
    _card(fig.add_subplot(gs[0, 1]), "Tuned Model 2: DBSCAN — Outlier & Suspicious-Booking Screening", "#9e1b24", [("Inputs (7)", "LeadTime, TotalNights, TotalGuests, Babies, BookingChanges, Waitlist, PrevCancel"), ("Preprocessing", "StandardScaler ONLY (NO 99% clipping, NO PCA — extremes preserved)"), ("Tuning", f"Constrained Optuna (1-6% queue) -> eps={TUNED_DBSCAN_EPS:.4f}, min_samples={TUNED_DBSCAN_MIN_SAMPLES}"), ("Structure", f"{odb['k']} dense normal clusters ({odb['max_p']:.2f}% main bulk) + {db_res['n_outliers']:,} flagged -1 outliers ({db_res['noise_pct']:.2f}%)"), ("Signal & Impact", f"{odb['wl']:.1f}x waitlist | {odb['pl']:.1f}x prev cancels | {odb['bl']:.1f}x babies | {odb['uc']:.1f}% cancel on stays >=14n")])

    # Bottom-left: K-Means Value vs Cancellation Risk bubble chart (bubble size = cluster share %).
    ax_bl = fig.add_subplot(gs[1, 0])
    km_sz, km_nm_i = km_prof["cluster_sizes"].set_index("cluster"), km_nm.set_index("cluster")
    avg_rev, avg_canc = float(df_anom["TotalRevenue"].mean()), float(df_anom["IsCanceled"].mean() * 100.0)
    ax_bl.axvline(avg_rev, color="#64748b", linestyle="--", linewidth=1.1, alpha=0.8)
    ax_bl.axhline(avg_canc, color="#64748b", linestyle="--", linewidth=1.1, alpha=0.8)
    ax_bl.text(630, avg_canc + 0.8, f"Avg Cancel ({avg_canc:.1f}%)", fontsize=8.0, color="#475569", ha="right")
    ax_bl.text(avg_rev + 6, 11.8, f"Avg Rev (€{avg_rev:.0f})", fontsize=8.0, color="#475569", ha="left")
    offsets = {0: (14, -18), 1: (16, 14), 2: (-20, -28), 3: (-12, -26), 4: (0, 15), 5: (0, 15), 6: (16, -4)}
    cmap = plt.get_cmap("tab10")
    for idx_c, cid in enumerate(sorted(km_sz.index)):
        rv, cv, av, sh = float(km_nm_i.loc[cid, "TotalRevenue"]), float(km_nm_i.loc[cid, "IsCanceled"] * 100.0), float(km_nm_i.loc[cid, "ADR"]), float(km_sz.loc[cid, "percentage"])
        ax_bl.scatter(rv, cv, s=sh * 38.0, color=cmap(idx_c % 10), alpha=0.85, edgecolors="#0f172a", linewidth=1.1, zorder=6)
        dx, dy = offsets[int(cid)]
        ax_bl.annotate(f"C{cid}: {KMEANS_PERSONAS[int(cid)]['short_name']}\n({sh:.1f}% | €{av:.0f}/nt)", xy=(rv, cv), xytext=(dx, dy), textcoords="offset points", ha=("center" if dx == 0 else ("left" if dx > 0 else "right")), va="center", fontsize=8.0, fontweight="bold", bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92}, zorder=8)
    ax_bl.set_xlabel("Held-Out Mean TotalRevenue (€)", fontsize=10.0)
    ax_bl.set_ylabel("Held-Out Cancellation Rate (%)", fontsize=10.0)
    ax_bl.set_xlim(95, 645)
    ax_bl.set_ylim(10.0, 56.0)
    ax_bl.set_title("K-Means (K=7): Business Value vs. Cancellation Risk Map\n(Bubble Size = Cluster Share %; Unscaled Held-Out Outcomes)", fontsize=10.6, fontweight="bold")
    ax_bl.grid(linestyle="--", alpha=0.28)

    # Bottom-right: DBSCAN Flagged Anomalies sorted by held-out Cancel% per audit trigger.
    ax_br = fig.add_subplot(gs[1, 1])
    norm_canc = float(df_anom.loc[db_labels >= 0, "IsCanceled"].mean() * 100.0)
    r_sub = reasons_df.sort_values("cancel_pct", ascending=False).reset_index(drop=True)
    y_p = np.arange(len(r_sub))
    c_vals = r_sub["cancel_pct"].to_numpy()
    ax_br.barh(y_p, c_vals, color=["#b2182b" if c >= 40 else "#e08214" if c >= 30 else "#3b6e9c" for c in c_vals], height=0.64)
    ax_br.axvline(norm_canc, color="#1e293b", linestyle="--", linewidth=1.2, label=f"Normal Bulk ({norm_canc:.1f}%)")
    ax_br.set_yticks(y_p)
    ax_br.set_yticklabels([t.replace("TotalNights >= 14", ">=14 nights").replace("LeadTime >= 365", ">=365d").replace("PreviousCancellations >= 1", "PrevCancel >= 1").replace("DaysInWaitingList > 0", "Wait > 0d").replace("ADR >= 250", "ADR >= €250").replace("Babies >= 1 or Guests >= 5", ">=1 Baby or >=5 Guests").replace("BookingChanges >= 3", ">=3 Changes").replace("ADR == 0", "ADR = €0") for t in r_sub["audit_trigger"]], fontsize=8.5)
    ax_br.invert_yaxis()
    ax_br.set_xlabel("Held-Out Cancellation Rate (%)", fontsize=10.0)
    ax_br.set_xlim(0, 108)
    ax_br.set_title(f"DBSCAN (-1): Risk & Revenue Profile by Concrete Audit Trigger\n({db_res['noise_pct']:.2f}% Flagged Queue = {db_res['n_outliers']:,} Bookings)", fontsize=10.6, fontweight="bold")
    ax_br.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax_br.grid(axis="x", linestyle="--", alpha=0.28)
    for idx_y, row in r_sub.iterrows():
        ax_br.text(float(row["cancel_pct"]) + 1.4, idx_y, f"{float(row['cancel_pct']):.1f}%  |  n={int(row['flagged_count']):,}  |  Rev €{float(row['mean_revenue']):,.0f}", va="center", ha="left", fontsize=8.0, fontweight="bold")

    fig.suptitle("City Hotel Finalized Clustering Architecture: Tuned K-Means (Personas) + Tuned DBSCAN (Outlier Screening)", fontsize=13.5, fontweight="bold", y=0.975)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.075)
    fig.savefig(output_dir / "tuned_models_presentation_dashboard.png", dpi=150)
    plt.close(fig)


def _predict_dbscan_test(
    db_model: DBSCAN,
    train_labels: np.ndarray,
    X_test: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Assign unseen 2017 bookings to the nearest Train core cluster within eps (else -1)."""
    core_idx = db_model.core_sample_indices_
    if len(core_idx) == 0:
        return np.full(len(X_test), -1, dtype=int)
    core_lbls = train_labels[core_idx]
    nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(db_model.components_)
    dists, idxs = nn.kneighbors(X_test)
    pred = np.full(len(X_test), -1, dtype=int)
    within = dists[:, 0] <= float(eps)
    pred[within] = core_lbls[idxs[within, 0]]
    return pred


def evaluate_all_models_temporal_split(
    bookings: pd.DataFrame,
    val_km: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run leak-free 2015-2016 Train -> 2017 Test evaluation for all 6 models + profiling for the 2 Tuned models."""
    train_df = bookings[bookings["ArrivalDateYear"].isin([2015, 2016])].copy().reset_index(drop=True)
    test_df = bookings[bookings["ArrivalDateYear"] == 2017].copy().reset_index(drop=True)

    # Fit shared 25D mixed-type preprocessing and PCA(5) strictly on 2015-2016 Train.
    base_tr = build_baseline_25d_space(train_df, pca_components=BASELINE_PCA_COMPONENTS, seed=DEFAULT_SEED)
    train_eng = base_tr["df"]
    test_eng = add_engineered_features(test_df)

    X25_tr = base_tr["X25"]
    X25_te = base_tr["scaled_ct"].transform(test_eng)
    X_pca5_tr = base_tr["X_pca5"]
    X_pca5_te = base_tr["pca5"].transform(X25_te)
    raw_tr_25 = pd.DataFrame(base_tr["X25_readable"], columns=base_tr["readable_cols"])
    raw_te_25 = pd.DataFrame(base_tr["readable_ct"].transform(test_eng), columns=base_tr["readable_cols"])

    rows: list[dict[str, Any]] = []

    def _record_model(
        name: str,
        stage: str,
        X_tr: np.ndarray,
        lbl_tr: np.ndarray,
        X_te: np.ndarray,
        lbl_te: np.ndarray,
        tree_raw_tr: pd.DataFrame,
        tree_raw_te: pd.DataFrame,
        model_tr: Any = None,
    ) -> None:
        m_tr = evaluate_clustering(X_tr, lbl_tr, model=model_tr)["metrics"]
        m_te = evaluate_clustering(X_te, lbl_te)["metrics"]
        tree_d6, _ = fit_surrogate_tree(
            tree_raw_tr,
            lbl_tr,
            max_depth=6,
            min_samples_leaf=25,
            random_state=DEFAULT_SEED,
        )
        tr_tree_acc = float(accuracy_score(lbl_tr, tree_d6.predict(tree_raw_tr)) * 100.0)
        te_tree_acc = float(accuracy_score(lbl_te, tree_d6.predict(tree_raw_te)) * 100.0)
        rows.append(
            {
                "model": name,
                "stage": stage,
                "train_n": int(len(lbl_tr)),
                "test_n": int(len(lbl_te)),
                "train_sil": float(m_tr["silhouette"]),
                "test_sil": float(m_te["silhouette"]),
                "train_db": float(m_tr["davies_bouldin"]),
                "test_db": float(m_te["davies_bouldin"]),
                "train_clusters": int(m_tr["n_clusters"]),
                "test_clusters": int(m_te["n_clusters"]),
                "train_noise_pct": float(m_tr["noise_percentage"]),
                "test_noise_pct": float(m_te["noise_percentage"]),
                "train_smallest_pct": float(m_tr["smallest_cluster_percentage"]),
                "test_smallest_pct": float(m_te["smallest_cluster_percentage"]),
                "train_largest_pct": float(m_tr["largest_cluster_percentage"]),
                "test_largest_pct": float(m_te["largest_cluster_percentage"]),
                "train_d6_tree_acc": tr_tree_acc,
                "test_d6_tree_acc": te_tree_acc,
            }
        )

    # 1) Baseline K-Means (25D No-PCA)
    km_b0 = KMeans(n_clusters=BASELINE_K, random_state=DEFAULT_SEED, n_init=10)
    lbl_tr_b0 = km_b0.fit_predict(X25_tr)
    lbl_te_b0 = km_b0.predict(X25_te)
    _record_model("Baseline K-Means (No-PCA)", "Baseline", X25_tr, lbl_tr_b0, X25_te, lbl_te_b0, raw_tr_25, raw_te_25, km_b0)

    # 2) Baseline DBSCAN (25D No-PCA)
    db_b0 = DBSCAN(eps=BASELINE_DBSCAN_NOPCA_EPS, min_samples=BASELINE_DBSCAN_MIN_SAMPLES, n_jobs=1)
    lbl_tr_db0 = db_b0.fit_predict(X25_tr)
    lbl_te_db0 = _predict_dbscan_test(db_b0, lbl_tr_db0, X25_te, BASELINE_DBSCAN_NOPCA_EPS)
    _record_model("Baseline DBSCAN (No-PCA)", "Baseline", X25_tr, lbl_tr_db0, X25_te, lbl_te_db0, raw_tr_25, raw_te_25)

    # 3) Baseline K-Means (25D PCA=5)
    km_bp = KMeans(n_clusters=BASELINE_K, random_state=DEFAULT_SEED, n_init=10)
    lbl_tr_bp = km_bp.fit_predict(X_pca5_tr)
    lbl_te_bp = km_bp.predict(X_pca5_te)
    _record_model("Baseline K-Means (PCA=5)", "Baseline", X_pca5_tr, lbl_tr_bp, X_pca5_te, lbl_te_bp, raw_tr_25, raw_te_25, km_bp)

    # 4) Baseline DBSCAN (25D PCA=5)
    db_bp = DBSCAN(eps=BASELINE_DBSCAN_PCA5_EPS, min_samples=BASELINE_DBSCAN_MIN_SAMPLES, n_jobs=1)
    lbl_tr_dbp = db_bp.fit_predict(X_pca5_tr)
    lbl_te_dbp = _predict_dbscan_test(db_bp, lbl_tr_dbp, X_pca5_te, BASELINE_DBSCAN_PCA5_EPS)
    _record_model("Baseline DBSCAN (PCA=5)", "Baseline", X_pca5_tr, lbl_tr_dbp, X_pca5_te, lbl_te_dbp, raw_tr_25, raw_te_25)

    # 5) Tuned K-Means (5D CYJ -> PCA=3, K=7): reuse validated split & aligned persona profiles.
    km_val = val_km if val_km is not None else validate_kmeans_stability(bookings)
    km_tr_m = km_val["train_metrics"].get("metrics", km_val["train_metrics"])
    km_te_m = km_val["test_metrics"].get("metrics", km_val["test_metrics"])
    # Compute Train D6 tree fidelity cleanly on Train CYJ -> PCA(3) labels for completeness.
    km_prep = build_kmeans_preprocessor()
    X_km_tr = km_prep.fit_transform(train_eng[KMEANS_INPUT_FEATURES])
    km_tr_fit = KMeans(n_clusters=7, random_state=DEFAULT_SEED, n_init=10)
    lbl_tr_km = km_tr_fit.fit_predict(X_km_tr)
    km_tree_tr, _ = fit_surrogate_tree(
        train_eng[KMEANS_INPUT_FEATURES],
        lbl_tr_km,
        max_depth=6,
        min_samples_leaf=25,
        random_state=DEFAULT_SEED,
    )
    km_tr_tree_acc = float(accuracy_score(lbl_tr_km, km_tree_tr.predict(train_eng[KMEANS_INPUT_FEATURES])) * 100.0)
    rows.append(
        {
            "model": "Tuned K-Means (PCA=3, K=7)",
            "stage": "Tuned",
            "train_n": int(len(train_df)),
            "test_n": int(len(test_df)),
            "train_sil": float(km_tr_m["silhouette"]),
            "test_sil": float(km_te_m["silhouette"]),
            "train_db": float(km_tr_m["davies_bouldin"]),
            "test_db": float(km_te_m["davies_bouldin"]),
            "train_clusters": int(km_tr_m["n_clusters"]),
            "test_clusters": int(km_te_m["n_clusters"]),
            "train_noise_pct": float(km_tr_m["noise_percentage"]),
            "test_noise_pct": float(km_te_m["noise_percentage"]),
            "train_smallest_pct": float(km_tr_m["smallest_cluster_percentage"]),
            "test_smallest_pct": float(km_te_m["smallest_cluster_percentage"]),
            "train_largest_pct": float(km_tr_m["largest_cluster_percentage"]),
            "test_largest_pct": float(km_te_m["largest_cluster_percentage"]),
            "train_d6_tree_acc": km_tr_tree_acc,
            "test_d6_tree_acc": float(km_val["test_2017_tree_d6_acc"] * 100.0),
        }
    )

    # 6) Tuned DBSCAN (7D zero-ADR Risk Outliers, StandardScaler strictly on Train)
    db_scaler = StandardScaler()
    X_db_tr = db_scaler.fit_transform(train_eng[DBSCAN_INPUT_FEATURES])
    X_db_te = db_scaler.transform(test_eng[DBSCAN_INPUT_FEATURES])
    db_tuned = DBSCAN(eps=TUNED_DBSCAN_EPS, min_samples=TUNED_DBSCAN_MIN_SAMPLES, n_jobs=1)
    lbl_tr_dbt = db_tuned.fit_predict(X_db_tr)
    lbl_te_dbt = _predict_dbscan_test(db_tuned, lbl_tr_dbt, X_db_te, TUNED_DBSCAN_EPS)
    _record_model(
        "Tuned DBSCAN (7D Outliers)",
        "Tuned",
        X_db_tr,
        lbl_tr_dbt,
        X_db_te,
        lbl_te_dbt,
        train_eng[DBSCAN_INPUT_FEATURES],
        test_eng[DBSCAN_INPUT_FEATURES],
    )

    # Profiling strictly for the 2 Tuned models only: Train vs 2017 comparison.
    prof_tr_db = profile_outliers_vs_normal(train_eng, lbl_tr_dbt)[
        ["metric", "column", "normal_mean", "outlier_mean", "outlier_vs_normal_lift"]
    ].rename(
        columns={
            "normal_mean": "train_normal_mean",
            "outlier_mean": "train_outlier_mean",
            "outlier_vs_normal_lift": "train_lift",
        }
    )
    prof_te_db = profile_outliers_vs_normal(test_eng, lbl_te_dbt)[
        ["metric", "column", "normal_mean", "outlier_mean", "outlier_vs_normal_lift"]
    ].rename(
        columns={
            "normal_mean": "test_normal_mean",
            "outlier_mean": "test_outlier_mean",
            "outlier_vs_normal_lift": "test_lift",
        }
    )
    dbscan_profile_df = prof_tr_db.merge(prof_te_db, on=["metric", "column"], how="inner")

    return {
        "scores_df": pd.DataFrame(rows),
        "kmeans_profile_df": km_val["comparison_df"].copy(),
        "dbscan_profile_df": dbscan_profile_df,
        "km_val": km_val,
        "db_train_noise_n": int((lbl_tr_dbt == -1).sum()),
        "db_train_noise_pct": float((lbl_tr_dbt == -1).mean() * 100.0),
        "db_test_noise_n": int((lbl_te_dbt == -1).sum()),
        "db_test_noise_pct": float((lbl_te_dbt == -1).mean() * 100.0),
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
    }


def _fmt_metric(val: float, fmt: str = ".4f") -> str:
    """Format float metrics safely, rendering NaN as N/A for collapsed single-cluster DBSCAN cases."""
    return "N/A" if pd.isna(val) or not np.isfinite(val) else format(float(val), fmt)


def _plot_all_models_temporal_results(temporal_res: dict[str, Any], output_dir: Path) -> None:
    """Export temporal CSVs, print tables, and render all-6-models score + 2-tuned-models profiling PNGs."""
    scores_df = temporal_res["scores_df"]
    km_df = temporal_res["kmeans_profile_df"]
    db_df = temporal_res["dbscan_profile_df"]
    km_val = temporal_res["km_val"]

    scores_df.to_csv(output_dir / "temporal_all_models_scores.csv", index=False)
    km_df.to_csv(output_dir / "temporal_tuned_kmeans_profiling.csv", index=False)
    db_df.to_csv(output_dir / "temporal_tuned_dbscan_profiling.csv", index=False)

    print("\n=== PRE-2017 (2015-2016) -> POST-2017 (2017) ALL 6 MODELS SCORES ===")
    print(scores_df.round(4).to_string(index=False))
    print("\n=== TUNED K-MEANS (K=7) TRAIN VS 2017 PERSONA PROFILING ===")
    print(km_df.round(2).to_string(index=False))
    print("\n=== TUNED DBSCAN (7D OUTLIERS) TRAIN VS 2017 PROFILING ===")
    print(db_df.round(3).to_string(index=False))

    # ------------------------------------------------------------------
    # Image 1: All 6 Models Pre-2017 -> Post-2017 Scores Table + Bar Charts
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18.2, 10.2), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.05], hspace=0.32, wspace=0.28)
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_sil = fig.add_subplot(gs[1, 0])
    ax_db = fig.add_subplot(gs[1, 1])

    ax_tbl.axis("off")
    col_labels = [
        "Model (4 Baseline + 2 Tuned)",
        "Stage",
        "Silhouette\n(Train -> 2017)",
        "Davies-Bouldin\n(Train -> 2017)",
        "Clusters\n(Tr -> 17)",
        "Noise %\n(Tr -> 17)",
        "Largest %\n(Tr -> 17)",
        "2017 D6 Tree\nFidelity (%)",
    ]
    tbl_rows = []
    for _, r in scores_df.iterrows():
        tbl_rows.append(
            [
                r["model"],
                r["stage"],
                f"{_fmt_metric(r['train_sil'])} -> {_fmt_metric(r['test_sil'])}",
                f"{_fmt_metric(r['train_db'])} -> {_fmt_metric(r['test_db'])}",
                f"{int(r['train_clusters'])} -> {int(r['test_clusters'])}",
                f"{r['train_noise_pct']:.2f}% -> {r['test_noise_pct']:.2f}%",
                f"{r['train_largest_pct']:.1f}% -> {r['test_largest_pct']:.1f}%",
                f"{r['test_d6_tree_acc']:.2f}%",
            ]
        )

    tbl = ax_tbl.table(
        cellText=tbl_rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colWidths=[0.24, 0.08, 0.145, 0.145, 0.09, 0.115, 0.105, 0.08],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 2.05)
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row_i == 0:
            cell.set_facecolor("#1f3a5f")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.8)
        else:
            stage = scores_df.iloc[row_i - 1]["stage"]
            if stage == "Tuned":
                cell.set_facecolor("#eef6ff" if "K-Means" in scores_df.iloc[row_i - 1]["model"] else "#fff5eb")
            else:
                cell.set_facecolor("#ffffff" if row_i % 2 == 1 else "#f6f8fa")
            if col_i == 0:
                cell.set_text_props(ha="left", fontweight="bold", color="#111111")
    ax_tbl.set_title(
        f"Chronological Generalization Summary: Fit on Pre-2017 (n={temporal_res['train_n']:,}) -> Evaluated Unseen on Jan-Aug 2017 (n={temporal_res['test_n']:,})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    # Bottom bar panels use inverted horizontal bars so long model labels read cleanly.
    y_pos = np.arange(len(scores_df))
    h = 0.36
    sil_tr = scores_df["train_sil"].fillna(0.0).to_numpy()
    sil_te = scores_df["test_sil"].fillna(0.0).to_numpy()
    db_tr = scores_df["train_db"].fillna(0.0).to_numpy()
    db_te = scores_df["test_db"].fillna(0.0).to_numpy()

    ax_sil.barh(y_pos - h / 2, sil_tr, height=h, color="#1f77b4", label="Train (2015-2016)")
    ax_sil.barh(y_pos + h / 2, sil_te, height=h, color="#ff7f0e", label="Unseen Test (2017)")
    ax_sil.axhline(3.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_sil.set_yticks(y_pos)
    ax_sil.set_yticklabels(scores_df["model"], fontsize=9.0, fontweight="bold")
    ax_sil.invert_yaxis()
    max_sil = float(np.nanmax(np.concatenate([sil_tr, sil_te]))) if len(sil_tr) else 1.0
    ax_sil.set_xlim(0, max(0.56, max_sil + 0.14))
    ax_sil.set_xlabel("Silhouette Score (Higher is Better)", fontsize=9.8)
    ax_sil.set_title("Train vs. 2017 Silhouette Score (All 6 Models)", fontsize=10.8, fontweight="bold")
    ax_sil.legend(loc="upper right", fontsize=8.6, framealpha=0.95)
    ax_sil.grid(axis="x", linestyle="--", alpha=0.3)
    for idx_r, r in scores_df.iterrows():
        s_tr, s_te = r["train_sil"], r["test_sil"]
        ax_sil.text((0.0 if pd.isna(s_tr) else s_tr) + 0.008, idx_r - h / 2, _fmt_metric(s_tr), va="center", ha="left", fontsize=8.1, color="#144e78", fontweight="bold")
        ax_sil.text((0.0 if pd.isna(s_te) else s_te) + 0.008, idx_r + h / 2, _fmt_metric(s_te), va="center", ha="left", fontsize=8.1, color="#b84a00", fontweight="bold")

    ax_db.barh(y_pos - h / 2, db_tr, height=h, color="#2ca02c", label="Train (2015-2016)")
    ax_db.barh(y_pos + h / 2, db_te, height=h, color="#d62728", label="Unseen Test (2017)")
    ax_db.axhline(3.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_db.set_yticks(y_pos)
    ax_db.set_yticklabels(["" for _ in range(len(scores_df))])
    ax_db.invert_yaxis()
    max_db = float(np.nanmax(np.concatenate([db_tr, db_te]))) if len(db_tr) else 2.0
    ax_db.set_xlim(0, max(1.8, max_db + 0.45))
    ax_db.set_xlabel("Davies-Bouldin Index (Lower is Better)", fontsize=9.8)
    ax_db.set_title("Train vs. 2017 Davies-Bouldin Index (All 6 Models)", fontsize=10.8, fontweight="bold")
    ax_db.legend(loc="lower right", fontsize=8.6, framealpha=0.95)
    ax_db.grid(axis="x", linestyle="--", alpha=0.3)
    for idx_r, r in scores_df.iterrows():
        d_tr, d_te = r["train_db"], r["test_db"]
        ax_db.text((0.0 if pd.isna(d_tr) else d_tr) + 0.03, idx_r - h / 2, _fmt_metric(d_tr), va="center", ha="left", fontsize=8.1, color="#1a661a", fontweight="bold")
        ax_db.text((0.0 if pd.isna(d_te) else d_te) + 0.03, idx_r + h / 2, _fmt_metric(d_te), va="center", ha="left", fontsize=8.1, color="#9e191a", fontweight="bold")

    fig.suptitle("City Hotel Pre-2017 (2015-2016) -> Post-2017 (Jan-Aug 2017) Generalization Across All 6 Models", fontsize=13.5, fontweight="bold", y=0.975)
    fig.subplots_adjust(left=0.145, right=0.975, top=0.915, bottom=0.075)
    fig.savefig(output_dir / "temporal_all_models_scores.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Image 2: Tuned Models ONLY — Train vs 2017 Business Profiling
    # ------------------------------------------------------------------
    fig2 = plt.figure(figsize=(18.6, 11.4), dpi=150)
    gs2 = fig2.add_gridspec(2, 2, height_ratios=[1.12, 1.05], width_ratios=[1.36, 1.0], hspace=0.34, wspace=0.22)
    ax_km_tbl = fig2.add_subplot(gs2[0, 0])
    ax_km_bar = fig2.add_subplot(gs2[0, 1])
    ax_db_tbl = fig2.add_subplot(gs2[1, 0])
    ax_db_bar = fig2.add_subplot(gs2[1, 1])

    # Top Left: Tuned K-Means aligned Train vs 2017 persona table
    ax_km_tbl.axis("off")
    km_cols = [
        "Persona (Aligned ID)",
        "Share %\n(Tr -> 17)",
        "Cancel %\n(Tr -> 17)",
        "ADR EUR\n(Tr -> 17)",
        "Rev EUR\n(Tr -> 17)",
        "Family %\n(Tr -> 17)",
        "Repeat %\n(Tr -> 17)",
    ]
    km_rows = []
    for _, r in km_df.iterrows():
        cid = int(r["cluster"])
        short_name = KMEANS_PERSONAS[cid]["short_name"]
        km_rows.append(
            [
                f"C{cid}: {short_name}",
                f"{r['train_pct']:.1f} -> {r['test_pct']:.1f}",
                f"{r['train_cancel_pct']:.1f} -> {r['test_cancel_pct']:.1f}",
                f"{r['train_adr']:.0f} -> {r['test_adr']:.0f}",
                f"{r['train_revenue']:.0f} -> {r['test_revenue']:.0f}",
                f"{r['train_family_pct']:.1f} -> {r['test_family_pct']:.1f}",
                f"{r['train_repeat_pct']:.1f} -> {r['test_repeat_pct']:.1f}",
            ]
        )
    tbl_km = ax_km_tbl.table(
        cellText=km_rows,
        colLabels=km_cols,
        cellLoc="center",
        loc="center",
        colWidths=[0.27, 0.125, 0.125, 0.12, 0.12, 0.12, 0.12],
    )
    tbl_km.auto_set_font_size(False)
    tbl_km.set_fontsize(8.3)
    tbl_km.scale(1.0, 1.95)
    for (row_i, col_i), cell in tbl_km.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row_i == 0:
            cell.set_facecolor("#1f4e78")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.3)
        else:
            cell.set_facecolor("#ffffff" if row_i % 2 == 1 else "#f5f8fc")
            if col_i == 0:
                cell.set_text_props(ha="left", fontweight="bold", color="#111111")
    ax_km_tbl.set_title("Tuned K-Means (K=7): Train (2015-16) vs. Unseen 2017 Persona Outcomes", fontsize=10.8, fontweight="bold", pad=8)

    # Top Right: Tuned K-Means Cancel% rank consistency bar chart
    km_sorted = km_df.sort_values("train_cancel_pct").reset_index(drop=True)
    y_km = np.arange(len(km_sorted))
    ax_km_bar.barh(y_km - h / 2, km_sorted["train_cancel_pct"], height=h, color="#2b5c8f", label="Train (2015-2016)")
    ax_km_bar.barh(y_km + h / 2, km_sorted["test_cancel_pct"], height=h, color="#d95f02", label="Unseen 2017 (Jan-Aug)")
    ax_km_bar.set_yticks(y_km)
    ax_km_bar.set_yticklabels([f"C{int(r['cluster'])}: {KMEANS_PERSONAS[int(r['cluster'])]['short_name']}" for _, r in km_sorted.iterrows()], fontsize=8.4)
    ax_km_bar.set_xlabel("Held-Out Cancellation Rate (%)", fontsize=9.6)
    ax_km_bar.set_xlim(0, max(km_sorted["train_cancel_pct"].max(), km_sorted["test_cancel_pct"].max()) + 12.0)
    ax_km_bar.set_title("Tuned K-Means: Cancellation Risk Rank Consistency", fontsize=10.8, fontweight="bold")
    ax_km_bar.legend(loc="lower right", fontsize=8.3, framealpha=0.95)
    ax_km_bar.grid(axis="x", linestyle="--", alpha=0.3)
    for idx_y, r in km_sorted.iterrows():
        ax_km_bar.text(float(r["train_cancel_pct"]) + 0.8, idx_y - h / 2, f"{r['train_cancel_pct']:.1f}%", va="center", ha="left", fontsize=7.8, color="#1f4e78", fontweight="bold")
        ax_km_bar.text(float(r["test_cancel_pct"]) + 0.8, idx_y + h / 2, f"{r['test_cancel_pct']:.1f}%", va="center", ha="left", fontsize=7.8, color="#b84a00", fontweight="bold")
    ax_km_bar.text(
        0.98,
        0.24,
        f"Spearman Rank Orders:\nCancel rho = {km_val['spearman_cancel_rho']:.3f}\nADR rho = {km_val['spearman_adr_rho']:.3f}\nRev rho = {km_val['spearman_rev_rho']:.3f}",
        transform=ax_km_bar.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
    )

    # Bottom Left: Tuned DBSCAN Outlier vs Normal profiling table
    ax_db_tbl.axis("off")
    db_cols = [
        "Metric (7D Input / Outcome)",
        "Train Normal -> Outlier\n(Mean, 2015-2016)",
        "Train\nLift",
        "2017 Normal -> Outlier\n(Mean, Jan-Aug 2017)",
        "2017\nLift",
    ]
    db_rows = []
    for _, r in db_df.iterrows():
        metric_lbl = str(r["metric"])
        if len(metric_lbl) > 30:
            metric_lbl = metric_lbl[:28] + ".."
        tr_lift = f"{r['train_lift']:.1f}x" if np.isfinite(r["train_lift"]) else "inf"
        te_lift = f"{r['test_lift']:.1f}x" if np.isfinite(r["test_lift"]) else "inf"
        db_rows.append(
            [
                metric_lbl,
                f"{r['train_normal_mean']:.2f} -> {r['train_outlier_mean']:.2f}",
                tr_lift,
                f"{r['test_normal_mean']:.2f} -> {r['test_outlier_mean']:.2f}",
                te_lift,
            ]
        )
    tbl_db = ax_db_tbl.table(
        cellText=db_rows,
        colLabels=db_cols,
        cellLoc="center",
        loc="center",
        colWidths=[0.32, 0.24, 0.10, 0.24, 0.10],
    )
    tbl_db.auto_set_font_size(False)
    tbl_db.set_fontsize(8.1)
    tbl_db.scale(1.0, 1.48)
    for (row_i, col_i), cell in tbl_db.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row_i == 0:
            cell.set_facecolor("#7f3b08")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.1)
        else:
            cell.set_facecolor("#ffffff" if row_i % 2 == 1 else "#fff8f0")
            if col_i == 0:
                cell.set_text_props(ha="left", fontweight="bold", color="#111111")
    ax_db_tbl.set_title(
        f"Tuned 7D DBSCAN (-1): Train ({temporal_res['db_train_noise_n']:,}, {temporal_res['db_train_noise_pct']:.2f}%) vs. 2017 ({temporal_res['db_test_noise_n']:,}, {temporal_res['db_test_noise_pct']:.2f}%)",
        fontsize=10.6,
        fontweight="bold",
        pad=8,
    )

    # Bottom Right: Tuned DBSCAN Outlier vs Normal log-scale lift chart
    lift_plot = db_df[(db_df["train_lift"] > 0) & (db_df["test_lift"] > 0)].copy()
    lift_plot = lift_plot.sort_values("train_lift", ascending=False).head(8).reset_index(drop=True)
    y_db = np.arange(len(lift_plot))
    ax_db_bar.barh(y_db - h / 2, lift_plot["train_lift"], height=h, color="#d95f02", label="Train (2015-2016)")
    ax_db_bar.barh(y_db + h / 2, lift_plot["test_lift"], height=h, color="#7570b3", label="Unseen 2017 (Jan-Aug)")
    ax_db_bar.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="1.0x Normal Baseline")
    ax_db_bar.set_xscale("log")
    ax_db_bar.set_yticks(y_db)
    ax_db_bar.set_yticklabels([str(c) for c in lift_plot["column"]], fontsize=8.8, fontweight="bold")
    ax_db_bar.invert_yaxis()
    max_lift = float(max(lift_plot["train_lift"].max(), lift_plot["test_lift"].max()))
    ax_db_bar.set_xlim(0.4, max(10.0, max_lift * 5.0))
    ax_db_bar.set_xlabel("Outlier vs. Normal Mean Lift (Log Scale)", fontsize=9.6)
    ax_db_bar.set_title("Tuned 7D DBSCAN: Anomaly Enrichment Stability (Log Lift)", fontsize=10.8, fontweight="bold")
    ax_db_bar.legend(loc="lower right", fontsize=8.3, framealpha=0.95)
    ax_db_bar.grid(axis="x", which="both", linestyle="--", alpha=0.25)
    for idx_y, r in lift_plot.iterrows():
        ax_db_bar.text(float(r["train_lift"]) * 1.15, idx_y - h / 2, f"{r['train_lift']:.1f}x", va="center", ha="left", fontsize=7.8, color="#8c3b00", fontweight="bold")
        ax_db_bar.text(float(r["test_lift"]) * 1.15, idx_y + h / 2, f"{r['test_lift']:.1f}x", va="center", ha="left", fontsize=7.8, color="#4a4480", fontweight="bold")

    fig2.suptitle("Tuned Models Only — Pre-2017 (2015-2016) vs. Post-2017 (Jan-Aug 2017) Business Profiling", fontsize=13.5, fontweight="bold", y=0.975)
    fig2.subplots_adjust(left=0.04, right=0.98, top=0.915, bottom=0.065)
    fig2.savefig(output_dir / "temporal_tuned_models_profiling.png", dpi=150)
    plt.close(fig2)


def generate_all_visuals(
    data_path: Path = DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Regenerate all Baseline, Tuned K-Means, Validation, Tuned DBSCAN, Temporal Split, and Dashboard visuals."""
    # Load data once and pass bookings through all plotting stages.
    bookings = load_bookings(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Step 1 Baseline 25D No-PCA vs PCA-5 chart.
    base_out = run_baseline(bookings)
    _plot_baseline_comparison(
        base_out["space"]["variance_df"],
        base_out["summary_df"],
        base_out["space"]["total_pca_var_pct"],
        output_dir / "baseline_mixed_25d_comparison.png",
    )

    # 2) Step 2A Tuned K-Means PCA=3 clusters, profile summary, and feature variance breakdown.
    km_res = fit_tuned_kmeans(bookings)
    _plot_kmeans_pca3_and_profiles(bookings, km_res, output_dir)

    # 3) Step 2A Chronological (2015-16 -> 2017) & 10-seed/subsample stability validation chart.
    val_res = validate_kmeans_stability(bookings)
    _plot_stability_validation(val_res, output_dir / "stability_and_temporal_validation.png")

    # 4) Step 2B Tuned DBSCAN anomaly scatter, lift/trigger charts, and executive dashboard.
    db_res = fit_tuned_dbscan(bookings)
    _plot_dbscan_visuals(db_res, output_dir)
    _plot_dashboard_and_manual_table(bookings, km_res, db_res, output_dir)

    # 5) Pre-2017 -> Post-2017 evaluation across all 6 models + Train/2017 profiling for the 2 Tuned models only.
    temporal_res = evaluate_all_models_temporal_split(bookings, val_km=val_res)
    _plot_all_models_temporal_results(temporal_res, output_dir)

    print(f"\nAll 10 visual PNGs + temporal CSVs updated cleanly -> {output_dir}")


if __name__ == "__main__":
    generate_all_visuals()
