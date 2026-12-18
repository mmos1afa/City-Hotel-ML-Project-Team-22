"""Clustering plots and visualization interfaces."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from clustering.features import GMM_CATEGORICAL_CANDIDATES, GMM_NUMERIC_CANDIDATES
from clustering.models import GMM_BASELINE_CONFIG

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


BOOKING_GROUP_COLORS = {
    "Short-notice solo": "#227C80",
    "Typical stay for two": "#2B5DA4",
    "Larger party": "#8661A0",
    "Longer stay for two": "#AB642B",
    "Far-ahead booking": "#2F6D56",
}

PCA_BOOKING_GROUP_MARKERS = {
    "Typical stay for two": ("#20242B", "o"),
    "Short-notice solo": ("#0072B2", "s"),
    "Larger party": ("#D55E00", "^"),
    "Far-ahead booking": ("#00835F", "D"),
    "Longer stay for two": ("#AE4382", "X"),
}

PROJECT_PLOT_NAMES = (
    "baseline_gmm.png", "baseline_ward.png",
    "tuned_gmm_full_booking_groups.png", "tuned_ward.png", "ward_dendrogram.png",
)

TEST_PLOT_NAMES = (
    "booking_test_results.png", "ward_test_results.png", "tuned_ward_test_forecasts.png",
    "baseline_comparison.png",
)


def plot_ward_booking_weeks(output_path):
    """Save a 2D PCA view of the selected Ward model fitted to historical weeks."""
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    from clustering.features import build_weeks
    from clustering.models.ward import GROUPS
    from clustering.preprocessing import GMM_DATA_PATH, pre_2017_weeks, seasonal_ward_matrices
    from clustering.tuning import FINAL_WARD_SEASON_WEIGHT, WEEKLY_WARD_CLUSTERS

    all_weeks, _ = build_weeks(GMM_DATA_PATH)
    weeks = pre_2017_weeks(all_weeks)
    features, _, _ = seasonal_ward_matrices(
        weeks, weeks.iloc[:1], season_weight=FINAL_WARD_SEASON_WEIGHT,
    )
    model = AgglomerativeClustering(
        n_clusters=WEEKLY_WARD_CLUSTERS, linkage="ward", compute_full_tree=True,
        compute_distances=True,
    ).fit(features)
    labels = model.labels_
    ordered = sorted(np.unique(labels), key=lambda label: weeks.active_0[labels == label].median())
    names = {label: GROUPS[rank] for rank, label in enumerate(ordered, 1)}
    plot_cluster_pca(
        features, labels, "Tuned Ward clusters in 2D PCA", f"{len(weeks)} pre-2017 arrival weeks",
        output_path, names=names,
    )
    plot_ward_dendrogram(model, ordered, output_path.with_name("ward_dendrogram.png"))


def plot_cluster_pca(features, labels, title, subtitle, output_path, *, names=None):
    """Draw the fitted labels in a two-dimensional display projection."""
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, svd_solver="full")
    coords = pca.fit_transform(features)
    variance = pca.explained_variance_ratio_
    styles = list(PCA_BOOKING_GROUP_MARKERS.values())
    groups = names if names is not None else {label: f"Cluster {label}" for label in np.unique(labels)}
    fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
    for (label, name), (color, marker) in zip(groups.items(), styles):
        points = coords[labels == label]
        ax.scatter(*points.T, s=38 if len(labels) < 100 else 14, color=color, marker=marker,
                   edgecolors="none", alpha=.65, label=f"{name} ({len(points):,})")
    ax.set_title(title, fontsize=16, loc="left", pad=28)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color="#485A72")
    ax.set_xlabel(f"PC1 ({variance[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.1%} of variance)")
    ax.set_axisbelow(True)
    ax.grid(color="#E3EAF2", linewidth=.7)
    ax.legend(title="Fitted groups", framealpha=.95, markerscale=1.35)
    fig.supxlabel("PCA is used for display. The colors show the fitted assignments.", fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    plt.close(fig)


def plot_ward_dendrogram(model, ordered, output_path):
    """Show the merge heights and the selected three-group cut."""
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram

    from clustering.models.ward import GROUPS

    labels = model.labels_
    members = [({label}, 1) for label in labels]
    counts = []
    for left, right in model.children_:
        left_labels, left_count = members[left]
        right_labels, right_count = members[right]
        counts.append(left_count + right_count)
        members.append((left_labels | right_labels, counts[-1]))
    merges = np.column_stack((model.children_, model.distances_, counts))
    cut = (merges[-3, 2] + merges[-2, 2]) / 2
    colors = dict(zip(ordered, (color for color, _ in PCA_BOOKING_GROUP_MARKERS.values())))

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    dendrogram(
        merges, ax=ax, truncate_mode="lastp", p=10, leaf_rotation=0,
        leaf_label_func=lambda node: str(members[node][1]),
        link_color_func=lambda node: colors[next(iter(members[node][0]))]
        if len(members[node][0]) == 1 else "#505050",
    )
    ax.axhline(cut, color="#222222", linestyle="--", label="Three-group cut")
    for rank, label in enumerate(ordered, 1):
        ax.plot([], [], color=colors[label], label=f"{GROUPS[rank]} ({sum(labels == label)} weeks)")
    ax.set_title("Tuned Ward dendrogram of pre-2017 arrival weeks")
    ax.set_ylabel("Ward merge height")
    ax.set_xlabel("Leaves show counts of historical weeks")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_ward_forecasts(forecasts, output_path):
    """Show the tuned model's two estimates beside the observed test outcomes."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    weeks = forecasts.sort_values("week")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True, sharey=True, layout="constrained")
    for ax, column, title in (
        (axes[0], "forecast", "30 days before arrival week"),
        (axes[1], "estimate_14", "14 days before arrival week"),
    ):
        miss = (weeks[column] - weeks["actual"]).abs().mean()
        ax.plot(weeks["week"], weeks["actual"], color="#20242B", linewidth=1.7, label="Actual completed")
        ax.plot(weeks["week"], weeks[column], color="#0072B2", linestyle="--", marker="o",
                markersize=3, linewidth=1.5, label="Tuned Ward forecast")
        ax.set_title(f"{title} · Average miss {miss:.2f} bookings", loc="left")
        ax.set_ylabel("Completed bookings")
        ax.grid(alpha=.22)
        ax.legend(loc="upper left", frameon=False)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[-1].set_xlabel("Arrival week, 2017")
    fig.suptitle(f"Tuned Ward forecasts on {len(weeks)} test weeks", fontsize=17)
    fig.savefig(output_path, dpi=165)
    plt.close(fig)


def plot_booking_test_results(baselines, tuned_scores, profiles, output_path):
    """Compare held-out scores and show the tuned GMM's held-out booking mix."""
    import matplotlib.pyplot as plt
    import numpy as np

    test = baselines.loc[baselines["split"].eq("test")]
    tuned_common = tuned_scores.loc[tuned_scores["scoring_space"].eq("Shared booking baseline")].iloc[0]
    score_names = [
        f"{'Ward' if row.model == 'Ward' else 'Spherical GMM'} · {row.representation}"
        for row in test.itertuples()
    ] + ["Tuned GMM"]
    original_space = tuned_scores.loc[tuned_scores["scoring_space"].eq("Original GMM mixed features")]
    period_scores = "    ·    ".join(
        f"{row.test_period.replace(' 2017', '')} {row.silhouette:.4f}"
        for row in original_space.itertuples()
    )

    fig, (ax_score, ax_share) = plt.subplots(1, 2, figsize=(13, 5.7), layout="constrained")
    fig.suptitle("Booking clustering on 2017 test arrivals", fontsize=17)
    bars = ax_score.barh(score_names, [*test["common_silhouette"], tuned_common["silhouette"]],
                         color=["#8796A8"] * len(test) + ["#0072B2"])
    ax_score.bar_label(bars, fmt="%.4f", padding=4)
    ax_score.set_xlim(0, 1.19 * max(test["common_silhouette"].max(), tuned_common["silhouette"]))
    ax_score.invert_yaxis()
    ax_score.set_title("Silhouette on the same 5,000 bookings", loc="left")
    ax_score.set_xlabel("Shared feature space · higher means better separation")

    ordered = profiles.sort_values("percentage", ascending=False)
    y = np.arange(len(ordered))
    for offset, column, label, color in (
        (-.17, "percentage", "Share of all test bookings", "#0072B2"),
        (.17, "cancellation_rate_pct", "Canceled within this group", "#D55E00"),
    ):
        bars = ax_share.barh(y + offset, ordered[column], height=.31, label=label, color=color)
        ax_share.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax_share.set_xlim(0, max(60, 1.15 * ordered[["percentage", "cancellation_rate_pct"]].max().max()))
    ax_share.set_yticks(y, ordered["profile"])
    ax_share.invert_yaxis()
    ax_share.set_title("Tuned GMM groups across 20,064 bookings", loc="left")
    ax_share.set_xlabel("Percentage")
    ax_share.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, fontsize=9)
    fig.supxlabel(f"Tuned GMM silhouette in its original mixed feature space   ·   {period_scores}", fontsize=10)
    fig.savefig(output_path, dpi=165)
    plt.close(fig)


def plot_ward_test_results(scores, forecasts, output_path):
    """Show missed bookings and group-use percentages on the same 34 test weeks."""
    import matplotlib.pyplot as plt
    import numpy as np

    from clustering.models.ward import GROUPS

    fig, (ax_error, ax_share) = plt.subplots(1, 2, figsize=(11.5, 4.9), layout="constrained")
    fig.suptitle("Weekly Ward on 34 test weeks in 2017", fontsize=17)
    y_error, y_group = np.arange(2), np.arange(3)
    for offset, row, color in zip((-.17, .17), scores.itertuples(), ("#8796A8", "#0072B2")):
        errors = ax_error.barh(y_error + offset, (row.mae, row.mae_14), height=.31,
                              color=color, label=row.model)
        ax_error.bar_label(errors, fmt="%.2f", padding=3)
        assignments = forecasts.loc[forecasts["model"].eq(row.model), "group"]
        counts = assignments.value_counts().reindex(GROUPS, fill_value=0)
        shares = counts / len(assignments) * 100
        bars = ax_share.barh(y_group + offset, shares, height=.31, color=color)
        ax_share.bar_label(bars, labels=[f"{count} ({share:.1f}%)" for count, share in zip(counts, shares)],
                           padding=3)
    ax_error.set_yticks(y_error, ("30 days out", "14 days out"))
    ax_error.set_xlim(0, 1.2 * scores[["mae", "mae_14"]].max().max())
    ax_error.invert_yaxis()
    ax_error.set_title("Average forecast miss", loc="left")
    ax_error.set_xlabel("Completed bookings per week · lower is better")
    ax_error.legend(loc="lower right", frameon=False)
    ax_share.set_yticks(y_group, list(GROUPS.values()))
    ax_share.set_xlim(0, 100)
    ax_share.invert_yaxis()
    ax_share.set_title("Test weeks assigned to each group", loc="left")
    ax_share.set_xlabel("Share of weeks (%)")
    fig.savefig(output_path, dpi=165)
    plt.close(fig)


def plot_booking_baselines(output_dir):
    """Draw the two baseline fits using the same rows and preprocessing."""
    from clustering.evaluation import fit_assignments
    from clustering.features import select_baseline_features
    from clustering.preprocessing import GMM_DATA_PATH, TEST_START, build_baseline_preprocessor
    from clustering.tuning import BASELINE_SAMPLE_SIZE

    bookings = pd.read_csv(GMM_DATA_PATH)
    history = select_baseline_features(bookings.loc[bookings.ArrivalDateYear.lt(TEST_START.year)])
    sample = history.sample(n=min(BASELINE_SAMPLE_SIZE, len(history)), random_state=42).sort_index()
    features = build_baseline_preprocessor().fit_transform(sample)
    for model, filename in (("GMM spherical", "baseline_gmm.png"), ("Ward", "baseline_ward.png")):
        labels, _, _ = fit_assignments(model, features, features)
        plot_cluster_pca(features, labels, f"Baseline {model} clusters in 2D PCA",
                         f"{len(sample):,} pre-2017 bookings fitted with the shared preprocessing",
                         output_dir / filename)


def plot_selected_gmm(output_path):
    """Save the chosen five-group plot, recreating it in a fresh checkout."""
    from shutil import copyfile

    import numpy as np

    from clustering.features import GMM_SUBSET_INPUTS
    from clustering.models.gmm import fit_tuned_gmm
    from clustering.preprocessing import PROJECT_ROOT
    from clustering.tuning import TUNED_GMM_PREPROCESSING

    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved_plot = (PROJECT_ROOT / "outputs" / "clustering" / "gmm_booking_segments_s2_103_full"
                  / "gmm_all_clusters_2d.png")
    if saved_plot.is_file():
        copyfile(saved_plot, output_path)
        return

    full_fit = fit_tuned_gmm(include_all_arrivals=True)
    full_bookings = full_fit["bookings"]
    full_draw = np.sort(np.random.default_rng(42).choice(
        len(full_bookings), min(6000, len(full_bookings)), replace=False,
    ))
    guest_column = GMM_SUBSET_INPUTS["B"].index("TotalGuests")
    guest_scale = full_bookings["TotalGuests"].std(ddof=0)
    guest_weight = TUNED_GMM_PREPROCESSING["numeric_weights"][guest_column]
    display_jitter = (guest_column, .49 * guest_weight / guest_scale) if guest_scale > 0 else None
    plot_full_gmm_pca(
        full_fit["weighted_features"], full_bookings, full_draw,
        output_path, components=(0, 2),
        guest_display_jitter=display_jitter, explain_axes=True,
    )


def plot_project_models(output_dir):
    """Save the two baseline pictures and both tuned model views."""
    plot_booking_baselines(output_dir)
    plot_selected_gmm(output_dir / "tuned_gmm_full_booking_groups.png")
    plot_ward_booking_weeks(output_dir / "tuned_ward.png")


def plot_baseline_comparison(scores, output_path):
    """Compare only the two fits with identical preprocessing on held-out bookings."""
    import matplotlib.pyplot as plt

    test = scores.loc[scores["split"].eq("test") & scores["representation"].eq("no PCA")]
    groups = test["model"].replace({"GMM spherical": "Spherical GMM"})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, (column, heading, number_format) in zip(axes, (
        ("common_silhouette", "Silhouette · higher is better", "%.4f"),
        ("common_davies_bouldin", "Davies–Bouldin · lower is better", "%.4f"),
        ("common_negative_pct", "Negative silhouette · lower is better", "%.2f%%"),
    )):
        bars = ax.barh(groups, test[column], color=["#0072B2", "#D55E00"])
        ax.bar_label(bars, fmt=number_format, padding=4)
        ax.set_xlim(0, test[column].max() * 1.34)
        ax.invert_yaxis()
        ax.set_title(heading, fontsize=10)
    count = int(test["scored_bookings"].iloc[0])
    fig.suptitle("Ward and spherical GMM booking baselines", fontsize=16)
    fig.supxlabel(f"Same preprocessing and same {count:,} held-out bookings", fontsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    plt.close(fig)


def main():
    import argparse
    from zipfile import ZIP_DEFLATED, ZipFile

    from clustering.preprocessing import PROJECT_ROOT

    parser = argparse.ArgumentParser(description="Generate City Hotel model plots.")
    parser.add_argument(
        "--view", choices=("all", "gmm", "ward", "tuned", "baselines", "comparison"), default="all",
        help="Choose the plots to generate. Comparison uses the matched Ward and GMM baselines.",
    )
    view = parser.parse_args().view
    output_dir = PROJECT_ROOT / "outputs" / "clustering" / "project_visualizations"
    names = []
    if view in ("all", "baselines"):
        plot_booking_baselines(output_dir)
        names.extend(("baseline_gmm.png", "baseline_ward.png"))
    if view in ("all", "tuned", "gmm"):
        name = "tuned_gmm_full_booking_groups.png"
        plot_selected_gmm(output_dir / name)
        names.append(name)
    if view in ("all", "tuned", "ward"):
        plot_ward_booking_weeks(output_dir / "tuned_ward.png")
        names.extend(("tuned_ward.png", "ward_dendrogram.png"))
    if view == "comparison":
        from clustering.evaluation import run_baselines

        name = "baseline_comparison.png"
        plot_baseline_comparison(run_baselines(with_pca=False)["scores"], output_dir / name)
        names.append(name)
    filename = "model_visualizations.zip" if view == "all" else f"visualizations_{view}.zip"
    archive_path = output_dir / filename
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(output_dir / name, arcname=name)
    print(f"Saved model plots to {output_dir}")
    print(f"Saved the complete set to {archive_path}")


def plot_gmm_inputs(df, output_dir):
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    # Each dot is one booking. Transparent dots show where bookings overlap.
    plt.figure(figsize=(9, 5))
    plt.scatter(df["LeadTime"], df["TotalNights"], s=9, alpha=0.2)
    plt.title("City Hotel Bookings Before GMM Clustering")
    plt.xlabel("Lead Time (Days Before Scheduled Arrival)")
    plt.ylabel("Total Nights")
    plt.tight_layout()
    plt.savefig(output_dir / "gmm_inputs.png", dpi=150)
    plt.close()

    print("\nScatter plot saved to:", output_dir / "gmm_inputs.png")


def plot_validation_clusters(features, labels, model, output_path: Path):
    """Save the validation assignments and learned means in original units."""
    import matplotlib.pyplot as plt
    from clustering.evaluation.profiles import attach_cluster_labels

    labeled = attach_cluster_labels(features, labels)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    colors = ("#00788B", "#AA4600", "#79489C")
    for cluster, color in enumerate(colors):
        points = labeled[labeled["cluster"] == cluster]
        ax.scatter(
            points["LeadTime"], points["TotalNights"], color=color,
            s=11, alpha=0.28, linewidths=0, label=f"Cluster {cluster} ({len(points):,})",
        )
    ax.scatter(
        model.means_[:, 0], model.means_[:, 1], marker="X", s=95,
        color="#20242B", edgecolors="white", linewidths=0.8, label="Learned means",
    )
    ax.set_title("GMM assignments on validation bookings\nJanuary–April 2017", loc="left")
    ax.set_xlabel("Lead time (days)")
    ax.set_ylabel("Total nights (symlog display)")
    ax.set_yscale("symlog", linthresh=5)
    ax.set_yticks([0, 1, 2, 3, 5, 10, 20, 40], labels=["0", "1", "2", "3", "5", "10", "20", "40"])
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_full_gmm_assignments(
    bookings: pd.DataFrame, output_path: Path, *, training_bookings: int, show: bool = False,
) -> None:
    """Plot a sample of final-model assignments in original booking units."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    colors = BOOKING_GROUP_COLORS
    profiles = list(dict.fromkeys([*colors, *bookings["profile"].unique()]))
    present = set(bookings["profile"])
    profiles = [name for name in profiles if name in present]
    palette = {name: colors.get(name, plt.get_cmap("tab10")(i % 10)) for i, name in enumerate(profiles)}

    # A small display-only offset makes points with the same recorded counts visible.
    rng = np.random.default_rng(42)
    x = bookings["LeadTime"].to_numpy() + rng.uniform(-.6, .6, len(bookings))
    y = bookings["TotalNights"].to_numpy() + rng.uniform(-.22, .22, len(bookings))
    guests = bookings["TotalGuests"]
    panels = (
        ("One guest", guests.eq(1)),
        ("Two guests", guests.eq(2)),
        ("Three or more guests", guests.ge(3)),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.976, top=.75, bottom=.24, wspace=.14)
    fig.suptitle("City Hotel GMM assignments", x=.08, y=.955, ha="left",
                 fontsize=24, fontweight="bold", color="#172941")
    fig.text(.08, .865, f"GMM fitted on {training_bookings:,} bookings  •  "
             f"{len(bookings):,} sampled bookings shown", color="#485A72", fontsize=11)

    for ax, (title, mask) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.grid(color="#DCE5EF", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B5C3D2")
        ax.tick_params(length=0, colors="#485A72")
        ax.set_title(f"{title}  ·  {mask.sum():,}", loc="left", fontsize=13, pad=12, color="#172941")
        # Draw the less frequent groups last so they remain visible.
        order = bookings.loc[mask, "profile"].value_counts().index
        for name in order:
            keep = (mask & bookings["profile"].eq(name)).to_numpy()
            ax.scatter(x[keep], y[keep], color=palette[name], s=12, alpha=.38, linewidths=0)
        flagged = (mask & bookings["borderline"]).to_numpy()
        ax.scatter(x[flagged], y[flagged], facecolors="none", edgecolors="#172941",
                   s=37, linewidths=.85, zorder=4)
        ax.set_yscale("symlog", linthresh=5)
        ax.set_xlim(-5, max(30, float(x.max()) + 10))
        ax.set_ylim(-.5, max(7, float(y.max()) * 1.13))
        ax.yaxis.set_major_locator(FixedLocator([tick for tick in (0, 1, 3, 5, 7, 10, 20, 40, 60)
                                                if tick < ax.get_ylim()[1]]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Days booked ahead", color="#485A72", labelpad=9)
    axes[0].set_ylabel("Nights booked (compressed above 5)", color="#485A72")

    handles = [Line2D([], [], marker="o", linestyle="none", color=palette[name],
                      markersize=7, label=name) for name in profiles]
    handles.append(Line2D([], [], marker="o", linestyle="none", color="#172941",
                          markerfacecolor="none", markersize=7, label="Borderline assignment"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .085), ncol=3,
               frameon=False, fontsize=10)
    fig.text(.08, .036, "Country contributes to the model but is omitted from this view. "
             "Small display offsets separate identical booking counts.", fontsize=9, color="#485A72")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    if show:
        plt.show()
    plt.close(fig)


def plot_full_gmm_pca(
    features: np.ndarray, bookings: pd.DataFrame, sample_indices: np.ndarray,
    output_path: Path, *, guest_display_jitter: tuple[int, float] | None = None,
    components: tuple[int, int] = (0, 1), explain_axes: bool = False, show: bool = False,
) -> None:
    """Project fitted GMM inputs into two dimensions while retaining assigned labels."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from sklearn.decomposition import PCA

    projection = PCA(n_components=max(components)+1, svd_solver="full").fit(features)
    plotted_features = features[sample_indices].copy()
    if guest_display_jitter is not None:
        guest_column, half_width = guest_display_jitter
        rng = np.random.default_rng(42)
        plotted_features[:, guest_column] += rng.uniform(-half_width, half_width, len(sample_indices))
    coordinates = projection.transform(plotted_features)[:, components]
    sample = bookings.iloc[sample_indices]
    fig, ax = plt.subplots(figsize=(12.3, 7.5) if explain_axes else (9.5, 7.5), layout="constrained")
    medians = bookings.groupby("profile")[["LeadTime", "TotalNights", "TotalGuests"]].median()

    # Draw larger groups behind less frequent ones so small groups remain visible.
    legend_entries = []
    for i, profile in enumerate(sample["profile"].value_counts().index):
        mask = sample["profile"].eq(profile).to_numpy()
        color, marker = PCA_BOOKING_GROUP_MARKERS.get(profile, (plt.get_cmap("tab10")(i % 10), "o"))
        ax.scatter(
            coordinates[mask, 0], coordinates[mask, 1],
            s=15 if marker != "o" else 11, alpha=.68, color=color, marker=marker, edgecolors="none",
        )
        label = profile
        if explain_axes:
            lead, nights, guests = medians.loc[profile]
            guest_unit = "guest" if guests == 1 else "guests"
            night_unit = "night" if nights == 1 else "nights"
            label += f"\n{lead:g} days ahead · {nights:g} {night_unit} · {guests:g} {guest_unit}"
        legend_entries.append(
            Line2D([], [], color=color, marker=marker, linestyle="none", markersize=7, label=label)
        )

    if explain_axes:
        flagged = sample["borderline"].to_numpy()
        ax.scatter(
            coordinates[flagged, 0], coordinates[flagged, 1], facecolors="none",
            edgecolors="#182A44", s=40, linewidth=.85, zorder=4,
        )
        legend_entries.append(Line2D(
            [], [], marker="o", markerfacecolor="none", markeredgecolor="#182A44",
            linestyle="none", markersize=7, label="Borderline assignment",
        ))

    ax.set_title("Five City Hotel booking groups" if explain_axes else "Tuned GMM clusters in 2D PCA",
                 fontsize=19, pad=32)
    ax.text(
        0, 1.015, f"{len(sample):,} bookings shown from {len(features):,} fitted bookings",
        transform=ax.transAxes, color="#485A72", fontsize=10,
    )
    first, second = components
    x_label = f"PC{first+1} ({projection.explained_variance_ratio_[first]:.1%} of variance)"
    y_label = f"PC{second+1} ({projection.explained_variance_ratio_[second]:.1%} of variance)"
    if components == (0, 2):
        # Derive the direction of the explanations from the fitted loadings.
        x_direction = "right" if projection.components_[first, 2] > 0 else "left"
        longer_direction = "up" if projection.components_[second, 1] > 0 else "down"
        earlier_direction = "up" if projection.components_[second, 0] > 0 else "down"
        x_label += f"\nLarger parties tend to sit farther {x_direction}"
        y_label += f"\nLonger stays {longer_direction} · farther-ahead bookings {earlier_direction}"
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_axisbelow(True)
    ax.grid(color="#E3EAF2", linewidth=.6, alpha=.6)
    if explain_axes:
        ax.legend(handles=legend_entries, title="GMM groups\nTypical booking (median)",
                  loc="center left", bbox_to_anchor=(1.01,.5), labelspacing=1.25,
                  frameon=False, fontsize=9.5)
    else:
        ax.legend(handles=legend_entries, title="GMM group", loc="best", framealpha=.98)
    note = "PCA is used for display. The colors show the original GMM assignments."
    if guest_display_jitter is not None:
        note = "Guest counts are offset by less than half a guest for display. Model inputs and assignments are unchanged."
    fig.supxlabel(note, fontsize=9, color="#485A72")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    if show:
        plt.show()
    plt.close(fig)


def plot_far_ahead_and_long_stay(
    bookings: pd.DataFrame, full_profiles: pd.DataFrame, output_path: Path,
) -> None:
    """Show the two GMM groups in original booking units."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    group_names = ("Far-ahead booking", "Longer stay for two")
    pair = bookings.loc[bookings["profile"].isin(group_names)]
    if pair.empty:
        return
    profiles = full_profiles.set_index("profile")
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10.2, 6.5), layout="constrained")
    handles = []
    for name in group_names:
        rows = pair.loc[pair["profile"].eq(name)]
        if rows.empty:
            continue
        color, marker = PCA_BOOKING_GROUP_MARKERS[name]
        ax.scatter(
            rows["LeadTime"], rows["TotalNights"]+rng.uniform(-.18, .18, len(rows)),
            color=color, marker=marker, s=24, alpha=.55, edgecolors="none",
        )
        usual = profiles.loc[name]
        handles.append(Line2D(
            [], [], color=color, marker=marker, linestyle="none", markersize=7,
            label=f"{name}  ({len(rows):,} shown; median {usual.LeadTime:g} days, {usual.TotalNights:g} nights)",
        ))

    ax.set_title("Far-ahead bookings and longer stays", loc="left", fontsize=21, fontweight="bold", pad=34)
    ax.text(
        0, 1.018, f"{len(pair):,} sampled bookings  •  Groups assigned by the full GMM model",
        transform=ax.transAxes, color="#485A72", fontsize=10,
    )
    ax.set_xlabel("Days booked ahead")
    ax.set_ylabel("Nights booked (compressed above 8)")
    ax.set_xlim(-5, max(30, float(pair["LeadTime"].max())+12))
    ax.set_yscale("symlog", linthresh=8)
    ax.set_ylim(-.5, max(12, float(pair["TotalNights"].max())*1.12))
    ax.yaxis.set_major_locator(FixedLocator(
        [tick for tick in (0, 1, 3, 5, 6, 7, 8, 12, 20, 30, 50) if tick < ax.get_ylim()[1]]
    ))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_axisbelow(True)
    ax.grid(color="#E3EAF2", linewidth=.75)
    ax.legend(handles=handles, loc="upper right", framealpha=.96, fontsize=9)
    fig.supxlabel(
        "Small vertical offsets reveal stacked points. Guest count and country are used by GMM but are not shown here.",
        fontsize=9, color="#485A72",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    plt.close(fig)


def plot_full_gmm_2d(bookings: pd.DataFrame, output_path: Path, *, show: bool = False) -> None:
    """Place all five GMM labels on a shared lead-time axis with party-size bands."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    guests = bookings["TotalGuests"].to_numpy()
    bands = np.select([guests == 1, guests == 2], [0, 1], default=2)
    nights = bookings["TotalNights"].to_numpy()
    max_nights = max(14, int(nights.max()))
    band_height = 0.83
    offset = 0.09
    rng = np.random.default_rng(42)
    night_position = offset + band_height * np.log1p(nights) / np.log1p(max_nights)
    night_position += rng.uniform(-.014, .014, len(nights))
    vertical = bands + night_position

    fig, ax = plt.subplots(figsize=(12, 8.3))
    fig.subplots_adjust(left=.215, right=.972, top=.84, bottom=.20)
    for band in range(3):
        ax.axhspan(band, band + 1, color=("#F5F8FC" if band % 2 == 0 else "white"), zorder=0)
    for boundary in (1, 2):
        ax.axhline(boundary, color="#AAB8CA", linewidth=1)

    handles = []
    for i, name in enumerate(bookings["profile"].value_counts().index):
        mask = bookings["profile"].eq(name).to_numpy()
        color, marker = PCA_BOOKING_GROUP_MARKERS.get(name, (plt.get_cmap("tab10")(i % 10), "o"))
        ax.scatter(
            bookings.loc[mask, "LeadTime"], vertical[mask],
            color=color, marker=marker, s=14, alpha=.55, edgecolors="none",
        )
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="none",
                              markersize=7, label=name))

    ticks = np.asarray([0, 1, 3, 7, 14])
    levels = offset + band_height * np.log1p(ticks) / np.log1p(max_nights)
    ax.set_yticks(np.concatenate([band+levels for band in range(3)]),
                  labels=list(ticks)*3, fontsize=9)
    ax.set_ylim(0, 3)
    ax.set_xlim(-5, bookings["LeadTime"].max()+12)
    for band, label in enumerate(("One guest", "Two guests", "Three or more\nguests")):
        ax.text(-.07, band + .50, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center", color="#172941", fontsize=12, fontweight="bold")
    ax.set_xlabel("Days booked ahead", labelpad=9)
    ax.set_axisbelow(True)
    ax.grid(color="#DCE5EF", linewidth=.7)
    ax.tick_params(length=0)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#AAB8CA")
    fig.suptitle("All five City Hotel booking groups", x=.08, y=.953, ha="left",
                 fontsize=22, fontweight="bold", color="#172941")
    fig.text(.08,.895,f"{len(bookings):,} sampled bookings  •  Nights are shown on a compressed scale within each guest band",
             fontsize=11,color="#485A72")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .064), ncol=3,
               frameon=False, fontsize=10)
    fig.text(.08,.022,"Small vertical offsets reveal stacked points. "
             "Country is used by GMM but is not shown here.",fontsize=9,color="#485A72")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    if show:
        plt.show()
    plt.close(fig)


def plot_gmm_membership_map(
    sample: pd.DataFrame, memberships: np.ndarray, names: dict[int, str],
    output_path: Path, *, show: bool = False,
) -> None:
    """Display each booking at the weighted average of its five group anchors."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    profile_order = (
        "Far-ahead booking", "Longer stay for two", "Larger party",
        "Typical stay for two", "Short-notice solo",
    )
    angle = np.deg2rad([126, 54, -18, -90, -162])
    vertices = np.column_stack([np.cos(angle), np.sin(angle)])
    lookup = {name: cluster for cluster, name in names.items()}
    ordered_names = profile_order if set(names.values()) == set(profile_order) else tuple(names.values())
    cluster_order = [lookup[name] for name in ordered_names]
    ordered_memberships = memberships[:, cluster_order]
    coordinates = ordered_memberships @ vertices

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(left=.08, right=.92, top=.81, bottom=.15)
    closed = np.vstack([vertices, vertices[0]])
    ax.fill(closed[:, 0], closed[:, 1], color="#F3F7FB", zorder=0)
    ax.plot(closed[:, 0], closed[:, 1], linewidth=1.2, color="#BCCBDD", zorder=1)
    for i, (vertex, label, cluster) in enumerate(zip(vertices, ordered_names, cluster_order)):
        color, marker = PCA_BOOKING_GROUP_MARKERS.get(label, (plt.get_cmap("tab10")(i % 10), "o"))
        mask = sample["cluster"].eq(cluster).to_numpy()
        ax.scatter(
            coordinates[mask, 0], coordinates[mask, 1],
            color=color, marker=marker, s=13, alpha=.62, edgecolors="none", zorder=2,
        )
        ax.scatter(*vertex, marker=marker, s=72, color=color, edgecolors="white", linewidth=.8, zorder=4)
        text_x, text_y = vertex * 1.13
        alignment = "center" if abs(text_x) < .1 else ("left" if text_x > 0 else "right")
        ax.text(text_x, text_y, label, ha=alignment, va="center", color=color,
                fontsize=12, fontweight="bold")

    flagged = sample["borderline"].to_numpy()
    ax.scatter(coordinates[flagged, 0], coordinates[flagged, 1], facecolors="none",
               edgecolors="#172941", s=48, linewidth=.9, zorder=3)

    # A real booking near a 55/45 split makes the space between two anchors tangible.
    if set(profile_order[:2]).issubset(lookup):
        pair = ordered_memberships[:, :2]
        candidates = np.flatnonzero(flagged & (pair.sum(axis=1) >= .98))
        if len(candidates):
            chosen = candidates[np.argmin(np.abs(pair[candidates, 0]-.55))]
            row = sample.iloc[chosen]
            text = (f"{row.LeadTime:g} days ahead, {row.TotalNights:g} nights, {row.TotalGuests:g} guests\n"
                    f"{pair[chosen,0]:.0%} far-ahead · {pair[chosen,1]:.0%} longer stay")
            ax.annotate(text, xy=coordinates[chosen], xytext=(0, 1.12),
                        ha="center", va="bottom", fontsize=10, color="#172941",
                        arrowprops={"arrowstyle":"->","color":"#485A72","linewidth":1.1}, zorder=5)

    ax.set_xlim(-1.53, 1.53)
    ax.set_ylim(-1.28, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle("How GMM assigns bookings to five groups", fontsize=20, y=.965, color="#172941")
    fig.text(.5,.9,f"{len(sample):,} sampled bookings  •  Each position uses all five membership scores",
             ha="center",color="#485A72",fontsize=11)
    flag_handle = Line2D([], [], marker="o", markersize=7, linestyle="none",
                         markerfacecolor="none", color="#172941",
                         label="Borderline · the top two scores are within 20 percentage points")
    fig.legend(handles=[flag_handle], loc="lower center", bbox_to_anchor=(.5,.103),
               frameon=False, fontsize=10)
    fig.text(.5,.053,"A point near a corner has strong membership in that group. "
             "Distances on this map reflect membership scores.",
             ha="center",fontsize=9,color="#485A72")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165)
    if show:
        plt.show()
    plt.close(fig)


def save_metric_plots(results: list[dict[str, Any]], output_dir: Path):
    """Save the five metric plots and mark the original component count."""
    import matplotlib.pyplot as plt

    plots = (
        ("silhouette", "Validation silhouette", "Silhouette score",
         (("validation_silhouette", "Validation"),)),
        ("davies_bouldin", "Validation Davies–Bouldin index", "Davies–Bouldin index",
         (("validation_davies_bouldin", "Validation"),)),
        ("bic", "Training and validation BIC", "BIC",
         (("training_bic", "Training"), ("validation_bic", "Validation"))),
        ("log_likelihood", "Validation average log-likelihood", "Log-likelihood per booking",
         (("validation_average_log_likelihood", "Validation"),)),
        ("inertia", "Validation inertia (elbow plot)", "Sum of squared Euclidean distances",
         (("validation_inertia", "Validation"),)),
    )
    components = results["n_components"]
    baseline = GMM_BASELINE_CONFIG["n_components"]
    is_baseline = components.eq(baseline)
    for filename, title, y_label, series in plots:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for column, label in series:
            line, = ax.plot(components, results[column], marker="o", label=label)
            ax.scatter(components[is_baseline], results.loc[is_baseline, column],
                       color=line.get_color(), edgecolor="#1F2937", s=95, zorder=3)
        ax.axvline(baseline, color="#64748B", linestyle="--", linewidth=1,
                   label=f"Baseline (K={baseline})")
        ax.set(title=title, xlabel="Number of components (K)", ylabel=y_label)
        ax.set_xticks(components)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.savefig(output_dir / f"{filename}.png", dpi=160)
        plt.close(fig)


def plot_standardization_comparison(results, output_path: Path):
    """Compare the two representations over K using common metric units."""
    import matplotlib.pyplot as plt

    panels = (
        ("validation_silhouette_standardized_space", "Validation silhouette", "Standardized space"),
        ("validation_davies_bouldin_standardized_space", "Validation Davies–Bouldin", "Standardized space"),
        ("validation_inertia_standardized_space", "Validation inertia", "Standardized space"),
        ("training_bic_original_units", "Training BIC", "Original feature units"),
        ("validation_bic_original_units", "Validation BIC", "Original feature units"),
        ("validation_mean_log_likelihood_original_units", "Validation mean log-likelihood", "Original feature units"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharex=True)
    for ax, (column, title, units) in zip(axes.flat, panels):
        for representation, group in results.groupby("representation", sort=False):
            ax.plot(group["n_components"], group[column], marker="o", label=f"{representation.capitalize()} fit")
        ax.axvline(GMM_BASELINE_CONFIG["n_components"], color="#64748B", linestyle="--", linewidth=1)
        ax.set(title=title, ylabel=units)
        ax.set_xticks(sorted(results["n_components"].unique()))
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    fig.supxlabel("Number of components (K) · Dashed line marks the original K=3 baseline")
    fig.suptitle("GMM component search with and without feature standardization", fontweight="bold")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_regularization_comparison(results: pd.DataFrame, output_dir: Path):
    """Plot validation trade-offs and narrow-component diagnostics for every K."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    quality = (
        ("validation_silhouette_standardized_space", "Validation silhouette", "linear"),
        ("validation_davies_bouldin_standardized_space", "Validation Davies–Bouldin", "linear"),
        ("validation_inertia_standardized_space", "Validation inertia", "linear"),
        ("validation_bic_original_units", "Validation BIC (original units)", "linear"),
        ("validation_mean_log_likelihood_original_units", "Validation mean log-likelihood", "linear"),
        ("training_seconds", "Fit time (seconds)", "linear"),
    )
    diagnostics = (
        ("min_covariance_eigenvalue_standardized", "Minimum covariance eigenvalue", "log"),
        ("narrowest_sd_total_nights", "Narrowest fitted spread (nights)", "log"),
        ("narrowest_cluster_one_night_percentage", "One-night share of narrowest cluster (%)", "linear"),
        ("validation_ari_vs_default_regularization", "Assignment agreement vs. default (ARI)", "linear"),
    )
    values = sorted(results["reg_covar"].unique())
    for filename, title, panels, columns in (
        ("metrics.png", "GMM regularization metrics", quality, 3),
        ("diagnostics.png", "GMM covariance and assignment diagnostics", diagnostics, 2),
    ):
        fig, axes = plt.subplots(2, columns, figsize=(4.5 * columns, 6.5), layout="constrained", sharex=True)
        for ax, (column, panel_title, scale) in zip(axes.flat, panels):
            for components, group in results.groupby("n_components", sort=True):
                ax.plot(group["reg_covar"], group[column], marker="o", label=f"K={components}")
            ax.set(title=panel_title, xscale="log", yscale=scale)
            ax.set_xticks(values, labels=[f"{value:.0e}" for value in values])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", alpha=0.25)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncols=len(labels), frameon=False)
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
        fig.supxlabel("Covariance regularization (reg_covar)")
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def plot_feature_candidate_distributions(features: pd.DataFrame, frequencies: pd.DataFrame, output_dir: Path):
    """Save count-aware numerical and nominal frequency plots for training bookings."""
    import matplotlib.pyplot as plt

    titles = {
        "PreviousBookingsNotCanceled": "Previous bookings not canceled",
        "PreviousCancellations": "Previous cancellations",
        "IsRepeatedGuest": "Repeat guest (0/1)",
    }
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    for ax, name in zip(axes.flat, GMM_NUMERIC_CANDIDATES):
        values = features[name].dropna()
        if name == "LeadTime":
            ax.hist(values, bins=28, color="#087F8C", edgecolor="white", log=True)
        else:
            counts = values.value_counts().sort_index()
            ax.bar(counts.index, counts, color="#087F8C", log=True)
            if len(counts) <= 12:
                ax.set_xticks(counts.index)
        ax.set_title(titles.get(name, name))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Numerical booking features | Training arrivals", fontweight="bold")
    fig.supylabel("Bookings (log scale)")
    fig.savefig(output_dir / "numerical_distributions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
    for ax, name in zip(axes.flat, GMM_CATEGORICAL_CANDIDATES):
        values = frequencies.loc[frequencies["feature"].eq(name)].sort_values("percentage")
        ax.barh(values["value"], values["percentage"], color="#375C8A")
        for row, pct in enumerate(values["percentage"]):
            ax.text(pct + 1, row, f"{pct:.2f}%", va="center", fontsize=8)
        ax.set(title=name, xlim=(0, 114), xticks=[0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Categorical booking features | Training arrivals", fontweight="bold")
    fig.supxlabel("Share of bookings with an observed value (%)")
    fig.savefig(output_dir / "categorical_frequencies.png", dpi=160)
    plt.close(fig)


def plot_feature_candidate_correlations(correlation: pd.DataFrame, output_path: Path):
    """Plot a labeled Spearman correlation matrix for the candidate counts."""
    import matplotlib.pyplot as plt

    labels = correlation.columns.to_list()
    labels[labels.index("PreviousBookingsNotCanceled")] = "Previous bookings\nnot canceled"
    labels[labels.index("PreviousCancellations")] = "Previous cancellations"
    fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r")
    for row, values in enumerate(correlation.to_numpy()):
        for column, value in enumerate(values):
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.6 else "#1F2937", fontsize=9)
    ticks = list(range(len(labels)))
    ax.set_xticks(ticks, labels, rotation=40, ha="right")
    ax.set_yticks(ticks, labels)
    ax.set_title("Spearman correlations | Training arrivals", fontweight="bold")
    fig.colorbar(image, ax=ax, shrink=0.78, label="Spearman correlation")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_gmm_subset_assignments(validation, assignments, profiles, output_dir: Path):
    """Plot each validation partition in the original units of its fit subset."""
    import matplotlib.pyplot as plt

    for subset in ("A", "B"):
        dimensions = 2 if subset == "A" else 3
        fields = ["LeadTime", "TotalNights", "TotalGuests"][:dimensions]
        means = ["mean_lead_time", "mean_total_nights", "mean_total_guests"][:dimensions]
        projection = {} if dimensions == 2 else {"projection": "3d"}
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained", subplot_kw=projection)
        fits = sorted((k, labels) for (name, k), labels in assignments.items() if name == subset)
        for ax, (components, labels) in zip(axes.flat, fits):
            profile = profiles.loc[profiles["subset"].eq(subset) & profiles["n_components"].eq(components)]
            for cluster in range(components):
                points = validation.loc[labels == cluster, fields].to_numpy()
                ax.scatter(*points.T, color=plt.get_cmap("tab10")(cluster), s=8, alpha=0.23,
                           linewidths=0, label=f"{cluster}")
            ax.scatter(*profile[means].to_numpy().T, marker="X", s=68, color="#17212B",
                       edgecolors="white", linewidths=0.7, label="Fitted mean")
            ax.set(title=f"K={components}", xlabel="Lead time (days)", ylabel="Total nights")
            if dimensions == 2:
                ax.set_yscale("symlog", linthresh=5)
                ax.set_yticks([0, 1, 2, 3, 5, 10, 20, 40], labels=["0", "1", "2", "3", "5", "10", "20", "40"])
                ax.grid(alpha=0.2)
            else:
                ax.set_zlabel("Total guests")
                ax.view_init(elev=23, azim=-61)
            ax.legend(title="Cluster", ncols=3, loc="upper right", fontsize=8, framealpha=0.85)
        suffix = " Nights axis uses a symmetric log scale." if dimensions == 2 else ""
        fig.suptitle(f"Subset {subset} | Validation cluster assignments", fontweight="bold")
        fig.supxlabel(f"Each point is a booking. Crosses mark fitted means.{suffix}", fontsize=10)
        fig.savefig(output_dir / f"subset_{subset.lower()}_{dimensions}d.png", dpi=160)
        plt.close(fig)


def plot_gmm_subset_metrics(results: pd.DataFrame, output_dir: Path):
    """Compare shared geometry and show native fit metrics in separate panels."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
    columns = (
        ("silhouette_common_3d", "Silhouette | Common 3D space"),
        ("davies_bouldin_common_3d", "Davies–Bouldin | Common 3D space"),
        ("silhouette_common_2d", "Silhouette | Common 2D space"),
        ("davies_bouldin_common_2d", "Davies–Bouldin | Common 2D space"),
    )
    for ax, (column, title) in zip(axes.flat, columns):
        for subset, group in results.groupby("subset"):
            ax.plot(group["n_components"], group[column], marker="o", label=f"Subset {subset}")
        ax.set(title=title, xticks=sorted(results["n_components"].unique()))
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("Validation cluster geometry on shared standardized features", fontweight="bold")
    fig.supxlabel("Number of components (K)")
    fig.savefig(output_dir / "shared_metrics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), layout="constrained", sharex=True)
    columns = (
        ("training_bic_native_standardized", "Training BIC"),
        ("validation_mean_log_likelihood_native_standardized", "Validation mean log-likelihood"),
        ("inertia_native_standardized", "Validation inertia"),
    )
    for row, (subset, group) in zip(axes, results.groupby("subset")):
        for ax, (column, title) in zip(row, columns):
            ax.plot(group["n_components"], group[column], marker="o", color={"A": "#17628D", "B": "#A34B22"}[subset])
            ax.set(title=f"Subset {subset} | {title}", xticks=group["n_components"])
            ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Native fit metrics | Compare K within each subset", fontweight="bold")
    fig.supxlabel("Number of components (K)")
    fig.savefig(output_dir / "native_metrics.png", dpi=160)
    plt.close(fig)


def plot_gmm_subset_profiles(profiles: pd.DataFrame, output_path: Path):
    """Visualize sizes, one-night and two-guest shares, and profile-only flags."""
    import matplotlib.pyplot as plt

    columns = [
        "percentage", "one_night_percentage", "two_guest_percentage",
        "validation_percentage_HasMinor", "validation_percentage_IsRepeatedGuest",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), layout="constrained")
    for ax, (subset, group) in zip(axes, profiles.groupby("subset")):
        values = group[columns].to_numpy(dtype=float)
        heatmap = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        for row, vector in enumerate(values):
            for column, value in enumerate(vector):
                ax.text(column, row, f"{value:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if value >= 58 else "#16242E")
        row_labels = [f"K={k} · cluster {cluster}" for k, cluster in zip(group["n_components"], group["cluster"])]
        ax.set_yticks(range(len(row_labels)), row_labels, fontsize=8)
        ax.set_xticks(range(len(columns)), ["Size", "One night", "Two guests", "Has minor", "Repeat guest"],
                      rotation=30, ha="right")
        ax.set_title(f"Subset {subset}")
    fig.colorbar(heatmap, ax=axes, shrink=0.82, label="Share (%)")
    fig.suptitle("Validation cluster profiles | Booking shares", fontweight="bold")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_gmm_log_distributions(original, logged, output_path: Path):
    """Compare the training distributions on their respective axes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, name in zip(axes, ("LeadTime", "TotalNights")):
        bins = 30
        if name == "TotalNights":
            bins = [value - 0.5 for value in range(int(original[name].max()) + 2)]
        row[0].hist(original[name], bins=bins, color="#17628D", edgecolor="white")
        row[1].hist(logged[name], bins=30, color="#A34B22", edgecolor="white")
        row[0].set(xlabel=name, title=f"{name} | Original")
        row[1].set(xlabel=f"log1p({name})", title=f"{name} | After log1p")
        for ax in row:
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
    fig.suptitle("Training distributions before standardization", fontweight="bold")
    fig.supylabel("Training bookings per bin")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_gmm_transformation_metrics(results: pd.DataFrame, concentration: pd.DataFrame, output_dir: Path):
    """Plot shared geometry, corrected densities, and exact-count concentrations."""
    import matplotlib.pyplot as plt

    labels = {
        "scaler-only": "Scaler only",
        "log-lead": "Log LeadTime",
        "log-lead-nights": "Log LeadTime + TotalNights",
    }
    figures = (
        ("shared_metrics.png", "Validation geometry in the shared original-feature space", results, (
            ("silhouette_common_3d", "Silhouette"),
            ("davies_bouldin_common_3d", "Davies–Bouldin"),
        )),
        ("corrected_density.png", "Density metrics in original units | Compare within each subset", results, (
            ("training_bic_original_units", "Training BIC"),
            ("validation_mean_log_likelihood_original_units", "Validation mean log-likelihood"),
        )),
        ("concentration.png", "Validation bookings assigned to exact-count clusters", concentration, (
            ("bookings_in_pure_one_night_clusters", "All bookings in cluster stay one night"),
            ("bookings_in_pure_two_guest_clusters", "All bookings in cluster have two guests"),
        )),
    )
    for filename, title, table, measures in figures:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharex=True)
        for row, (subset, group) in zip(axes, table.groupby("subset")):
            for ax, (column, panel) in zip(row, measures):
                for transformation, display_name in labels.items():
                    variant = group.loc[group["transformation"].eq(transformation)].sort_values("n_components")
                    ax.plot(variant["n_components"], variant[column], marker="o", label=display_name)
                ax.set(title=f"Subset {subset} | {panel}", xticks=sorted(group["n_components"].unique()))
                if filename == "concentration.png":
                    maximum = table[column].max()
                    ax.set_ylim(-0.04 * maximum, 1.08 * maximum)
                ax.grid(axis="y", alpha=0.25)
        handles, plot_labels = axes[0, 0].get_legend_handles_labels()
        for ax in axes[-1]:
            ax.set_xlabel("Number of components (K)")
        fig.legend(handles, plot_labels, loc="outside lower center", ncols=3, frameon=False)
        fig.suptitle(title, fontweight="bold")
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def plot_pca_scree(directions: pd.DataFrame, output_path: Path):
    """Show variance explained by each PC and by the first two together."""
    import matplotlib.pyplot as plt

    names = directions["component"]
    explained = 100 * directions["explained_variance_ratio"]
    cumulative = 100 * directions["cumulative_explained_variance_ratio"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    bars = ax.bar(names, explained, color="#17628D", alpha=0.85, label="Individual")
    ax.bar_label(bars, labels=[f"{value:.1f}%" for value in explained], padding=4)
    ax.plot(names, cumulative, color="#A34B22", marker="o", label="Cumulative")
    ax.annotate(f"{cumulative.iloc[1]:.1f}% retained", (1, cumulative.iloc[1]),
                xytext=(-8, 15), textcoords="offset points", ha="right", color="#A34B22")
    ax.set(title="PCA scree plot | Standardized training bookings",
           xlabel="Principal component", ylabel="Training variance explained (%)", ylim=(0, 108))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_pca_gmm_assignments(coordinates, assignments, directions, output_path: Path):
    """Display both models' validation labels on the same PCA coordinates."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    counts = sorted({k for _, k in assignments})
    palette = plt.get_cmap("tab10")
    fig, axes = plt.subplots(
        2, len(counts), figsize=(15, 7.5), layout="constrained",
        sharex=True, sharey=True, squeeze=False,
    )
    for row, model in zip(axes, ("A", "B")):
        for ax, components in zip(row, counts):
            labels = assignments[model, components]
            for cluster in range(components):
                points = coordinates.loc[labels == cluster]
                ax.scatter(points["PC1"], points["PC2"], color=palette(cluster), s=8, alpha=0.26, linewidths=0)
            ax.set_title(f"Model {model} | K={components}")
            ax.grid(alpha=0.18)
    for index, ratio in enumerate(directions["explained_variance_ratio"].iloc[:2]):
        label = f"PC{index + 1} ({100 * ratio:.1f}% of training variance)"
        if index == 0:
            for ax in axes[-1]:
                ax.set_xlabel(label)
        else:
            for ax in axes[:, 0]:
                ax.set_ylabel(label)
    handles = [
        Line2D([], [], color=palette(cluster), marker="o", linestyle="none", label=str(cluster))
        for cluster in range(max(counts))
    ]
    fig.legend(handles=handles, title="Cluster ID within each fit", loc="outside lower center",
               ncols=max(counts), frameon=False)
    fig.suptitle("Validation assignments in the training PCA projection", fontweight="bold")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_gmm_pca_metrics(results: pd.DataFrame, profiles: pd.DataFrame, output_path: Path):
    """Compare common-space separation and exact-count assignments."""
    import matplotlib.pyplot as plt

    counts = profiles.assign(
        pure_two_guests=profiles["two_guest_count"].where(profiles["two_guest_count"].eq(profiles["count"]), 0),
    ).groupby(["model", "n_components"], as_index=False).agg(
        max_one_night_share=("one_night_percentage", "max"),
        pure_two_guests=("pure_two_guests", "sum"),
    )
    panels = (
        (results, "silhouette_common_3d", "Silhouette | Common 3D space"),
        (results, "davies_bouldin_common_3d", "Davies–Bouldin | Common 3D space"),
        (counts, "max_one_night_share", "Largest one-night share in a cluster (%)"),
        (counts, "pure_two_guests", "Bookings in all-two-guest clusters"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
    for ax, (table, column, title) in zip(axes.flat, panels):
        for model, group in table.groupby("model"):
            label = {"A": "A · Three standardized features", "B": "B · Two retained PCs"}[model]
            ax.plot(group["n_components"], group[column], marker="o", label=label)
        ax.set(title=title, xticks=sorted(table["n_components"].unique()))
        if column in ("max_one_night_share", "pure_two_guests"):
            ax.set_ylim(0, max(1, table[column].max()) * 1.09)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Number of components (K)")
    fig.suptitle("PCA comparison | Shared geometry and exact counts", fontweight="bold")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_gmm_screening_results(screening, shortlist, output_dir: Path):
    """Show the search trade-offs and compare scored finalists with the references."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for subset, group in screening.loc[screening["eligible"]].groupby("subset"):
        ax.scatter(group["concentration_risk"], group["geometry_rank"], alpha=0.55, s=27, label=subset)
    picks = shortlist.loc[shortlist["shortlist_role"].ne("reference")]
    ax.scatter(picks["concentration_risk"], picks["geometry_rank"], s=105, marker="o",
               facecolors="none", edgecolors="black", linewidths=1.5, label="Shortlist")
    ax.set(title="GMM screening | Separation and concentration trade-off",
           xlabel="Largest flagged booking share across diagnostic groups (%)",
           ylabel="Mean percentile rank across four shared-space geometry metrics")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", ncols=2, fontsize=8)
    fig.savefig(output_dir / "screening_tradeoffs.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    rows = shortlist.iloc[::-1]
    labels = [f"{r.fit_id}  |  {r.reference_name or r.subset}" for r in rows.itertuples()]
    colors = ["#636E78" if role == "reference" else "#087F8C" for role in rows["shortlist_role"]]
    for ax, (column, title) in zip(axes.flat, (
        ("numeric_silhouette", "Numeric silhouette"),
        ("mixed_silhouette", "Mixed-feature silhouette"),
        ("numeric_davies_bouldin", "Numeric Davies–Bouldin"),
        ("mixed_davies_bouldin", "Mixed-feature Davies–Bouldin"),
    )):
        bars = ax.barh(labels, rows[column], color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(title)
        ax.margins(x=0.16)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Full validation | Shortlisted fits and preliminary references", fontweight="bold")
    fig.savefig(output_dir / "full_validation.png", dpi=160)
    plt.close(fig)


def plot_final_gmm_results(tables, validation, display_labels, output_dir: Path):
    """Compare final metrics, seed agreement, and assignments against the raw baseline."""
    import matplotlib.pyplot as plt

    finalists = tables["finalists"]
    shown = finalists.loc[finalists["recommendation_rank"].notna()]
    comparison = pd.concat([tables["baseline"], shown], ignore_index=True)
    labels = [
        "Original baseline" if row.pipeline_id == "BASELINE"
        else f"{row.pipeline_id} · K={row.n_components}, {row.covariance_type}"
        for row in comparison.itertuples()
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, (column, title) in zip(axes.flat, (
        ("numeric_silhouette", "Numeric silhouette"), ("mixed_silhouette", "Mixed silhouette"),
        ("numeric_davies_bouldin", "Numeric Davies–Bouldin"),
        ("mixed_davies_bouldin", "Mixed Davies–Bouldin"),
    )):
        bars = ax.barh(labels, comparison[column], color=["#697580", *["#087F8C"] * len(shown)])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.margins(x=0.16)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Full validation | Three recommendations and the original baseline", fontweight="bold")
    fig.savefig(output_dir / "validation_comparison.png", dpi=160)
    plt.close(fig)

    stability = tables["stability_runs"]
    ari = tables["stability_pairs"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    order = list(finalists["pipeline_id"])
    for ax, (data, metric, title) in zip(axes, (
        (ari, "ari", "Pairwise adjusted Rand index"),
        (stability, "numeric_silhouette", "Numeric silhouette by seed"),
        (stability, "mixed_davies_bouldin", "Mixed Davies–Bouldin by seed"),
    )):
        for index, pipeline in enumerate(order):
            values = data.loc[data["pipeline_id"].eq(pipeline), metric]
            ax.scatter(values, [index] * len(values), color="#17628D", alpha=0.55)
            ax.scatter(values.mean(), index, marker="D", color="#A34B22", s=35)
        ax.set(yticks=range(len(order)), yticklabels=order, title=title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Five-seed stability | Diamonds mark means", fontweight="bold")
    fig.savefig(output_dir / "stability.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
    palette = plt.get_cmap("tab10")
    for ax, name, (_, assignments) in zip(axes.flat, labels, display_labels):
        for cluster in sorted(set(assignments)):
            points = validation.loc[assignments == cluster]
            ax.scatter(points["LeadTime"], points["TotalNights"], alpha=0.23, s=8,
                       color=palette(cluster), linewidth=0, label=str(cluster))
        ax.set(title=name, xlabel="Lead time (days)", ylabel="Stay length (nights)")
        ax.set_yscale("symlog", linthresh=5)
        ticks = [0, 1, 2, 3, 5, 10, 20, 40]
        ax.set_yticks(ticks, [str(value) for value in ticks])
        ax.legend(title="Cluster ID", loc="upper right", ncols=3, fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Validation cluster assignments in original booking units", fontweight="bold")
    fig.savefig(output_dir / "cluster_assignments.png", dpi=160)
    plt.close(fig)


def plot_gmm_tradeoffs(tables, validation, assignments, output_dir: Path):
    """Plot the Pareto trade-off, covariance rank sensitivity and category recommendations."""
    import matplotlib.pyplot as plt

    screened = tables["screening"].loc[lambda rows: rows["eligible"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, column in zip(axes, ("numeric_silhouette", "mixed_silhouette")):
        ax.scatter(screened["largest_cluster_percentage"], screened[column], s=12, color="#8395A7", alpha=0.4)
        frontier = screened.loc[screened["pareto"]]
        ax.scatter(frontier["largest_cluster_percentage"], frontier[column], s=24,
                   facecolors="none", edgecolors="#087F8C", label="Pareto fit")
        ax.axvline(75, linestyle="--", color="#52636E", linewidth=0.8, label="Broader segmentation target")
        ax.set(xlabel="Largest validation group (%)", ylabel=column.replace("_", " ").capitalize())
        ax.grid(alpha=0.18)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Step 11 screen | Separation versus largest cluster", fontweight="bold")
    fig.savefig(output_dir / "pareto_tradeoffs.png", dpi=160)
    plt.close(fig)

    audit = tables["conditioning_summary"].set_index("covariance_type")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    audit[["top_20_with", "top_20_without"]].rename(columns={
        "top_20_with": "With conditioning", "top_20_without": "Without conditioning",
    }).plot.bar(ax=axes[0], color=["#087F8C", "#A34B22"], rot=0)
    axes[0].set(ylabel="Fits in top 20", xlabel="", title="Step 10 ranking replay")
    audit["mean_positions_gained"].plot.bar(ax=axes[1], color="#17628D", rot=0)
    axes[1].axhline(0, color="#687982", linewidth=1)
    axes[1].set(ylabel="Mean rank positions gained", xlabel="", title="Effect of the conditioning term")
    fig.savefig(output_dir / "conditioning_audit.png", dpi=160)
    plt.close(fig)

    reference = tables["reference"].assign(recommendation="Earlier P02")
    choices = pd.concat([reference, tables["recommendations"]], ignore_index=True)
    labels = [f"{row.recommendation.capitalize()} · {row.pipeline_id}" for row in choices.itertuples()]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, (column, title) in zip(axes.flat, (
        ("numeric_silhouette", "Numeric silhouette"), ("mixed_davies_bouldin", "Mixed Davies–Bouldin"),
        ("largest_cluster_percentage", "Largest cluster (%)"), ("smallest_cluster_percentage", "Smallest cluster (%)"),
    )):
        bars = ax.barh(labels, choices[column], color=["#687982", *["#087F8C"] * (len(choices) - 1)])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.margins(x=0.18)
    fig.suptitle("Full validation | Earlier P02 and seed-42 recommendations", fontweight="bold")
    fig.savefig(output_dir / "recommendations.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.7), layout="constrained", sharex=True, sharey=True)
    colors = plt.get_cmap("tab10")
    for ax, row in zip(axes.flat, choices.itertuples()):
        labels = assignments[row.fit_id]
        for cluster in sorted(set(labels)):
            data = validation.loc[labels == cluster]
            ax.scatter(data["LeadTime"], data["TotalNights"], s=7, alpha=0.23, color=colors(cluster), linewidths=0)
        ax.set(title=f"{row.recommendation.capitalize()} · {row.pipeline_id}",
               xlabel="Lead time (days)", ylabel="Stay length (nights)", yscale="symlog")
        ax.grid(alpha=0.2)
    fig.suptitle("Cluster assignments in original booking units", fontweight="bold")
    fig.savefig(output_dir / "assignments.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
