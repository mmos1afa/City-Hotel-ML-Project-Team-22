"""Describe the original booking data inside each cluster."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats.contingency import association

from clustering.evaluation import summarize_cluster_sizes
from clustering.preprocessing import GMM_DATA_PATH
from clustering.features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    GMM_CATEGORICAL_CANDIDATES,
    GMM_NUMERIC_CANDIDATES,
    GMM_PARTY_COLUMNS,
    GMM_SEARCH_CATEGORIES,
    GMM_SEARCH_FLAGS,
    GMM_SUBSET_INPUTS,
    GMM_SUBSET_PROFILE_CATEGORIES,
    NUMERIC_FEATURES,
)


def attach_cluster_labels(df: pd.DataFrame, labels: Any) -> pd.DataFrame:
    """Add one cluster label to each original, unscaled booking row."""
    if len(df) != len(labels):
        raise ValueError("The number of labels must match the number of booking rows.")

    # Copy the readable original data so profiling never changes the input DataFrame.
    labeled_df = df.copy()

    # list(labels) assigns labels by row position: first label to first booking, etc.
    labeled_df["cluster"] = list(labels)
    return labeled_df


def build_cluster_profiles(labeled_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return readable size, numeric, and category summaries for each cluster."""
    if "cluster" not in labeled_df.columns:
        raise ValueError("Add cluster labels before building profiles.")

    # Count bookings in each cluster and calculate each cluster's dataset share.
    cluster_sizes = labeled_df.groupby("cluster").size().rename("count").reset_index()
    cluster_sizes["percentage"] = cluster_sizes["count"] / len(labeled_df) * 100

    # Show median booking values. Medians are less affected by unusually large values.
    numeric_medians = (
        labeled_df.groupby("cluster")[NUMERIC_FEATURES].median().reset_index()
    )

    # IsRepeatedGuest is 0 or 1, so its mean becomes the percentage of repeated guests.
    repeated_guest_percentage = (
        labeled_df.groupby("cluster")[BINARY_FEATURES].mean().mul(100).reset_index()
    )

    profiles = {
        "cluster_sizes": cluster_sizes,
        "numeric_medians": numeric_medians,
        "repeated_guest_percentage": repeated_guest_percentage,
    }

    # For every category, show the percentage of each cluster using each value.
    for column in CATEGORICAL_FEATURES:
        category_percentages = (
            labeled_df.groupby("cluster")[column]
            .value_counts(normalize=True)
            .mul(100)
            .rename("percentage")
            .reset_index()
        )
        profiles[f"{column}_percentages"] = category_percentages

    return profiles


def describe_cluster_differences(profiles: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Return short evidence statements for each cluster; names stay human-chosen."""
    sizes = profiles["cluster_sizes"].set_index("cluster")
    medians = profiles["numeric_medians"].set_index("cluster")
    descriptions = {}

    for cluster in sizes.index:
        row = medians.loc[cluster]
        total_nights = row["StaysInWeekendNights"] + row["StaysInWeekNights"]

        # This reports facts only. Give the cluster a business name after reviewing all profiles.
        descriptions[str(cluster)] = (
            f"Cluster {cluster}: {int(sizes.loc[cluster, 'count'])} bookings "
            f"({sizes.loc[cluster, 'percentage']:.2f}%). "
            f"Median lead time: {row['LeadTime']:.1f} days; "
            f"median stay: {total_nights:.1f} nights; "
            f"median adults: {row['Adults']:.1f}; "
            f"median children: {row['Children']:.1f}."
        )

    return descriptions


def describe_clusters(
    validation_features: pd.DataFrame, labels: Any, n_components: int | None = None
) -> pd.DataFrame:
    """Show counts and medians, with empty components included when requested."""
    labeled = attach_cluster_labels(validation_features, labels)
    medians = labeled.groupby("cluster").median()
    sizes = summarize_cluster_sizes(labels).set_index("cluster")
    if n_components is not None:
        sizes = sizes.reindex(range(n_components), fill_value=0)
    return sizes.join(medians).reset_index()


def describe_training_features(training, scaler):
    """Report training distributions and the scaler's fitted parameters."""
    summary = training.agg(["min", "max", "mean", "median", "std", "skew"]).T
    summary["scaler_mean"] = scaler.mean_
    summary["scaler_scale"] = scaler.scale_
    return summary.rename_axis("feature").reset_index()


def check_statistics(df):
    print("\n===== GMM FEATURE STATISTICS =====")
    statistics = df.describe()
    print(statistics.round(2))

    # IQR is the width of the middle 50% of values.
    iqr = statistics.loc["75%"] - statistics.loc["25%"]
    print("\nIQR (75% minus 25%):")
    print(iqr.round(2))


def check_correlation(df):
    print("\n===== SPEARMAN CORRELATION =====")
    correlation = df["LeadTime"].corr(df["TotalNights"], method="spearman")
    print(f"LeadTime and TotalNights: {correlation:.3f}")


def describe_gmm_components(validation, labels, model, representation, means, spreads):
    """Join validation profiles with learned parameters in original units."""
    profile = describe_clusters(validation, labels, model.n_components)
    profile.insert(0, "representation", representation)
    profile.insert(1, "n_components", model.n_components)
    return profile.rename(columns={
        "LeadTime": "validation_median_lead_time",
        "TotalNights": "validation_median_total_nights",
    }).assign(
        mean_lead_time=means[:, 0],
        mean_total_nights=means[:, 1],
        fitted_sd_lead_time=spreads[:, 0],
        fitted_sd_total_nights=spreads[:, 1],
        mixture_weight=model.weights_,
    )


def describe_regularized_components(validation, labels, model, means, spreads, eigenvalues):
    """Add one-night assignment counts and covariance diagnostics to the profiles."""
    profile = describe_gmm_components(validation, labels, model, "standardized", means, spreads)
    one_night_counts = (
        validation["TotalNights"].eq(1)
        .groupby(labels).sum()
        .reindex(profile["cluster"], fill_value=0)
        .to_numpy()
    )
    return profile.assign(
        reg_covar=model.reg_covar,
        min_covariance_eigenvalue_standardized=eigenvalues,
        one_night_count=one_night_counts,
        one_night_percentage=100 * one_night_counts / profile["count"].where(profile["count"] > 0),
    )


def describe_feature_candidates(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report missingness, full frequencies, and numerical distribution diagnostics."""
    summaries = []
    frequencies = []
    for name, values in features.items():
        observed = values.dropna()
        counts = observed.value_counts().rename("count")
        table = counts.rename_axis("value").reset_index().assign(feature=name)
        table["percentage"] = 100 * table["count"] / len(observed)
        frequencies.append(table[["feature", "value", "count", "percentage"]])

        kind = "nominal"
        if name in GMM_NUMERIC_CANDIDATES:
            kind = "binary" if name == "IsRepeatedGuest" else "discrete count"
        row = {
            "feature": name,
            "type": kind,
            "missing_count": int(values.isna().sum()),
            "unique_nonmissing": len(counts),
        }
        if name in GMM_NUMERIC_CANDIDATES:
            lower_quartile, upper_quartile = observed.quantile([0.25, 0.75])
            iqr = upper_quartile - lower_quartile
            low, high = lower_quartile - 1.5 * iqr, upper_quartile + 1.5 * iqr
            row.update(
                minimum=observed.min(),
                maximum=observed.max(),
                median=observed.median(),
                skewness=observed.skew(),
                zero_percentage=100 * observed.eq(0).mean(),
                p95=observed.quantile(0.95),
                p99=observed.quantile(0.99),
                iqr=iqr,
            )
            if kind == "discrete count" and iqr > 0:
                row.update(
                    lower_fence=low,
                    upper_fence=high,
                    below_fence_count=int(observed.lt(low).sum()),
                    above_fence_count=int(observed.gt(high).sum()),
                )
        summaries.append(row)

    return pd.DataFrame(summaries), pd.concat(frequencies, ignore_index=True)


def describe_party_composition(features: pd.DataFrame) -> pd.DataFrame:
    """Show which adult, child, and baby counts produce each total party size."""
    columns = ["TotalGuests", *GMM_PARTY_COLUMNS]
    counts = features.groupby(columns).size().rename("count").reset_index()
    counts["percentage_within_total"] = 100 * counts["count"] / counts.groupby("TotalGuests")["count"].transform("sum")
    return counts.sort_values(["TotalGuests", "count"], ascending=[True, False])


def describe_categorical_associations(features: pd.DataFrame) -> pd.DataFrame:
    """Measure how strongly observed pairs of nominal categories overlap."""
    rows = []
    for first, second in combinations(GMM_CATEGORICAL_CANDIDATES, 2):
        counts = pd.crosstab(features[first], features[second])
        cramer_v = association(counts.to_numpy(), method="cramer") if min(counts.shape) > 1 else float("nan")
        rows.append({"first": first, "second": second, "cramers_v": cramer_v, "bookings": counts.to_numpy().sum()})
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False)


def describe_gmm_subset_components(validation, labels, model, subset, means, spreads, eigenvalues):
    """Describe validation bookings and fitted Gaussian parameters separately."""
    core = validation[list(GMM_SUBSET_INPUTS["A"])]
    profile = describe_regularized_components(core, labels, model, means, spreads, eigenvalues)
    profile.insert(0, "subset", subset)
    grouped = attach_cluster_labels(validation, labels).groupby("cluster")
    numeric_columns = [*GMM_SUBSET_INPUTS["B"], *GMM_PARTY_COLUMNS]
    for name in numeric_columns:
        profile[f"validation_mean_{name}"] = grouped[name].mean().reindex(profile["cluster"]).to_numpy()
        if name not in GMM_SUBSET_INPUTS["A"]:
            profile[f"validation_median_{name}"] = grouped[name].median().reindex(profile["cluster"]).to_numpy()
    for name in ("HasMinor", "IsRepeatedGuest"):
        profile[f"validation_percentage_{name}"] = 100 * grouped[name].mean().reindex(profile["cluster"]).to_numpy(dtype=float, na_value=float("nan"))
    two_guest = validation["TotalGuests"].eq(2).groupby(labels).sum()
    profile["two_guest_count"] = two_guest.reindex(profile["cluster"], fill_value=0).to_numpy()
    profile["two_guest_percentage"] = 100 * profile["two_guest_count"] / profile["count"].where(profile["count"] > 0)
    if subset == "B":
        profile["mean_total_guests"] = means[:, 2]
        profile["fitted_sd_total_guests"] = spreads[:, 2]

    categorical = []
    for name in GMM_SUBSET_PROFILE_CATEGORIES:
        counts = pd.crosstab(labels, validation[name]).reindex(profile["cluster"], fill_value=0)
        counts = counts.rename_axis(index="cluster", columns="value")
        long_counts = counts.reset_index().melt(id_vars="cluster", value_name="count")
        observed = long_counts.groupby("cluster")["count"].transform("sum")
        categorical.append(long_counts.assign(
            subset=subset,
            n_components=model.n_components,
            feature=name,
            percentage=100 * long_counts["count"] / observed.where(observed > 0),
        ))
    return profile, pd.concat(categorical, ignore_index=True)


def describe_gmm_log_distributions(original: pd.DataFrame, logged: pd.DataFrame) -> pd.DataFrame:
    """Compare training skewness and upper tails before standardization."""
    rows = []
    for representation, features in (("original", original), ("after-log1p", logged)):
        for name, values in features.items():
            rows.append({
                "feature": name,
                "representation": representation,
                "skewness": values.skew(),
                "minimum": values.min(),
                "median": values.median(),
                "p95": values.quantile(0.95),
                "p99": values.quantile(0.99),
                "maximum": values.max(),
            })
    return pd.DataFrame(rows)


def describe_gmm_transformation_concentration(profiles: pd.DataFrame, training_guest_scale: float):
    """Count pure groups and guest spreads within one percent of the variance floor."""
    floor = training_guest_scale * np.sqrt(profiles["reg_covar"])
    flags = profiles.assign(
        bookings_in_pure_one_night_clusters=profiles["count"].where(
            profiles["count"].gt(0) & profiles["one_night_count"].eq(profiles["count"]), 0
        ),
        bookings_in_pure_two_guest_clusters=profiles["count"].where(
            profiles["count"].gt(0) & profiles["two_guest_count"].eq(profiles["count"]), 0
        ),
        guest_sd_near_floor=profiles["fitted_sd_total_guests"].le(1.01 * floor),
    )
    summary = flags.groupby(["subset", "transformation", "n_components"], sort=False).agg(
        bookings_in_pure_one_night_clusters=("bookings_in_pure_one_night_clusters", "sum"),
        bookings_in_pure_two_guest_clusters=("bookings_in_pure_two_guest_clusters", "sum"),
        components_with_guest_sd_near_floor=("guest_sd_near_floor", "sum"),
        minimum_fitted_nights_sd=("fitted_sd_total_nights", "min"),
        minimum_fitted_guest_sd=("fitted_sd_total_guests", "min"),
    ).reset_index()
    return summary


def describe_dominant_booking_counts(validation: pd.DataFrame, labels, n_components: int):
    """Report the most common guest and night counts and their within-cluster shares."""
    clusters = pd.RangeIndex(n_components, name="cluster")
    result = pd.DataFrame(index=clusters)
    for feature, label in (("TotalNights", "nights"), ("TotalGuests", "guests")):
        counts = pd.crosstab(labels, validation[feature]).reindex(clusters, fill_value=0)
        total = counts.sum(axis=1).where(lambda values: values > 0)
        result[f"dominant_{label}_value"] = counts.idxmax(axis=1).where(total.notna())
        result[f"dominant_{label}_percentage"] = 100 * counts.max(axis=1) / total
    return result.reset_index()


def describe_pca_directions(pca, features) -> pd.DataFrame:
    """List variance explained and the original-feature coefficients for each axis."""
    directions = pd.DataFrame(pca.components_, columns=features)
    return directions.assign(
        component=[f"PC{number}" for number in range(1, len(directions) + 1)],
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        cumulative_explained_variance_ratio=np.cumsum(pca.explained_variance_ratio_),
    )[["component", "explained_variance", "explained_variance_ratio",
        "cumulative_explained_variance_ratio", *features]]


def profile_gmm_search_fit(validation, labels, n_components):
    """Profile original bookings and flag concentrated clusters with practical support."""
    profile = describe_clusters(
        validation[["LeadTime", "TotalNights", "TotalGuests"]], labels, n_components
    ).set_index("cluster")
    flags = {"exact_count": [], "categorical": [], "binary": []}
    supported = profile["percentage"].ge(0.5)
    blocks = (
        ("exact_count", ("TotalNights", "TotalGuests")),
        ("categorical", GMM_SEARCH_CATEGORIES),
        ("binary", GMM_SEARCH_FLAGS),
    )
    for group, fields in blocks:
        for name in fields:
            values = validation[name]
            counts = pd.crosstab(labels, values).reindex(profile.index, fill_value=0)
            dominant = counts.idxmax(axis=1).where(profile["count"].gt(0))
            share = counts.max(axis=1).div(profile["count"].where(profile["count"].gt(0)))
            uplift = share - dominant.map(values.value_counts(normalize=True))
            profile[f"{name}_dominant"] = dominant
            profile[f"{name}_dominant_percentage"] = share * 100
            profile[f"{name}_dominant_lift_pp"] = uplift * 100
            flags[group].append(supported & share.ge(0.95) & uplift.ge(0.15))
            if group == "binary":
                profile[f"{name}_positive_percentage"] = 100 * values.groupby(labels).mean()
    profile["one_night_percentage"] = 100 * validation["TotalNights"].eq(1).groupby(labels).mean()
    profile["two_guest_percentage"] = 100 * validation["TotalGuests"].eq(2).groupby(labels).mean()
    summary = {}
    for group, indicators in flags.items():
        concentrated = pd.concat(indicators, axis=1).any(axis=1)
        profile[f"{group}_concentration_flag"] = concentrated
        summary[f"validation_share_in_{group}_concentrated_clusters"] = profile.loc[concentrated, "percentage"].sum()
    summary["smallest_cluster_percentage"] = profile["percentage"].min()
    return profile.reset_index(), summary


def build_full_gmm_report(
    data_path=GMM_DATA_PATH, *, sample_size=6000, graph_path=None, pca_graph_path=None,
    focus_graph_path=None, graph_2d_path=None, membership_path=None,
    show_plot=False, show_2d=False, show_membership=False,
):
    """Describe the full-data fit and observed outcomes without fitting on cancellations."""
    from sklearn.metrics import davies_bouldin_score, silhouette_samples
    from sklearn.tree import export_text

    from clustering.models.gmm import fit_tuned_gmm
    from clustering.preprocessing import gmm_search_spaces
    from clustering.tuning import TUNED_GMM_PREPROCESSING

    fit = fit_tuned_gmm(data_path, include_all_arrivals=True)
    bookings = fit['bookings']
    outcome = pd.read_csv(data_path, usecols=['IsCanceled']).IsCanceled
    bookings['IsCanceled'] = outcome.loc[bookings._source_index].to_numpy()
    labels = bookings.cluster.to_numpy()
    profiles, _ = profile_gmm_search_fit(bookings, labels, len(fit['names']))
    draw = np.sort(np.random.default_rng(42).choice(len(bookings), min(sample_size,len(bookings)), replace=False))
    sample = bookings.iloc[draw]
    _, reference = gmm_search_spaces(bookings, sample)
    values = silhouette_samples(reference, sample.cluster)
    sample_metrics = sample.assign(silhouette=values, negative=values<0).groupby('cluster').agg(
        silhouette_sample_bookings=('silhouette','size'), sample_mixed_silhouette=('silhouette','mean'),
        sample_negative_silhouettes=('negative','sum'),
    )
    cutoff = float(np.percentile(bookings.log_likelihood,5))
    summary = bookings.assign(low_training_fit=bookings.log_likelihood.lt(cutoff)).groupby('cluster').agg(
        canceled_bookings=('IsCanceled','sum'), historical_cancellation_percentage=('IsCanceled','mean'),
        borderline_bookings=('borderline','sum'), low_training_fit_bookings=('low_training_fit','sum'),
    )
    summary.historical_cancellation_percentage *= 100
    profiles = profiles.join(summary,on='cluster').join(sample_metrics,on='cluster')
    profiles.insert(1,'profile',profiles.cluster.map(fit['names']))
    channels = bookings.groupby(['cluster','profile','MarketSegment'],dropna=False).IsCanceled.agg(
        bookings='size', canceled_bookings='sum', historical_cancellation_rate='mean',
    ).reset_index()
    channels['historical_cancellation_rate'] *= 100
    channels = channels.rename(columns={'historical_cancellation_rate':'historical_cancellation_percentage'})
    metrics = fit['metrics'] | {
        'silhouette_scope':'training sample', 'silhouette_sample_bookings':len(sample),
        'sample_mixed_silhouette':values.mean(), 'sample_negative_silhouettes':(values<0).sum(),
        'sample_mixed_davies_bouldin':davies_bouldin_score(reference,sample.cluster),
        'borderline_bookings':int(bookings.borderline.sum()), 'training_p05_likelihood':cutoff,
    }
    tree = fit['tree']
    rules = export_text(tree,feature_names=list(tree.feature_names_in_),max_depth=tree.get_depth())
    if graph_path is not None:
        from clustering.visualization import plot_full_gmm_assignments

        plot_full_gmm_assignments(
            sample, graph_path, training_bookings=len(bookings),
            show=show_plot and pca_graph_path is None,
        )
    if focus_graph_path is not None:
        from clustering.visualization import plot_far_ahead_and_long_stay

        plot_far_ahead_and_long_stay(sample, profiles, focus_graph_path)
    if pca_graph_path is not None or graph_2d_path is not None:
        from clustering.visualization import plot_full_gmm_pca

        weighted_features = fit['weighted_features']
        guest_column = GMM_SUBSET_INPUTS["B"].index("TotalGuests")
        guest_scale = bookings["TotalGuests"].std(ddof=0)
        guest_weight = TUNED_GMM_PREPROCESSING["numeric_weights"][guest_column]
        display_jitter = (guest_column, 0.49 * guest_weight / guest_scale) if guest_scale > 0 else None
    if pca_graph_path is not None:
        all_inputs_path = pca_graph_path.with_name(f"{pca_graph_path.stem}_all_inputs{pca_graph_path.suffix}")
        plot_full_gmm_pca(weighted_features, bookings, draw, all_inputs_path)
        plot_full_gmm_pca(
            weighted_features, bookings, draw, pca_graph_path,
            guest_display_jitter=display_jitter, show=show_plot,
        )
    if graph_2d_path is not None:
        from clustering.visualization import plot_full_gmm_2d

        banded_path = graph_2d_path.with_name(f"{graph_2d_path.stem}_booking_bands{graph_2d_path.suffix}")
        plot_full_gmm_2d(sample, banded_path)
        plot_full_gmm_pca(
            weighted_features, bookings, draw, graph_2d_path, components=(0, 2),
            guest_display_jitter=display_jitter, explain_axes=True, show=show_2d,
        )
    if membership_path is not None:
        from clustering.visualization import plot_gmm_membership_map

        plot_gmm_membership_map(
            sample, fit['memberships'][draw], fit['names'], membership_path, show=show_membership,
        )
    return {
        'fit_metrics':pd.DataFrame([metrics]),
        'cluster_profiles': profiles,
        'market_channel_profiles':channels,
    }, rules
