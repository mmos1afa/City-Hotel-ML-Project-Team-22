"""Run K-Means, Gaussian mixture or weekly Agglomerative clustering."""

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from clustering.evaluation import (
    compare_models,
    compute_cluster_metrics,
    summarize_cluster_sizes,
)
from clustering.features import (
    GMM_NUMERIC_CANDIDATES,
    select_clustering_features,
    select_gmm_features,
)
from clustering.models import BASELINE_KMEANS_CONFIG, GMM_BASELINE_CONFIG, fit_gmm, fit_kmeans
from clustering.preprocessing import (
    GMM_DATA_PATH,
    PROJECT_ROOT,
    fit_feature_scaler,
    fit_transform_features,
    load_experiment_features,
    load_training_feature_candidates,
    log1p_gmm_features,
)
from clustering.evaluation.profiles import (
    attach_cluster_labels,
    build_cluster_profiles,
    check_correlation,
    check_statistics,
    describe_categorical_associations,
    describe_cluster_differences,
    describe_clusters,
    describe_feature_candidates,
    describe_gmm_log_distributions,
    describe_gmm_transformation_concentration,
    describe_party_composition,
)
from clustering.experiment_search import (
    GMM_BOOKING_SEGMENTS_CONFIG,
    GMM_FINAL_BOOKING_SEGMENTS_CONFIG,
    GMM_S2_103_CONFIG,
    GMM_S2_103_PREPROCESSING,
    GMM_SELECTED_CONFIG,
    run_coarse_to_fine_gmm,
    run_component_search,
    run_feature_subset_experiment,
    run_feature_transformation_experiment,
    run_final_gmm_optimization,
    run_gmm_tradeoff_experiment,
    run_gmm_tuned_evaluation,
    run_gmm_booking_segments,
    run_gmm_selected_evaluation,
    run_gmm_selected,
    run_pca_experiment,
    run_regularization_experiment,
    run_standardization_experiment,
    run_validation_baseline,
)
from clustering.visualization import (
    plot_feature_candidate_correlations,
    plot_feature_candidate_distributions,
    plot_final_gmm_results,
    plot_gmm_inputs,
    plot_gmm_log_distributions,
    plot_gmm_pca_metrics,
    plot_gmm_screening_results,
    plot_gmm_subset_assignments,
    plot_gmm_subset_metrics,
    plot_gmm_subset_profiles,
    plot_gmm_tradeoffs,
    plot_gmm_transformation_metrics,
    plot_pca_gmm_assignments,
    plot_pca_scree,
    plot_regularization_comparison,
    plot_standardization_comparison,
    plot_validation_clusters,
    save_metric_plots,
)


DATA_PATH = Path("data/cleaned/H2_cleaned3.csv")
SELECTED_K = 8
GMM_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clustering"


def run_gmm_baseline(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run the earlier scaled fit for callers of the original Python API."""
    features = select_gmm_features(pd.read_csv(data_path))
    scaler = fit_feature_scaler(features)
    scaled = scaler.transform(features)
    model, labels, probabilities = fit_gmm(scaled, {})

    return {
        "preprocessor": scaler,
        "model": model,
        "labels": labels,
        "probabilities": probabilities,
        "metrics": {"bic": model.bic(scaled), "aic": model.aic(scaled)},
        "summary": describe_clusters(features, labels),
    }


def run_clustering_baseline(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Train and evaluate the baseline K-Means model on a cleaned CSV file."""
    # 1. Load the cleaned hotel bookings.
    df = pd.read_csv(data_path)

    # 2. Keep only the 11 features chosen for clustering.
    X_raw = select_clustering_features(df)

    # 3. Scale numeric columns and encode categorical columns.
    preprocessor, X_processed = fit_transform_features(X_raw)

    # 4. Use the selected K=8 configuration and train K-Means.
    config = {**BASELINE_KMEANS_CONFIG, "n_clusters": SELECTED_K}
    model, labels = fit_kmeans(X_processed, config)

    # 5. Measure cluster quality and count bookings in each cluster.
    metrics = compute_cluster_metrics(X_processed, labels, model)
    cluster_sizes = summarize_cluster_sizes(labels)

    # 6. Add labels to readable booking data and describe each cluster.
    labeled_df = attach_cluster_labels(df, labels)
    profiles = build_cluster_profiles(labeled_df)
    descriptions = describe_cluster_differences(profiles)

    return {
        "preprocessor": preprocessor,
        "model": model,
        "labels": labels,
        "metrics": metrics,
        "cluster_sizes": cluster_sizes,
        "profiles": profiles,
        "descriptions": descriptions,
    }


def run_clustering_comparison(
    data_path: Path = DATA_PATH,
    minimum_k: int = 7,
    maximum_k: int = 8,
) -> pd.DataFrame:
    """Train K-Means for every K in a range and return one comparison table."""
    # Load and preprocess once because every experiment uses the same bookings.
    df = pd.read_csv(data_path)
    X_raw = select_clustering_features(df)
    _, X_processed = fit_transform_features(X_raw)

    results = []
    for k in range(minimum_k, maximum_k + 1):
        # Copy the normal settings, changing only the number of requested clusters.
        config = {**BASELINE_KMEANS_CONFIG, "n_clusters": k}
        model, labels = fit_kmeans(X_processed, config)
        metrics = compute_cluster_metrics(X_processed, labels, model)
        sizes = summarize_cluster_sizes(labels)

        # Store one row of information for this K-Means experiment.
        results.append(
            {
                "model": f"K-Means K={k}",
                "K": k,
                **metrics,
                "smallest_cluster_percentage": float(sizes["percentage"].min()),
                "largest_cluster_percentage": float(sizes["percentage"].max()),
            }
        )

    # Turn all result dictionaries into one readable DataFrame.
    return compare_models(results)


def _save_experiment_tables(output_dir: Path, **tables: pd.DataFrame) -> None:
    """Write experiment tables as CSV files named for their contents."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)


def report_gmm_baseline(output_dir: Path) -> None:
    results = run_validation_baseline()
    model = results["model"]
    validation_features = results["validation_features"]
    print(f"Training bookings: {results['training_count']:,}")
    print(f"Validation bookings: {len(validation_features):,}")
    print(f"GMM configuration: {GMM_BASELINE_CONFIG}")
    print("\nValidation metrics")
    for name, value in results["metrics"].items():
        print(f"{name}: {value:.6f}")
    print("\nValidation cluster counts, shares, and feature medians")
    print(results["summary"].round(3).to_string(index=False))
    print("\nLearned parameters in feature order [LeadTime, TotalNights]")
    for cluster in range(model.n_components):
        print(f"Cluster {cluster}: weight={model.weights_[cluster]:.6f}")
        print(f"  Mean: {model.means_[cluster].round(6)}")
        print(f"  Covariance:\n{model.covariances_[cluster].round(6)}")
    print(f"\nEM iterations: {model.n_iter_}")
    print(f"Converged: {model.converged_}")
    plot_path = output_dir / "gmm_baseline_validation.png"
    plot_validation_clusters(validation_features, results["labels"], model, plot_path)
    print(f"Validation plot: {plot_path}")


def report_gmm_eda(output_dir: Path) -> None:
    training, _ = load_experiment_features(GMM_DATA_PATH)
    print(f"Training bookings: {len(training):,}")
    check_statistics(training)
    check_correlation(training)
    plot_gmm_inputs(training, output_dir)


def report_gmm_component_search(output_dir: Path) -> None:
    results = run_component_search()
    output_dir = output_dir / "gmm_component_search"
    _save_experiment_tables(output_dir, results=results)
    save_metric_plots(results, output_dir)
    print(results.round(6).to_string(index=False, na_rep="—"))
    print(f"Results and plots saved to {output_dir}")


def report_gmm_standardization(output_dir: Path) -> None:
    results, profiles, distributions = run_standardization_experiment()
    output_dir = output_dir / "gmm_standardization"
    _save_experiment_tables(
        output_dir, results=results, cluster_profiles=profiles, training_distributions=distributions
    )
    plot_standardization_comparison(results, output_dir / "comparison.png")
    print(distributions.round(6).to_string(index=False))
    print(results.round(6).to_string(index=False))
    print(f"Results saved to {output_dir}")


def report_gmm_regularization(output_dir: Path) -> None:
    results, profiles = run_regularization_experiment()
    output_dir = output_dir / "gmm_regularization"
    _save_experiment_tables(output_dir, results=results, cluster_profiles=profiles)
    plot_regularization_comparison(results, output_dir)
    print(f"Completed {len(results)} fits, {results['converged'].sum()} converged.")
    print(f"Results and plots saved to {output_dir}")


def report_gmm_feature_selection(output_dir: Path) -> None:
    features = load_training_feature_candidates()
    summary, frequencies = describe_feature_candidates(features)
    correlation = features[list(GMM_NUMERIC_CANDIDATES)].corr(method="spearman")
    output_dir = output_dir / "gmm_feature_selection"
    _save_experiment_tables(
        output_dir,
        feature_summary=summary,
        feature_frequencies=frequencies,
        party_composition=describe_party_composition(features),
        categorical_associations=describe_categorical_associations(features),
    )
    correlation.to_csv(output_dir / "spearman_correlation.csv", index_label="feature")
    plot_feature_candidate_distributions(features, frequencies, output_dir)
    plot_feature_candidate_correlations(correlation, output_dir / "numerical_correlation.png")
    print(f"Profiled {features.shape[1]} features on {len(features):,} training bookings.")
    print(f"Results and plots saved to {output_dir}")


def report_gmm_feature_subsets(output_dir: Path, *, deduplicate_training=False) -> None:
    results, profiles, categorical, validation, assignments = run_feature_subset_experiment(deduplicate_training=deduplicate_training)
    output_dir = output_dir / "gmm_feature_subsets"
    _save_experiment_tables(
        output_dir, results=results, cluster_profiles=profiles, categorical_profiles=categorical
    )
    plot_gmm_subset_assignments(validation, assignments, profiles, output_dir)
    plot_gmm_subset_metrics(results, output_dir)
    plot_gmm_subset_profiles(profiles, output_dir / "cluster_profiles.png")
    print(results.round(6).to_string(index=False))
    print(f"Results and plots saved to {output_dir}")


def report_gmm_feature_transformations(output_dir: Path) -> None:
    results, profiles, categories, training = run_feature_transformation_experiment(
        baseline_artifacts=GMM_OUTPUT_DIR / "gmm_feature_subsets"
    )
    output_dir = output_dir / "gmm_feature_transformations"
    logged = log1p_gmm_features(training, ("LeadTime", "TotalNights"))
    distributions = describe_gmm_log_distributions(training, logged)
    concentration = describe_gmm_transformation_concentration(
        profiles, training["TotalGuests"].std(ddof=0)
    )
    _save_experiment_tables(
        output_dir,
        results=results,
        cluster_profiles=profiles,
        categorical_profiles=categories,
        training_distributions=distributions,
        concentration=concentration,
    )
    plot_gmm_log_distributions(training, logged, output_dir / "training_histograms.png")
    plot_gmm_transformation_metrics(results, concentration, output_dir)
    print(distributions.round(5).to_string(index=False))
    print(f"Compared {len(results)} configurations, {results['converged'].sum()} converged.")
    print(f"Results and plots saved to {output_dir}")


def report_gmm_pca(output_dir: Path) -> None:
    results, profiles, categories, directions, coordinates, assignments = run_pca_experiment(
        baseline_results=GMM_OUTPUT_DIR / "gmm_feature_subsets" / "results.csv"
    )
    output_dir = output_dir / "gmm_pca"
    _save_experiment_tables(
        output_dir,
        results=results,
        cluster_profiles=profiles,
        categorical_profiles=categories,
        pca_components=directions,
    )
    plot_pca_scree(directions, output_dir / "scree.png")
    plot_pca_gmm_assignments(coordinates, assignments, directions, output_dir / "pca_assignments.png")
    plot_gmm_pca_metrics(results, profiles, output_dir / "comparison.png")
    print(directions.round(6).to_string(index=False))
    print(results.round(6).to_string(index=False))
    print(f"Results and plots saved to {output_dir}")


def report_gmm_coarse_to_fine(output_dir: Path, *, deduplicate_training=False) -> None:
    tables = run_coarse_to_fine_gmm(
        archive_root=GMM_OUTPUT_DIR, deduplicate_training=deduplicate_training,
    )
    output_dir = output_dir / "gmm_coarse_to_fine"
    _save_experiment_tables(output_dir, **tables)
    plot_gmm_screening_results(tables["screening"], tables["shortlist"], output_dir)
    print(tables["shortlist"][["fit_id", "shortlist_role", "numeric_silhouette", "mixed_silhouette"]].to_string(index=False))
    print(f"Results and plots saved to {output_dir}")


def report_final_gmm_optimization(output_dir: Path, *, deduplicate_training=False) -> None:
    tables, validation, display_labels = run_final_gmm_optimization(
        sample_path=GMM_OUTPUT_DIR / "gmm_coarse_to_fine" / "sample_positions.csv",
        deduplicate_training=deduplicate_training,
    )
    output_dir = output_dir / "gmm_final_optimization"
    _save_experiment_tables(output_dir, **tables)
    plot_final_gmm_results(tables, validation, display_labels, output_dir)
    columns = ["pipeline_id", "n_components", "covariance_type", "reg_covar", "ari_mean", "ari_min", "recommendation_rank"]
    print(tables["finalists"][columns].round(5).to_string(index=False))
    print(f"Results and plots saved to {output_dir}")


def report_gmm_tradeoff_experiment(output_dir: Path, *, deduplicate_training=False) -> None:
    tables, validation, assignments = run_gmm_tradeoff_experiment(
        archive_root=GMM_OUTPUT_DIR, deduplicate_training=deduplicate_training,
    )
    output_dir = output_dir / "gmm_tradeoffs"
    _save_experiment_tables(output_dir, **tables)
    plot_gmm_tradeoffs(tables, validation, assignments, output_dir)
    print(tables["recommendations"][["recommendation", "fit_id", "ari_mean",
                                     "largest_cluster_percentage", "category_target_met"]].to_string(index=False))
    print(f"Results and plots saved to {output_dir}")


def report_gmm_selected(output_dir: Path) -> None:
    results = run_gmm_selected()
    output_dir = output_dir / "gmm_selected"
    _save_experiment_tables(
        output_dir,
        results=pd.DataFrame([results["metrics"]]),
        cluster_profiles=results["cluster_profiles"],
    )
    print(f"Training bookings: {results['metrics']['training_bookings']:,}")
    print(f"Validation bookings: {results['metrics']['validation_bookings']:,}")
    print("\nValidation metrics")
    print(pd.DataFrame([results["metrics"]]).round(6).to_string(index=False))
    profile_columns = [
        "cluster", "count", "percentage", "LeadTime", "TotalNights",
        "TotalGuests", "IsRepeatedGuest_positive_percentage",
    ]
    print("\nValidation cluster counts, shares, and original-unit profiles")
    print(results["cluster_profiles"][profile_columns].round(3).to_string(index=False))
    print(f"Results saved to {output_dir}")


def report_gmm_selected_evaluation(output_dir: Path) -> None:
    results = run_gmm_selected_evaluation()
    output_dir = output_dir / "gmm_selected_evaluation"
    _save_experiment_tables(
        output_dir,
        cluster_comparison=results["cluster_comparison"],
        split_metrics=results["split_metrics"],
    )
    print(f"Training bookings: {results['training_bookings']:,} "
          f"({results['training_start_date']} to {results['training_end_date']})")
    print(f"Validation bookings: {results['validation_bookings']:,} "
          f"({results['validation_start_date']} to {results['validation_end_date']})")
    print(f"Later bookings: {results['later_bookings']:,} "
          f"({results['later_start_date']} to {results['later_end_date']})")
    print(f"P16 configuration: {GMM_SELECTED_CONFIG}")
    print("\nSplit metrics")
    print(results["split_metrics"].round(6).to_string(index=False))
    print("\nValidation-to-later cluster comparison")
    print(results["cluster_comparison"].round(3).to_string(index=False))
    print(f"Results saved to {output_dir}")


def report_gmm_tuned_evaluation(output_dir: Path) -> None:
    results = run_gmm_tuned_evaluation()
    output_dir = output_dir / "gmm_tuned_evaluation"
    _save_experiment_tables(
        output_dir,
        cluster_comparison=results["cluster_comparison"],
        split_metrics=results["split_metrics"],
        weak_fits_by_month_and_cluster=results["weak_fits_by_month_and_cluster"],
        weak_fit_profiles=results["weak_fit_profiles"],
    )
    print(results["split_metrics"].round(6).to_string(index=False))
    print(f"Results saved to {output_dir}")


def report_gmm_booking_segments(
    output_dir: Path,
    *,
    settings=GMM_BOOKING_SEGMENTS_CONFIG,
    output_name: str = "gmm_booking_segments",
    deduplicate_training=False,
    preprocessing=None,
) -> None:
    tables = run_gmm_booking_segments(
        settings=settings, deduplicate_training=deduplicate_training,
        **(preprocessing or {}),
    )
    output_dir = output_dir / output_name
    _save_experiment_tables(output_dir, **tables)
    metrics = ["split", "booking_count", "mixed_silhouette", "weak_fit_share_percentage"]
    print(tables["split_metrics"][metrics].round(4).to_string(index=False))
    print(f"Results saved to {output_dir}")


def report_full_gmm(output_dir: Path, *, show_plot=False, show_2d=False, show_membership=False) -> None:
    from clustering.evaluation.profiles import build_full_gmm_report

    output_dir = output_dir / "gmm_booking_segments_s2_103_full"
    graph_path = output_dir / "gmm_cluster_assignments.png"
    pca_graph_path = output_dir / "gmm_clusters_pca.png"
    focus_graph_path = output_dir / "gmm_far_ahead_vs_long_stay.png"
    graph_2d_path = output_dir / "gmm_all_clusters_2d.png"
    membership_path = output_dir / "gmm_membership_map.png"
    tables, tree_rules = build_full_gmm_report(
        graph_path=graph_path, pca_graph_path=pca_graph_path, focus_graph_path=focus_graph_path,
        graph_2d_path=graph_2d_path, show_plot=show_plot, show_2d=show_2d,
        membership_path=membership_path, show_membership=show_membership,
    )
    _save_experiment_tables(output_dir, **tables)
    (output_dir / "surrogate_tree_rules.txt").write_text(tree_rules, encoding="utf-8")
    metrics = tables["fit_metrics"].iloc[0]
    print(f"Gaussian Mixture Model (GMM) fitted to all {metrics.training_bookings:,} cleaned City Hotel bookings")
    print(
        f"Mixed silhouette on {metrics.silhouette_sample_bookings:,} sampled training bookings  "
        f"{metrics.sample_mixed_silhouette:.4f}"
    )
    print(f"Negative silhouettes in that sample  {metrics.sample_negative_silhouettes:,}")
    print(f"Borderline assignments on the full dataset  {metrics.borderline_bookings:,}")
    print(f"Tree agreement on held-out rows for the tree  {metrics.tree_holdout_agreement:.1%}")
    print("\nGroup profiles and observed cancellation rates")
    columns = ["profile", "count", "percentage", "LeadTime", "TotalNights", "TotalGuests",
               "historical_cancellation_percentage", "borderline_bookings",
               "low_training_fit_bookings"]
    print(tables["cluster_profiles"][columns].round(2).to_string(index=False))
    print("\nHistorical cancellation by booking channel")
    print(tables["market_channel_profiles"].drop(columns="cluster").round(2).to_string(index=False))
    print(f"Results saved to {output_dir}")
    print(f"PCA cluster graph saved to {pca_graph_path}")
    print(f"All-input PCA comparison saved to {pca_graph_path.with_stem(pca_graph_path.stem + '_all_inputs')}")
    print(f"Booking-detail graph saved to {graph_path}")
    print(f"Far-ahead vs. longer-stay graph saved to {focus_graph_path}")
    print(f"All-groups 2D graph saved to {graph_2d_path}")
    print(f"GMM membership map saved to {membership_path}")


def report_gmm_optuna(output_dir: Path, *, n_trials: int = 48, deduplicate_training=False) -> None:
    from clustering.optuna_tuning import run_gmm_optuna

    tables = run_gmm_optuna(n_trials=n_trials, deduplicate_training=deduplicate_training)
    output_dir = output_dir / "gmm_optuna"
    _save_experiment_tables(output_dir, **tables)
    winner = tables["finalists"].iloc[0]
    baseline = tables["finalists"].loc[tables["finalists"]["trial"].eq(0)].iloc[0]
    print("\nBest Optuna finalist")
    print(winner.drop(labels="eligible").to_string())
    print(f"Existing model development silhouette = {baseline['development_mixed_silhouette']:.6f}")
    columns = ["model", "split", "booking_count", "mixed_silhouette", "mixed_davies_bouldin"]
    print(tables["comparison"][columns].round(6).to_string(index=False))
    print(f"Results saved to {output_dir}")


GMM_EXPERIMENTS = {
    "baseline": report_gmm_baseline,
    "eda": report_gmm_eda,
    "components": report_gmm_component_search,
    "standardization": report_gmm_standardization,
    "regularization": report_gmm_regularization,
    "feature-selection": report_gmm_feature_selection,
    "feature-subsets": report_gmm_feature_subsets,
    "feature-transformations": report_gmm_feature_transformations,
    "pca": report_gmm_pca,
    "coarse-to-fine": report_gmm_coarse_to_fine,
    "final-optimization": report_final_gmm_optimization,
    "segmentation-tradeoffs": report_gmm_tradeoff_experiment,
    "selected": report_gmm_selected,
    "selected-evaluation": report_gmm_selected_evaluation,
    "tuned-evaluation": report_gmm_tuned_evaluation,
    "booking-segments": report_gmm_booking_segments,
    "booking-segments-final": report_full_gmm,
    "booking-segments-evaluation": partial(
        report_gmm_booking_segments,
        settings=GMM_S2_103_CONFIG,
        preprocessing=GMM_S2_103_PREPROCESSING,
        output_name="gmm_booking_segments_s2_103",
    ),
    "booking-segments-original": partial(
        report_gmm_booking_segments,
        settings=GMM_FINAL_BOOKING_SEGMENTS_CONFIG,
        output_name="gmm_booking_segments_final",
    ),
    "optuna": report_gmm_optuna,
}


def run_gmm_experiment(experiment: str = "booking-segments-final", output_dir: Path = GMM_OUTPUT_DIR) -> None:
    """Run a recorded GMM workflow and write its artifacts under output_dir."""
    GMM_EXPERIMENTS[experiment](output_dir)


def main() -> None:
    """Print metrics and booking profiles for the selected model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["kmeans", "gmm", "agglomerative", "baseline", "baseline-original"],
        default="kmeans",
    )
    parser.add_argument("--baseline-clusters", type=int, default=5,
                        help="Number of groups for the archived baseline-original comparison.")
    parser.add_argument("--gmm-experiment", choices=GMM_EXPERIMENTS, default="booking-segments-final")
    parser.add_argument("--gmm-output-dir", type=Path, default=GMM_OUTPUT_DIR)
    display = parser.add_mutually_exclusive_group()
    display.add_argument(
        "--show-gmm-plot", action="store_true",
        help="Display the tuned GMM PCA cluster graph in a Matplotlib window and save a copy.",
    )
    display.add_argument(
        "--show-gmm-2d", action="store_true",
        help="Display the final single-panel PC1 vs. PC3 scatter plot and save a copy.",
    )
    display.add_argument(
        "--show-gmm-membership", action="store_true",
        help="Display the final 2D map based on GMM membership scores and save a copy.",
    )
    parser.add_argument("--optuna-trials", type=int, default=48, help="Trial count for the Optuna GMM experiment")
    parser.add_argument(
        "--predict-booking", nargs="?", const="",
        help="Assign a group to one row. Format is days ahead, nights, guests, country.",
    )
    parser.add_argument(
        "--gmm-deduplicate-selected", action="store_true",
        help="Keep one training row per selected feature combination before scaling or encoding",
    )
    weekly = parser.add_mutually_exclusive_group()
    weekly.add_argument(
        "--predict-week", nargs="?", const="",
        help="Agglomerative live row as Monday,90-day count,60-day count,30-day count[,14-day count].",
    )
    weekly.add_argument("--replay-week", help="Replay a historical arrival Monday from the City Hotel CSV.")
    weekly.add_argument(
        "--ward-plot", nargs="?", type=Path,
        const=GMM_OUTPUT_DIR / "booking_pace_agglomerative" / "ward_clusters_pca.png",
        help="Save a 2D PCA scatter plot of historical Ward groups.",
    )
    parser.add_argument("--booking-target", type=int, help="Target completed bookings for the weekly pace check.")
    parser.add_argument("--ward-tree-rules", type=Path, help="Save the weekly explanation tree as readable text.")
    args = parser.parse_args()
    if args.model == "agglomerative":
        if (args.predict_booking is not None or args.gmm_deduplicate_selected
                or args.show_gmm_plot or args.show_gmm_2d or args.show_gmm_membership):
            parser.error("Use the weekly prediction or replay options with Agglomerative.")
        if args.ward_plot is not None:
            from clustering.visualization import plot_ward_booking_weeks

            plot_ward_booking_weeks(args.ward_plot)
            print(f"Ward PCA chart saved to {args.ward_plot}")
            return
        from clustering.models.ward import run_week_prediction

        try:
            run_week_prediction(
                row=args.predict_week, replay=args.replay_week,
                target=args.booking_target, rules_path=args.ward_tree_rules,
            )
        except ValueError as error:
            parser.error(str(error))
        return
    if any(option is not None for option in
           (args.predict_week, args.replay_week, args.booking_target, args.ward_tree_rules, args.ward_plot)):
        parser.error("Weekly prediction options require --model agglomerative.")
    if args.model == "baseline":
        from main import show_baselines

        if args.baseline_clusters != 5:
            parser.error("The four selected baselines use five groups. Use baseline-original for other counts.")
        show_baselines()
        return
    if args.model == "baseline-original":
        from clustering.evaluation.baselines import compare_booking_baselines

        artifact_dir = PROJECT_ROOT / "artifacts" / "clustering" / "shared_baseline"
        try:
            scores, profiles = compare_booking_baselines(
                clusters=args.baseline_clusters, artifact_dir=artifact_dir,
            )
        except ValueError as error:
            parser.error(str(error))
        output_dir = GMM_OUTPUT_DIR / "shared_baseline"
        _save_experiment_tables(output_dir, scores=scores, cluster_profiles=profiles)
        print("Shared booking baseline")
        print(scores.round(4).to_string(index=False))
        print("\nCluster sizes and medians in original units")
        print(profiles.round(2).to_string(index=False))
        print(f"Results saved to {output_dir}")
        print(f"Models and preprocessing saved to {artifact_dir}")
        return
    if args.show_gmm_plot or args.show_gmm_2d or args.show_gmm_membership:
        if (args.model != "gmm" or args.gmm_experiment != "booking-segments-final"
                or args.predict_booking is not None or args.gmm_deduplicate_selected):
            parser.error("The graph display options require the final GMM run, without prediction or deduplication options.")
        report_full_gmm(
            args.gmm_output_dir, show_plot=args.show_gmm_plot,
            show_2d=args.show_gmm_2d, show_membership=args.show_gmm_membership,
        )
        return
    if args.predict_booking is not None:
        if args.gmm_experiment != "booking-segments-final" or args.gmm_deduplicate_selected:
            parser.error("--predict-booking uses the tuned GMM models.")
        from clustering.models.gmm import explain_booking_prediction, parse_booking

        row = args.predict_booking
        if not row:
            print("Enter days booked ahead, nights, guests, and country code.")
            print("Example  210,3,2,DEU")
            try:
                row = input("Booking row > ")
            except EOFError:
                parser.error("Enter a booking row or pass it after --predict-booking.")
        try:
            result = explain_booking_prediction(parse_booking(row))
        except ValueError as error:
            parser.error(str(error))
        print(f"GMM group         {result['group']}")
        print(f"Decision tree group  {result['tree_group']}")
        print("Groups agree         " + ("Yes" if result["tree_matches"] else "No (using GMM)"))
        print(f"GMM membership       {result['membership']:.1%}")
        print(f"Runner-up group      {result['runner_up']} ({result['runner_up_membership']:.1%})")
        print("Borderline flag      " + ("Yes" if result["borderline"] else "No"))
        print("\nDecision tree path")
        for rule in result["tree_conditions"]:
            print(f"  - {rule}")
        print(
            f"Tree leaf had {result['tree_leaf_samples']} training bookings, "
            f"{result['tree_leaf_purity']:.1%} in its reported group."
        )
        print(f"Tree agreement on held-out rows for the tree  {result['tree_holdout_agreement']:.1%}")
        return
    if args.gmm_deduplicate_selected:
        supported = {
            "feature-subsets", "coarse-to-fine", "final-optimization",
            "segmentation-tradeoffs", "booking-segments", "booking-segments-evaluation",
            "booking-segments-original", "optuna",
        }
        if args.model != "gmm" or args.gmm_experiment not in supported:
            parser.error("--gmm-deduplicate-selected requires a supported GMM feature or tuning experiment")
        args.gmm_output_dir /= "deduplicated"
    if args.model == "gmm":
        if args.gmm_experiment == "optuna":
            if args.optuna_trials < 1:
                parser.error("--optuna-trials must be positive")
            report_gmm_optuna(
                args.gmm_output_dir, n_trials=args.optuna_trials,
                deduplicate_training=args.gmm_deduplicate_selected,
            )
        elif args.gmm_deduplicate_selected:
            GMM_EXPERIMENTS[args.gmm_experiment](args.gmm_output_dir, deduplicate_training=True)
        else:
            run_gmm_experiment(args.gmm_experiment, args.gmm_output_dir)
        return

    results = run_clustering_baseline()

    print(f"K-Means metrics (K={SELECTED_K}):")
    print(results["metrics"])
    print("\nCluster sizes:")
    print(results["cluster_sizes"].to_string(index=False))
    print("\nMedian booking values by cluster:")
    print(results["profiles"]["numeric_medians"].to_string(index=False))
    print("\nRepeated-guest percentage by cluster:")
    print(results["profiles"]["repeated_guest_percentage"].to_string(index=False))
    print("\nCluster descriptions:")
    for description in results["descriptions"].values():
        print(description)


if __name__ == "__main__":
    main()
