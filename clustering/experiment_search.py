"""Clustering experiment workflows and tuning interfaces."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from clustering.evaluation import (
    align_gmm_cluster_sizes,
    covariance_condition_numbers,
    density_metrics,
    evaluate_cluster_geometry,
    evaluate_gmm,
    evaluate_gmm_search_geometry,
    gmm_covariance_spectra,
    gmm_log_density_corrections,
    gmm_parameter_count,
    minimum_covariance_eigenvalues,
    validation_assignment_agreement,
    validation_inertia,
)
from clustering.features import GMM_SEARCH_CATEGORIES, GMM_SEARCH_SUBSETS, GMM_SUBSET_INPUTS
from clustering.models import GMM_BASELINE_CONFIG, fit_component_model, fit_gmm
from clustering.preprocessing import (
    GMM_DATA_PATH,
    encode_gmm_category,
    fit_gmm_pca,
    gmm_component_coordinates,
    gmm_original_unit_moments,
    gmm_projected_unit_moments,
    gmm_search_spaces,
    load_experiment_features,
    load_gmm_subset_profiles,
    load_gmm_selected_evaluation_profiles,
    log1p_gmm_features,
    prepare_gmm_search_inputs,
    standardize_gmm_splits,
)
from clustering.preprocessing import (
    GMM_BOOKING_COUNTRY_WEIGHT, GMM_BOOKING_NUMERIC_WEIGHTS,
    booking_segment_feature_weights, prepare_booking_segment_inputs,
)
from clustering.tuning import TUNED_GMM_CONFIG as GMM_S2_103_CONFIG
from clustering.tuning import TUNED_GMM_PREPROCESSING as GMM_S2_103_PREPROCESSING
from clustering.evaluation.profiles import (
    describe_clusters,
    describe_dominant_booking_counts,
    describe_gmm_components,
    describe_gmm_subset_components,
    describe_pca_directions,
    describe_regularized_components,
    describe_training_features,
    profile_gmm_search_fit,
)


COMPONENT_COUNTS = range(2, 9)
REGULARIZATION_COMPONENT_COUNTS = (2, 3, 5, 8)
REG_COVAR_VALUES = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
SUBSET_REG_COVAR = 0.01
GMM_LOG_CONFIGURATIONS = {
    "scaler-only": (),
    "log-lead": ("LeadTime",),
    "log-lead-nights": ("LeadTime", "TotalNights"),
}


def run_validation_baseline(data_path: Path = GMM_DATA_PATH):
    """Fit one model on raw training features and score raw validation features."""
    training_features, validation_features = load_experiment_features(
        data_path, preserve_source_index=True
    )
    model, _, _ = fit_gmm(training_features, GMM_BASELINE_CONFIG)
    labels = model.predict(validation_features)
    return {
        "model": model,
        "training_count": len(training_features),
        "validation_features": validation_features,
        "labels": labels,
        "metrics": evaluate_gmm(model, validation_features, labels),
        "summary": describe_clusters(validation_features, labels, model.n_components),
    }


def run_component_search(data_path: Path = GMM_DATA_PATH) -> pd.DataFrame:
    """Fit each component count independently and return metrics in search order."""
    training, validation = load_experiment_features(data_path)
    results = []
    for components in COMPONENT_COUNTS:
        model, training_seconds = fit_component_model(training, components)

        labels = model.predict(validation)
        metrics = evaluate_gmm(model, validation, labels)
        clusters = describe_clusters(validation, labels, components)
        cluster_metrics = {}
        for cluster in clusters.itertuples(index=False):
            cluster_metrics[f"cluster_{cluster.cluster}_count"] = cluster.count
            cluster_metrics[f"cluster_{cluster.cluster}_percentage"] = cluster.percentage

        results.append({
            "n_components": components,
            "training_bookings": len(training),
            "validation_bookings": len(validation),
            "validation_silhouette": metrics["silhouette"],
            "validation_davies_bouldin": metrics["davies_bouldin"],
            "training_bic": model.bic(training),
            "validation_bic": metrics["bic"],
            "validation_average_log_likelihood": metrics["average_log_likelihood"],
            "validation_inertia": validation_inertia(validation, labels, model.means_),
            "training_seconds": training_seconds,
            "em_iterations": model.n_iter_,
            "converged": model.converged_,
            **cluster_metrics,
        })

    comparison = pd.DataFrame(results)
    for cluster in range(max(COMPONENT_COUNTS)):
        column = f"cluster_{cluster}_count"
        comparison[column] = comparison[column].astype("Int64")
    return comparison


def run_standardization_experiment(data_path: Path = GMM_DATA_PATH):
    """Fit both representations, score in common spaces, and profile components."""
    training, validation = load_experiment_features(data_path)
    scaler, training_scaled, validation_scaled = standardize_gmm_splits(training, validation)
    log_scale_product = np.log(scaler.scale_).sum()
    results = []
    profiles = []

    for representation, fit_training, fit_validation, density_offset in (
        ("raw", training, validation, 0.0),
        ("standardized", training_scaled, validation_scaled, log_scale_product),
    ):
        for components in COMPONENT_COUNTS:
            model, training_seconds = fit_component_model(fit_training, components)
            labels = model.predict(fit_validation)
            original_means, original_spreads, standardized_means = gmm_component_coordinates(
                model, scaler, fitted_on_standardized=representation == "standardized"
            )

            geometry = evaluate_cluster_geometry(validation_scaled, labels)
            results.append({
                "representation": representation,
                "n_components": components,
                "training_bookings": len(training),
                "validation_bookings": len(validation),
                "validation_silhouette_standardized_space": geometry["silhouette"],
                "validation_davies_bouldin_standardized_space": geometry["davies_bouldin"],
                "validation_inertia_standardized_space": validation_inertia(
                    validation_scaled, labels, standardized_means
                ),
                **density_metrics(model, fit_training, fit_validation, density_offset),
                "training_seconds": training_seconds,
                "em_iterations": model.n_iter_,
                "converged": model.converged_,
            })
            profiles.append(describe_gmm_components(
                validation, labels, model, representation, original_means, original_spreads
            ))

    return (
        pd.DataFrame(results),
        pd.concat(profiles, ignore_index=True),
        describe_training_features(training, scaler),
    )


def run_regularization_experiment(data_path: Path = GMM_DATA_PATH):
    """Compare the fixed regularization grid on the same standardized bookings."""
    training, validation = load_experiment_features(data_path)
    scaler, training_scaled, validation_scaled = standardize_gmm_splits(training, validation)
    log_scale_product = np.log(scaler.scale_).sum()
    results = []
    profiles = []

    for components in REGULARIZATION_COMPONENT_COUNTS:
        reference_labels = None
        for regularization in REG_COVAR_VALUES:
            model, training_seconds = fit_component_model(
                training_scaled, components, reg_covar=regularization
            )
            labels = model.predict(validation_scaled)
            if reference_labels is None:
                reference_labels = labels
            geometry = evaluate_cluster_geometry(validation_scaled, labels)
            eigenvalues = minimum_covariance_eigenvalues(model)
            means, spreads, standardized_means = gmm_component_coordinates(
                model, scaler, fitted_on_standardized=True
            )
            profile = describe_regularized_components(
                validation, labels, model, means, spreads, eigenvalues
            )
            profiles.append(profile)
            narrowest = profile.loc[profile["fitted_sd_total_nights"].idxmin()]
            results.append({
                "n_components": components,
                "reg_covar": regularization,
                "training_bookings": len(training),
                "validation_bookings": len(validation),
                "validation_silhouette_standardized_space": geometry["silhouette"],
                "validation_davies_bouldin_standardized_space": geometry["davies_bouldin"],
                "validation_inertia_standardized_space": validation_inertia(
                    validation_scaled, labels, standardized_means
                ),
                **density_metrics(model, training_scaled, validation_scaled, log_scale_product),
                "min_covariance_eigenvalue_standardized": eigenvalues.min(),
                "smallest_cluster_percentage": profile["percentage"].min(),
                "narrowest_nights_cluster": int(narrowest["cluster"]),
                "narrowest_mean_total_nights": narrowest["mean_total_nights"],
                "narrowest_sd_total_nights": narrowest["fitted_sd_total_nights"],
                "narrowest_cluster_validation_count": int(narrowest["count"]),
                "narrowest_cluster_one_night_count": int(narrowest["one_night_count"]),
                "narrowest_cluster_one_night_percentage": narrowest["one_night_percentage"],
                "validation_ari_vs_default_regularization": validation_assignment_agreement(
                    reference_labels, labels
                ),
                "training_seconds": training_seconds,
                "em_iterations": model.n_iter_,
                "converged": model.converged_,
            })

    return pd.DataFrame(results), pd.concat(profiles, ignore_index=True)


def run_feature_subset_experiment(data_path: Path = GMM_DATA_PATH, *, deduplicate_training=False):
    """Fit the controlled subsets and evaluate both assignments in shared spaces."""
    training, validation = load_gmm_subset_profiles(data_path)
    standardized = {
        subset: standardize_gmm_splits(training[list(columns)], validation[list(columns)])
        for subset, columns in GMM_SUBSET_INPUTS.items()
    }
    common_two = standardized["A"][2]
    common_three = standardized["B"][2]
    if deduplicate_training:
        standardized = {
            subset: standardize_gmm_splits(
                training[list(columns)].drop_duplicates(), validation[list(columns)]
            )
            for subset, columns in GMM_SUBSET_INPUTS.items()
        }
    results, profiles, categorical = [], [], []
    assignments = {}
    for subset, (scaler, training_scaled, validation_scaled) in standardized.items():
        for components in REGULARIZATION_COMPONENT_COUNTS:
            model, training_seconds = fit_component_model(
                training_scaled, components, reg_covar=SUBSET_REG_COVAR
            )
            labels = model.predict(validation_scaled)
            assignments[subset, components] = labels
            geometry_two = evaluate_cluster_geometry(common_two, labels)
            geometry_three = evaluate_cluster_geometry(common_three, labels)
            means, spreads, standardized_means = gmm_component_coordinates(
                model, scaler, fitted_on_standardized=True
            )
            eigenvalues = minimum_covariance_eigenvalues(model)
            profile, category_profile = describe_gmm_subset_components(
                validation, labels, model, subset, means, spreads, eigenvalues
            )
            profiles.append(profile)
            categorical.append(category_profile)
            results.append({
                "subset": subset,
                "n_features": model.n_features_in_,
                "n_components": components,
                "reg_covar": model.reg_covar,
                "training_bookings": len(training_scaled),
                "training_bookings_before_deduplication": len(training),
                "training_duplicate_input_rows_removed": len(training) - len(training_scaled),
                "validation_bookings": len(validation),
                "silhouette_common_3d": geometry_three["silhouette"],
                "davies_bouldin_common_3d": geometry_three["davies_bouldin"],
                "silhouette_common_2d": geometry_two["silhouette"],
                "davies_bouldin_common_2d": geometry_two["davies_bouldin"],
                "inertia_native_standardized": validation_inertia(
                    validation_scaled, labels, standardized_means
                ),
                "training_bic_native_standardized": model.bic(training_scaled),
                "validation_mean_log_likelihood_native_standardized": model.score(validation_scaled),
                "min_covariance_eigenvalue_standardized": eigenvalues.min(),
                "training_seconds": training_seconds,
                "em_iterations": model.n_iter_,
                "converged": model.converged_,
            })
    return (
        pd.DataFrame(results),
        pd.concat(profiles, ignore_index=True),
        pd.concat(categorical, ignore_index=True),
        validation,
        assignments,
    )


def _load_subset_reference(data_path, baseline_artifacts):
    """Reuse the complete Step 6 archive, or regenerate its results in memory."""
    names = ("results.csv", "cluster_profiles.csv", "categorical_profiles.csv")
    if baseline_artifacts is not None and all((baseline_artifacts / name).is_file() for name in names):
        return [pd.read_csv(baseline_artifacts / name) for name in names], "step6-archive"
    results, profiles, categorical, _, _ = run_feature_subset_experiment(data_path)
    return (results, profiles, categorical), "scaler-only-refit"


def run_feature_transformation_experiment(
    data_path: Path = GMM_DATA_PATH, *, baseline_artifacts: Path | None = None,
):
    """Compare two log variants with the controlled scaler-only reference."""
    training, validation = load_gmm_subset_profiles(data_path)
    common_scaler, _, common_validation = standardize_gmm_splits(
        training[list(GMM_SUBSET_INPUTS["B"])], validation[list(GMM_SUBSET_INPUTS["B"])]
    )
    (baseline, baseline_profiles, baseline_categories), source = _load_subset_reference(
        data_path, baseline_artifacts
    )
    expected_grid = {(subset, k) for subset in GMM_SUBSET_INPUTS for k in REGULARIZATION_COMPONENT_COUNTS}
    actual_grid = set(zip(baseline["subset"], baseline["n_components"]))
    if (
        len(baseline) != len(expected_grid) or actual_grid != expected_grid
        or not baseline["reg_covar"].eq(SUBSET_REG_COVAR).all()
        or not baseline["training_bookings"].eq(len(training)).all()
        or not baseline["validation_bookings"].eq(len(validation)).all()
    ):
        raise ValueError("The Step 6 reference does not match this grid or split.")
    baseline = baseline.drop(columns=["silhouette_common_2d", "davies_bouldin_common_2d"])
    base_scale_columns = pd.Series(common_scaler.scale_, index=common_scaler.feature_names_in_)
    for subset, columns in GMM_SUBSET_INPUTS.items():
        selected = baseline["subset"].eq(subset)
        training_correction, validation_correction = gmm_log_density_corrections(
            len(training), len(validation), np.log(base_scale_columns[list(columns)]).sum()
        )
        baseline.loc[selected, "training_bic_original_units"] = (
            baseline.loc[selected, "training_bic_native_standardized"] + 2 * training_correction
        )
        baseline.loc[selected, "validation_mean_log_likelihood_original_units"] = (
            baseline.loc[selected, "validation_mean_log_likelihood_native_standardized"]
            - validation_correction / len(validation)
        )
    results = [baseline.assign(transformation="scaler-only", source=source)]
    profiles = [baseline_profiles.assign(transformation="scaler-only")]
    categories = [baseline_categories.assign(transformation="scaler-only")]
    new_rows = []
    for transformation, log_columns in GMM_LOG_CONFIGURATIONS.items():
        if not log_columns:
            continue
        training_transformed = log1p_gmm_features(training, log_columns)
        validation_transformed = log1p_gmm_features(validation, log_columns)
        training_log1p_total = training_transformed[list(log_columns)].to_numpy().sum()
        validation_log1p_total = validation_transformed[list(log_columns)].to_numpy().sum()
        for subset, columns in GMM_SUBSET_INPUTS.items():
            scaler, training_scaled, validation_scaled = standardize_gmm_splits(
                training_transformed[list(columns)], validation_transformed[list(columns)]
            )
            log_scale_product = np.log(scaler.scale_).sum()
            for components in REGULARIZATION_COMPONENT_COUNTS:
                model, seconds = fit_component_model(
                    training_scaled, components, reg_covar=SUBSET_REG_COVAR
                )
                labels = model.predict(validation_scaled)
                geometry = evaluate_cluster_geometry(common_validation, labels)
                density = density_metrics(
                    model, training_scaled, validation_scaled, log_scale_product,
                    training_log1p_total=training_log1p_total,
                    validation_log1p_total=validation_log1p_total,
                )
                means, spreads = gmm_original_unit_moments(model, scaler, log_columns)
                eigenvalues = minimum_covariance_eigenvalues(model)
                profile, categorical = describe_gmm_subset_components(
                    validation, labels, model, subset, means, spreads, eigenvalues
                )
                profiles.append(profile.assign(transformation=transformation))
                categories.append(categorical.assign(transformation=transformation))
                new_rows.append({
                    "subset": subset,
                    "n_features": model.n_features_in_,
                    "n_components": components,
                    "reg_covar": model.reg_covar,
                    "training_bookings": len(training),
                    "validation_bookings": len(validation),
                    "silhouette_common_3d": geometry["silhouette"],
                    "davies_bouldin_common_3d": geometry["davies_bouldin"],
                    "inertia_native_standardized": validation_inertia(
                        validation_scaled, labels, model.means_
                    ),
                    "training_bic_native_standardized": density["training_bic_native"],
                    "validation_mean_log_likelihood_native_standardized": density["validation_mean_log_likelihood_native"],
                    "training_bic_original_units": density["training_bic_original_units"],
                    "validation_mean_log_likelihood_original_units": density["validation_mean_log_likelihood_original_units"],
                    "min_covariance_eigenvalue_standardized": eigenvalues.min(),
                    "training_seconds": seconds,
                    "em_iterations": model.n_iter_,
                    "converged": model.converged_,
                    "transformation": transformation,
                    "source": "new-fit",
                })
    results.append(pd.DataFrame(new_rows))
    return (
        pd.concat(results, ignore_index=True),
        pd.concat(profiles, ignore_index=True),
        pd.concat(categories, ignore_index=True),
        training[list(GMM_SUBSET_INPUTS["B"])],
    )


def run_pca_experiment(data_path: Path = GMM_DATA_PATH, *, baseline_results: Path | None = None):
    """Compare all three standardized features with a two-PC projection."""
    training, validation = load_gmm_subset_profiles(data_path)
    columns = list(GMM_SUBSET_INPUTS["B"])
    scaler, training_standard, validation_standard = standardize_gmm_splits(
        training[columns], validation[columns]
    )
    pca, training_pcs, validation_pcs = fit_gmm_pca(training_standard, validation_standard)
    reference = None
    if baseline_results is not None and baseline_results.is_file():
        reference = pd.read_csv(baseline_results).query("subset == 'B'").set_index("n_components")
        if (
            set(reference.index) != set(REGULARIZATION_COMPONENT_COUNTS)
            or not reference.index.is_unique
            or not reference["n_features"].eq(3).all()
            or not reference["reg_covar"].eq(SUBSET_REG_COVAR).all()
            or not reference["training_bookings"].eq(len(training)).all()
            or not reference["validation_bookings"].eq(len(validation)).all()
        ):
            raise ValueError("The Step 6 scaler-only reference does not match the PCA experiment.")

    results, profiles, categories = [], [], []
    assignments = {}
    comparable_fields = (
        "silhouette_common_3d", "davies_bouldin_common_3d", "inertia_native_standardized",
        "training_bic_native_standardized", "validation_mean_log_likelihood_native_standardized",
        "min_covariance_eigenvalue_standardized", "em_iterations", "converged",
    )
    for variant, fit_training, fit_validation in (
        ("A", training_standard, validation_standard),
        ("B", training_pcs, validation_pcs),
    ):
        for components in REGULARIZATION_COMPONENT_COUNTS:
            gmm, seconds = fit_component_model(fit_training, components, reg_covar=SUBSET_REG_COVAR)
            labels = gmm.predict(fit_validation)
            assignments[variant, components] = labels
            geometry = evaluate_cluster_geometry(validation_standard, labels)
            if variant == "A":
                means, spreads, _ = gmm_component_coordinates(gmm, scaler, fitted_on_standardized=True)
            else:
                means, spreads = gmm_projected_unit_moments(gmm, pca, scaler)
            eigenvalues = minimum_covariance_eigenvalues(gmm)
            condition_numbers = covariance_condition_numbers(gmm)
            profile, category_profile = describe_gmm_subset_components(
                validation, labels, gmm, "B", means, spreads, eigenvalues
            )
            profiles.append(
                profile.drop(columns="subset")
                .merge(describe_dominant_booking_counts(validation, labels, components), on="cluster")
                .assign(model=variant, fit_dimensions=gmm.n_features_in_,
                        covariance_condition_number=condition_numbers)
            )
            categories.append(category_profile.drop(columns="subset").assign(model=variant))
            row = {
                "model": variant,
                "fit_dimensions": gmm.n_features_in_,
                "n_components": components,
                "reg_covar": gmm.reg_covar,
                "training_bookings": len(training),
                "validation_bookings": len(validation),
                "silhouette_common_3d": geometry["silhouette"],
                "davies_bouldin_common_3d": geometry["davies_bouldin"],
                "inertia_native_standardized": validation_inertia(fit_validation, labels, gmm.means_),
                "training_bic_native_standardized": gmm.bic(fit_training),
                "validation_mean_log_likelihood_native_standardized": gmm.score(fit_validation),
                "min_covariance_eigenvalue_standardized": eigenvalues.min(),
                "max_covariance_condition_number": condition_numbers.max(),
                "training_seconds": seconds,
                "em_iterations": gmm.n_iter_,
                "converged": gmm.converged_,
                "source": "new-fit",
            }
            if variant == "A" and reference is not None:
                archived = reference.loc[components, list(comparable_fields)].to_dict()
                np.testing.assert_allclose(
                    [float(row[key]) for key in comparable_fields],
                    [float(archived[key]) for key in comparable_fields],
                    rtol=1e-10, atol=1e-10,
                )
                row.update(archived, source="step6-verified-refit")
            results.append(row)

    return (
        pd.DataFrame(results), pd.concat(profiles, ignore_index=True),
        pd.concat(categories, ignore_index=True), describe_pca_directions(pca, columns),
        validation_pcs, assignments,
    )


def gmm_screening_pipelines() -> pd.DataFrame:
    """Allocate a bounded set of combined recipes and matched weight controls."""
    recipes = (
        ("standard", "none", False, None),
        ("robust", "none", True, 0.80),
        ("minmax", "log1p", False, 0.90),
        ("standard", "yeo-johnson", False, 0.95),
        ("robust", "yeo-johnson", True, None),
        ("minmax", "none", True, 0.80),
        ("standard", "log1p", False, None),
        ("robust", "log1p", False, 0.90),
        ("minmax", "yeo-johnson", False, 0.95),
    )
    rows = []
    for i, (subset, columns) in enumerate(GMM_SEARCH_SUBSETS.items()):
        nominal = any(name in GMM_SEARCH_CATEGORIES for name in columns)
        recipe_ids = (0, 1 + i, 1 + (i + 3) % 8, 1 + (i + 5) % 8)
        choices = [(index, 0.5 if nominal else 0.0) for index in recipe_ids]
        if nominal:
            choices.append((0, 1.0))
        for index, weight in choices:
            scaler, transform, clip, pca = recipes[index]
            rows.append({
                "pipeline_id": f"P{len(rows) + 1:02}", "subset": subset,
                "features": "|".join(columns), "scaler": scaler, "transform": transform,
                "clip": clip, "pca": pca, "cat_weight": weight, "recipe": index,
            })
    return pd.DataFrame(rows).astype({"pca": object}).replace({np.nan: None})


def rank_gmm_screening(results: pd.DataFrame) -> pd.DataFrame:
    """Rank shared geometry while retaining balance and concentration as separate evidence."""
    metrics = ["numeric_silhouette", "numeric_davies_bouldin", "mixed_silhouette", "mixed_davies_bouldin"]
    eligible = results["converged"] & results["smallest_cluster_percentage"].ge(0.5)
    eligible &= results[metrics].notna().all(axis=1)
    ranked = results.copy()
    ranked["eligible"] = eligible
    for space in ("numeric", "mixed"):
        silhouette = ranked[f"{space}_silhouette"].where(eligible).rank(pct=True)
        db = (-ranked[f"{space}_davies_bouldin"]).where(eligible).rank(pct=True)
        ranked[f"{space}_geometry_rank"] = (silhouette + db) / 2
    ranked["geometry_rank"] = (ranked["numeric_geometry_rank"] + ranked["mixed_geometry_rank"]) / 2
    concentration = ranked[[
        "validation_share_in_exact_count_concentrated_clusters",
        "validation_share_in_categorical_concentrated_clusters",
        "validation_share_in_binary_concentrated_clusters",
    ]].max(axis=1)
    ranked["concentration_risk"] = concentration
    ranked["screening_score"] = (
        0.72 * ranked["geometry_rank"] + 0.18 * (1 - concentration / 100)
        + 0.10 * ranked["smallest_cluster_percentage"].clip(upper=3) / 3
    )
    return ranked.sort_values("screening_score", ascending=False, kind="stable")


def shortlist_gmm_pipelines(ranked: pd.DataFrame, validation_labels) -> pd.DataFrame:
    """Keep distinct pipelines with complementary strengths for full validation."""
    pool = ranked.loc[ranked["eligible"] & ranked["concentration_risk"].le(50)]
    selected = []
    selected_labels = []
    criteria = (
        ("balanced", "screening_score", False),
        ("numeric geometry", "numeric_geometry_rank", False),
        ("mixed geometry", "mixed_geometry_rank", False),
        ("low concentration", "concentration_risk", True),
        ("compact groups", "n_components", True),
    )
    for role, metric, ascending in criteria:
        if pool.empty:
            break
        candidates = pool.sort_values(metric, ascending=ascending, kind="stable")
        for candidate in candidates.to_dict("records"):
            labels = validation_labels(candidate)
            if any(validation_assignment_agreement(labels, other) >= 0.99 for other in selected_labels):
                continue
            selected.append(candidate | {"shortlist_role": role})
            selected_labels.append(labels)
            pool = pool.loc[pool["pipeline_id"].ne(candidate["pipeline_id"])]
            break
    return pd.DataFrame(selected)


def run_coarse_to_fine_gmm(
    data_path: Path = GMM_DATA_PATH, *, archive_root=None, progress=print, deduplicate_training=False,
):
    """Screen combined pipelines, expand promising grids, and validate a diverse shortlist."""
    training, validation = load_gmm_subset_profiles(data_path, extra_categories=("ReservedRoomType", "Meal"))
    designs = gmm_screening_pipelines()
    specifications = designs.set_index("pipeline_id").to_dict("index")
    common_numeric, common_mixed = gmm_search_spaces(training, validation)
    sample = np.sort(np.random.default_rng(42).choice(len(validation), min(1000, len(validation)), replace=False))
    sampled_spaces = (common_numeric[sample], common_mixed[sample])
    metric_rows, profile_rows = [], []
    label_cache = {}

    def fit_grid(pipeline, combinations, stage):
        spec = specifications[pipeline]
        fields = tuple(spec["features"].split("|"))
        x_train, x_val, preprocessing = prepare_gmm_search_inputs(
            training, validation, fields, spec, deduplicate_training=deduplicate_training,
        )
        for k, reg in combinations:
            fit_id = f"{pipeline}-K{k}-R{reg:g}"
            if fit_id in label_cache:
                continue
            model, seconds = fit_component_model(x_train, k, reg_covar=reg)
            labels = model.predict(x_val)
            label_cache[fit_id] = labels
            profile, concentration = profile_gmm_search_fit(validation, labels, k)
            eigenvalues = minimum_covariance_eigenvalues(model)
            condition_numbers = covariance_condition_numbers(model)
            profile_rows.append(profile.assign(
                fit_id=fit_id, min_covariance_eigenvalue=eigenvalues,
                covariance_condition_number=condition_numbers,
            ))
            metric_rows.append({
                "fit_id": fit_id, "pipeline_id": pipeline, **spec, **preprocessing,
                "stage": stage, "n_components": k, "reg_covar": reg, "fit_dimensions": x_train.shape[1],
                "training_bookings": len(x_train), "validation_bookings": len(validation),
                "training_bookings_before_deduplication": len(training),
                "training_duplicate_input_rows_removed": len(training) - len(x_train),
                "geometry_bookings": len(sample), "random_state": model.random_state,
                "covariance_type": model.covariance_type, "max_iter": model.max_iter, "n_init": model.n_init,
                **evaluate_gmm_search_geometry(labels[sample], *sampled_spaces), **concentration,
                "training_bic_native": model.bic(x_train),
                "validation_mean_log_likelihood_native": model.score(x_val),
                "validation_inertia_native": validation_inertia(x_val, labels, model.means_),
                "min_covariance_eigenvalue": eigenvalues.min(),
                "max_covariance_condition_number": condition_numbers.max(),
                "training_seconds": seconds, "em_iterations": model.n_iter_, "converged": model.converged_,
            })

    coarse_pairs = ((2, 0.001), (3, 0.01), (5, 0.001), (8, 0.01))
    for position, pipeline in enumerate(specifications, start=1):
        fit_grid(pipeline, coarse_pairs, "coarse")
        if position % 8 == 0 or position == len(designs):
            progress(f"Coarse screen: {position}/{len(designs)} pipelines", flush=True)
    coarse = rank_gmm_screening(pd.DataFrame(metric_rows))
    eligible = coarse.loc[coarse["eligible"]]
    best_per_pipeline = eligible.drop_duplicates("pipeline_id")
    family_leaders = best_per_pipeline.drop_duplicates("subset")
    advanced = pd.concat([family_leaders, best_per_pipeline]).drop_duplicates("pipeline_id").head(10)
    finer_pairs = [(k, reg) for k in REGULARIZATION_COMPONENT_COUNTS for reg in (0.001, 0.01)]
    for pipeline in advanced["pipeline_id"]:
        fit_grid(pipeline, finer_pairs, "expanded")
    progress(f"Expanded the model grid for {len(advanced)} pipelines.", flush=True)
    ranked = rank_gmm_screening(pd.DataFrame(metric_rows))
    finalist_pool = ranked.loc[ranked["pipeline_id"].isin(advanced["pipeline_id"])]
    shortlist = shortlist_gmm_pipelines(finalist_pool, lambda row: label_cache[row["fit_id"]])
    if shortlist.empty:
        raise ValueError("No expanded fit meets the convergence, support and concentration checks.")

    # Prior reports do not retain aligned validation labels, so recover them for the shared space.
    anchors = designs.loc[designs["recipe"].eq(0) & designs["subset"].isin(("timing", "party-size"))]
    anchor_ids = dict(zip(anchors["subset"], anchors["pipeline_id"]))
    specifications["STEP8"] = specifications[anchor_ids["party-size"]] | {
        "pca": 2, "recipe": "step8-fixed-two-pcs",
    }
    fit_grid("STEP8", [(3, 0.01)], "reference")
    reference_names = {
        f"{anchor_ids['timing']}-K3-R0.01": "Step 6 two features",
        f"{anchor_ids['party-size']}-K3-R0.01": "Step 6 three features",
        "STEP8-K3-R0.01": "Step 8 two PCs",
    }
    reference_rows = pd.DataFrame(metric_rows)
    references = reference_rows.loc[
        reference_rows["fit_id"].isin(reference_names) & ~reference_rows["fit_id"].isin(shortlist["fit_id"])
    ]
    full_targets = pd.concat([
        shortlist,
        references.assign(shortlist_role="reference"),
    ], ignore_index=True)
    native_archive = {}
    if archive_root is not None and not deduplicate_training:
        for folder, key, fit_id in (
            ("gmm_feature_subsets", "A", f"{anchor_ids['timing']}-K3-R0.01"),
            ("gmm_feature_subsets", "B", f"{anchor_ids['party-size']}-K3-R0.01"),
            ("gmm_pca", "B", "STEP8-K3-R0.01"),
        ):
            path = archive_root / folder / "results.csv"
            if path.is_file():
                archive = pd.read_csv(path)
                field = "model" if folder == "gmm_pca" else "subset"
                archived = archive.loc[archive[field].eq(key) & archive["n_components"].eq(3)]
                if len(archived) == 1 and archived.iloc[0]["reg_covar"] == 0.01:
                    native_archive[fit_id] = archived.iloc[0]
    full = []
    for row in full_targets.to_dict("records"):
        labels = label_cache[row["fit_id"]]
        scored = row | evaluate_gmm_search_geometry(labels, common_numeric, common_mixed) | {
            "geometry_bookings": len(validation), "reference_name": reference_names.get(row["fit_id"], ""),
        }
        if row["fit_id"] in native_archive:
            saved = native_archive[row["fit_id"]]
            fields = {
                "numeric_silhouette": "silhouette_common_3d",
                "numeric_davies_bouldin": "davies_bouldin_common_3d",
                "training_bic_native": "training_bic_native_standardized",
                "validation_mean_log_likelihood_native": "validation_mean_log_likelihood_native_standardized",
                "validation_inertia_native": "inertia_native_standardized",
            }
            np.testing.assert_allclose(
                [scored[key] for key in fields], [saved[value] for value in fields.values()],
                rtol=1e-9, atol=1e-9,
            )
            scored.update({key: saved[value] for key, value in fields.items()})
            scored["reference_metrics_source"] = "archived-and-verified"
        full.append(scored)
    progress(f"Full validation complete for {len(full)} shortlist and reference rows.", flush=True)
    return {
        "pipelines": designs.assign(advanced=designs["pipeline_id"].isin(advanced["pipeline_id"])),
        "screening": ranked,
        "shortlist": pd.DataFrame(full),
        "reference_screening": pd.DataFrame(metric_rows).query("stage == 'reference'"),
        "cluster_profiles": pd.concat(profile_rows, ignore_index=True),
        "sample_positions": pd.DataFrame({"validation_position": sample}),
    }


FINAL_PIPELINES = ("P07", "P02", "STEP8", "P07-B", "P07-C")
FINAL_COVARIANCES = ("full", "tied", "diag", "spherical")
FINAL_REGULARIZERS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
FINAL_SEEDS = (42, 101, 202, 303, 404)
FINAL_GEOMETRY_METRICS = (
    "numeric_silhouette", "numeric_davies_bouldin", "mixed_silhouette", "mixed_davies_bouldin",
)


def final_gmm_pipeline_specs():
    """Reuse the preliminary recipes and create the two requested ablations."""
    preliminary = gmm_screening_pipelines().set_index("pipeline_id").to_dict("index")
    p07, p02 = preliminary["P07"], preliminary["P02"]
    return {
        "P07": p07,
        "P02": p02 | {"pca": None},
        "STEP8": p07 | {"scaler": "standard", "clip": False, "pca": 2},
        "P07-B": p07 | {"pca": None},
        "P07-C": p07 | {"subset": "timing", "pca": None, "features": "|".join(GMM_SUBSET_INPUTS["A"])},
    }


def final_gmm_coarse_grid(pipeline: str):
    """Cycle regularization across K, covariance, and pipeline without confounding K and penalty."""
    offset = FINAL_PIPELINES.index(pipeline)
    return [
        (k, covariance, FINAL_REGULARIZERS[(k - 2 + index + offset) % len(FINAL_REGULARIZERS)])
        for k in range(2, 11) for index, covariance in enumerate(FINAL_COVARIANCES)
    ]


def final_gmm_neighbors(k, covariance, regularization):
    """Try axial and diagonal K/penalty neighbors and covariance switches."""
    index = FINAL_REGULARIZERS.index(regularization)
    nearby = FINAL_REGULARIZERS[max(0, index - 1):index + 2]
    adjacent_k = range(max(2, k - 1), min(10, k + 1) + 1)
    return [
        *[(k, other, regularization) for other in FINAL_COVARIANCES if other != covariance],
        *[(other_k, covariance, reg) for other_k in adjacent_k for reg in nearby
          if (other_k, reg) != (k, regularization)],
    ]


def rank_final_gmm_fits(fits: pd.DataFrame, *, stability=False):
    """Apply the fixed multi-criterion ranking, with stability added at the final stage."""
    ranked = fits.copy()
    prefix = "seed_mean_" if stability else ""
    metric_names = [prefix + metric for metric in FINAL_GEOMETRY_METRICS]
    eligible = ranked["converged"] & ranked[metric_names].notna().all(axis=1)
    if stability:
        eligible &= ranked["converged_seeds"].ge(4) & ranked["ari_mean"].notna()
    geometry = [
        ranked[prefix + metric].where(eligible).rank(pct=True, ascending="silhouette" in metric)
        for metric in FINAL_GEOMETRY_METRICS
    ]
    ranked["geometry_score"] = pd.concat(geometry, axis=1).mean(axis=1)
    risk_cols = [
        prefix + f"validation_share_in_{group}_concentrated_clusters"
        for group in ("exact_count", "categorical", "binary")
    ]
    ranked["profile_score"] = (
        0.70 * (1 - ranked[risk_cols].max(axis=1) / 100)
        + 0.30 * (1 - ranked[prefix + "largest_cluster_percentage"] / 100)
    )
    ranked["conditioning_score"] = 1 / (1 + np.log10(ranked[prefix + "max_covariance_condition_number"].clip(lower=1)))
    ranked["complexity_score"] = 1 / (1 + ranked["free_parameters"] / 20)
    if stability:
        ranked["stability_score"] = (0.70 * ranked["ari_mean"] + 0.30 * ranked["ari_min"]).clip(0, 1)
        score = (
            0.40 * ranked["geometry_score"] + 0.30 * ranked["stability_score"]
            + 0.15 * ranked["profile_score"] + 0.075 * ranked["conditioning_score"]
            + 0.075 * ranked["complexity_score"]
        )
    else:
        score = (
            0.60 * ranked["geometry_score"] + 0.20 * ranked["profile_score"]
            + 0.10 * ranked["conditioning_score"] + 0.10 * ranked["complexity_score"]
        )
    ranked["eligible"] = eligible
    ranked["selection_score"] = score.where(eligible)
    return ranked.sort_values(["selection_score", "fit_id"], ascending=[False, True], kind="stable")


def evaluate_final_gmm_ablation(validation, prepared, numeric, mixed):
    """Compare the three P07 recipes at Step 9's fixed K=3, full, reg=0.01 setting."""
    rows, profiles = [], []
    for pipeline in ("P07", "P07-B", "P07-C"):
        train, held_out, preparation = prepared[pipeline]
        model, seconds = fit_component_model(train, 3, reg_covar=0.01, max_iter=300)
        labels = model.predict(held_out)
        profile, concentration = profile_gmm_search_fit(validation, labels, 3)
        eigenvalues = gmm_covariance_spectra(model)
        conditions = eigenvalues[:, -1] / eigenvalues[:, 0]
        profiles.append(profile.assign(
            pipeline_id=pipeline, covariance_condition_number=conditions,
            covariance_eigenvalues=["|".join(f"{item:.17g}" for item in values) for values in eigenvalues],
        ))
        rows.append({
            "pipeline_id": pipeline, "n_components": 3, "covariance_type": "full", "reg_covar": 0.01,
            "random_state": 42, "max_iter": 300, "n_init": 1, "fit_dimensions": model.n_features_in_,
            **preparation, **evaluate_gmm_search_geometry(labels, numeric, mixed), **concentration,
            "largest_cluster_percentage": profile["percentage"].max(),
            "training_bic_native": model.bic(train),
            "validation_mean_log_likelihood_native": model.score(held_out),
            "validation_inertia_native": validation_inertia(held_out, labels, model.means_),
            "min_covariance_eigenvalue": eigenvalues.min(), "max_covariance_condition_number": conditions.max(),
            "training_seconds": seconds, "em_iterations": model.n_iter_, "converged": model.converged_,
        })
    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True)


def run_final_gmm_optimization(
    data_path: Path = GMM_DATA_PATH, *, sample_path=None, progress=print, deduplicate_training=False,
):
    """Run the fixed-budget final search and evaluate seed stability before ranking."""
    training, validation = load_gmm_subset_profiles(data_path, extra_categories=("ReservedRoomType", "Meal"))
    numeric, mixed = gmm_search_spaces(training, validation)
    sample = np.sort(np.random.default_rng(42).choice(len(validation), min(1000, len(validation)), replace=False))
    if sample_path is not None and sample_path.is_file():
        archived = pd.read_csv(sample_path)["validation_position"].to_numpy()
        np.testing.assert_array_equal(sample, archived)
        sample = archived
    sampled_spaces = (numeric[sample], mixed[sample])
    specifications = final_gmm_pipeline_specs()
    prepared = {
        pipeline: prepare_gmm_search_inputs(
            training, validation, spec["features"].split("|"), spec,
            deduplicate_training=deduplicate_training,
        )
        for pipeline, spec in specifications.items()
    }
    baseline_spec = {"features": "|".join(GMM_SUBSET_INPUTS["A"]), "scaler": "none",
                     "clip": False, "transform": "none", "pca": None, "cat_weight": 0.0}
    specifications["BASELINE"] = baseline_spec
    fields = list(GMM_SUBSET_INPUTS["A"])
    baseline_training = training[fields]
    if deduplicate_training:
        baseline_training = baseline_training.drop_duplicates()
    prepared["BASELINE"] = (baseline_training, validation[fields], {
        "clipping_bounds": "", "training_rows_clipped": 0, "validation_rows_clipped": 0,
        "numeric_fit_dimensions": 2, "retained_numeric_variance": 1.0,
    })
    metrics, profiles, labels_by_fit = [], [], {}

    def perform_fit(pipeline, k, covariance, reg, stage, *, seed=42, n_init=1):
        fit_id = f"{pipeline}-K{k}-{covariance}-R{reg:g}-I{n_init}-S{seed}"
        if fit_id in labels_by_fit:
            return None
        x_train, x_val, prep = prepared[pipeline]
        model, seconds = fit_component_model(
            x_train, k, reg_covar=reg, covariance_type=covariance,
            max_iter=100 if pipeline == "BASELINE" else 300, n_init=n_init, random_state=seed,
        )
        labels = model.predict(x_val)
        labels_by_fit[fit_id] = labels
        profile, concentration = profile_gmm_search_fit(validation, labels, k)
        spectra = gmm_covariance_spectra(model)
        conditions = spectra[:, -1] / spectra[:, 0]
        profiles.append(profile.assign(
            fit_id=fit_id, pipeline_id=pipeline, stage=stage, seed=seed,
            covariance_eigenvalues=["|".join(f"{value:.17g}" for value in spectrum) for spectrum in spectra],
            min_covariance_eigenvalue=spectra[:, 0], covariance_condition_number=conditions,
            mixture_weight=model.weights_,
        ))
        use_full = stage in ("reference", "stability")
        geometry = (evaluate_gmm_search_geometry(labels, numeric, mixed) if use_full
                    else evaluate_gmm_search_geometry(labels[sample], *sampled_spaces))
        original_native = {}
        if pipeline == "BASELINE":
            original_native = {
                f"original_native_{key}": value
                for key, value in evaluate_gmm(model, x_val, labels).items()
            }
        return {
            "fit_id": fit_id, "pipeline_id": pipeline, **specifications[pipeline], **prep,
            "stage": stage, "n_components": k, "covariance_type": covariance, "reg_covar": reg,
            "random_state": seed, "n_init": n_init, "max_iter": model.max_iter,
            "fit_dimensions": model.n_features_in_,
            "free_parameters": gmm_parameter_count(k, model.n_features_in_, covariance),
            "training_bookings": len(x_train), "validation_bookings": len(validation),
            "training_bookings_before_deduplication": len(training),
            "training_duplicate_input_rows_removed": len(training) - len(x_train),
            "geometry_bookings": len(validation) if use_full else len(sample),
            **geometry, **concentration, **original_native, "largest_cluster_percentage": profile["percentage"].max(),
            "training_bic_native": model.bic(x_train),
            "validation_mean_log_likelihood_native": model.score(x_val),
            "validation_inertia_native": validation_inertia(x_val, labels, model.means_),
            "min_covariance_eigenvalue": spectra.min(), "max_covariance_condition_number": conditions.max(),
            "converged": model.converged_, "em_iterations": model.n_iter_, "training_seconds": seconds,
        }

    for pipeline in FINAL_PIPELINES:
        metrics.extend(perform_fit(pipeline, *settings, "coarse") for settings in final_gmm_coarse_grid(pipeline))
        progress(f"Coarse screening finished for {pipeline} ({len(metrics)} total fits).", flush=True)
    coarse = rank_final_gmm_fits(pd.DataFrame(metrics))
    for pipeline in FINAL_PIPELINES:
        candidates = coarse.loc[coarse["pipeline_id"].eq(pipeline) & coarse["eligible"]]
        leaders = candidates.drop_duplicates("covariance_type").head(2)
        added = 0
        for row in leaders.itertuples(index=False):
            for settings in final_gmm_neighbors(row.n_components, row.covariance_type, row.reg_covar):
                if added >= 14:
                    break
                result = perform_fit(pipeline, *settings, "fine")
                if result is not None:
                    metrics.append(result)
                    added += 1
        progress(f"Fine screening finished for {pipeline} ({added} additional fits).", flush=True)

    screening = rank_final_gmm_fits(pd.DataFrame(metrics))
    full_rows = []
    for pipeline in FINAL_PIPELINES:
        pool = screening.loc[screening["pipeline_id"].eq(pipeline) & screening["eligible"]]
        if pool.empty:
            raise ValueError(f"No eligible configuration for {pipeline}.")
        leaders = []
        for row in pool.to_dict("records"):
            labels = labels_by_fit[row["fit_id"]]
            if any(validation_assignment_agreement(labels, other) >= 0.995 for other in leaders):
                continue
            full_rows.append(row | evaluate_gmm_search_geometry(labels, numeric, mixed)
                             | {"geometry_bookings": len(validation), "screening_selection_score": row["selection_score"]})
            leaders.append(labels)
            if len(leaders) == 2:
                break
    full = rank_final_gmm_fits(pd.DataFrame(full_rows))
    nominees = full.loc[full["eligible"]].drop_duplicates("pipeline_id")
    baseline = perform_fit("BASELINE", 3, "full", 1e-6, "reference")
    progress(f"Full validation finished for {len(full)} screened fits and the original baseline.", flush=True)
    stability, ari_rows, size_rows, summaries = [], [], [], []
    mean_fields = (*FINAL_GEOMETRY_METRICS, "largest_cluster_percentage", "max_covariance_condition_number",
                   *(f"validation_share_in_{group}_concentrated_clusters" for group in ("exact_count", "categorical", "binary")))
    for nominee in nominees.itertuples(index=False):
        pipeline, k = nominee.pipeline_id, nominee.n_components
        runs = [
            perform_fit(pipeline, k, nominee.covariance_type, nominee.reg_covar, "stability", seed=seed, n_init=5)
            | {"nominee_fit_id": nominee.fit_id}
            for seed in FINAL_SEEDS
        ]
        stability.extend(runs)
        pairs = []
        for first, second in combinations(runs, 2):
            ari = validation_assignment_agreement(labels_by_fit[first["fit_id"]], labels_by_fit[second["fit_id"]])
            pairs.append(ari)
            ari_rows.append({"nominee_fit_id": nominee.fit_id, "pipeline_id": pipeline,
                             "seed_a": first["random_state"], "seed_b": second["random_state"], "ari": ari})
        reference = labels_by_fit[runs[0]["fit_id"]]
        for row in runs:
            for cluster, seed_cluster, count, overlap in align_gmm_cluster_sizes(reference, labels_by_fit[row["fit_id"]], k):
                size_rows.append({"nominee_fit_id": nominee.fit_id, "pipeline_id": pipeline,
                                  "seed": row["random_state"], "cluster": cluster,
                                  "seed_cluster": seed_cluster, "count": count, "percentage": 100 * count / len(validation),
                                  "overlap_with_reference": overlap})
        frame = pd.DataFrame(runs)
        summaries.append(runs[0] | {
            "ari_mean": np.mean(pairs), "ari_std": np.std(pairs, ddof=1), "ari_min": min(pairs),
            "converged_seeds": int(frame["converged"].sum()),
            **{f"seed_mean_{field}": frame[field].mean() for field in mean_fields},
            **{f"seed_sd_{field}": frame[field].std(ddof=1) for field in FINAL_GEOMETRY_METRICS},
        })
        progress(f"Stability finished for {pipeline}: mean ARI {np.mean(pairs):.3f}.", flush=True)

    final = rank_final_gmm_fits(pd.DataFrame(summaries), stability=True)
    final["recommendation_rank"] = pd.Series(pd.NA, index=final.index, dtype="Int64")
    shown = [(baseline["fit_id"], labels_by_fit[baseline["fit_id"]])]
    for number, row in enumerate(final.loc[final["eligible"]].head(3).itertuples(), start=1):
        final.loc[row.Index, "recommendation_rank"] = number
        shown.append((row.fit_id, labels_by_fit[row.fit_id]))
    aligned_sizes = pd.DataFrame(size_rows)
    size_summary = aligned_sizes.groupby(["nominee_fit_id", "pipeline_id", "cluster"], as_index=False).agg(
        minimum_percentage=("percentage", "min"), mean_percentage=("percentage", "mean"),
        sd_percentage=("percentage", "std"), maximum_percentage=("percentage", "max"),
    )
    ablation, ablation_profiles = evaluate_final_gmm_ablation(validation, prepared, numeric, mixed)
    return {
        "pipelines": pd.DataFrame.from_dict(specifications, orient="index").rename_axis("pipeline_id").reset_index(),
        "screening": screening, "full_validation": full, "stability_runs": pd.DataFrame(stability),
        "stability_pairs": pd.DataFrame(ari_rows), "stability_cluster_sizes": aligned_sizes,
        "stability_size_summary": size_summary, "finalists": final,
        "baseline": pd.DataFrame([baseline]),
        "cluster_profiles": pd.concat(profiles, ignore_index=True),
        "controlled_ablation": ablation, "ablation_profiles": ablation_profiles,
        "sample_positions": pd.DataFrame({"validation_position": sample}),
    }, validation, shown


TRADEOFF_CATEGORIES = ("separation", "customer segmentation", "compromise")
TRADEOFF_RISK_FIELDS = (
    "validation_share_in_exact_count_concentrated_clusters",
    "validation_share_in_categorical_concentrated_clusters",
    "validation_share_in_binary_concentrated_clusters",
)


def gmm_tradeoff_specs():
    """Restore the 36 recipes and add eight controlled alternatives."""
    specs = gmm_screening_pipelines().set_index("pipeline_id").to_dict("index")
    for name, anchor, changes, reason in (
        ("X01", "P05", {"clip": True}, "StandardScaler with upper clipping"),
        ("X02", "P05", {"scaler": "minmax"}, "MinMax with no clipping or nonlinear transform"),
        ("X03", "P05", {"guest_weight": 0.5}, "Half weight for standardized guest count"),
        ("X04", "P05", {"guest_weight": 1.5}, "One-and-a-half weight for standardized guest count"),
        ("X05", "P09", {"pca": 2}, "Two numeric PCs with the minor flag outside PCA"),
        ("X06", "P07", {"pca": 1}, "One retained numeric PC under the P07 scaler"),
        ("X07", "P02", {"clip_iqr_multiplier": 1.5, "pca": None}, "Tighter upper timing caps"),
        ("X08", "P02", {"clip_iqr_multiplier": 4.5, "pca": None}, "Looser upper timing caps"),
    ):
        specs[name] = specs[anchor] | changes | {"anchor": anchor, "reason": reason}
    return {name: {"guest_weight": 1.0, "clip_iqr_multiplier": 3.0, **spec} for name, spec in specs.items()}


GMM_SELECTED_CONFIG = {
    "n_components": 5,
    "covariance_type": "spherical",
    "reg_covar": 0.01,
    "n_init": 5,
    "max_iter": 300,
    "random_state": 42,
}


GMM_TUNED_CONFIG = {**GMM_SELECTED_CONFIG, "reg_covar": 0.02}
GMM_BOOKING_SEGMENTS_CONFIG = {**GMM_SELECTED_CONFIG, "reg_covar": 0.08}
GMM_FINAL_BOOKING_SEGMENTS_CONFIG = {**GMM_BOOKING_SEGMENTS_CONFIG, "reg_covar": 0.12}


def _fit_selected_gmm(training_features, settings=GMM_SELECTED_CONFIG):
    return fit_component_model(
        training_features,
        components=settings["n_components"],
        covariance_type=settings["covariance_type"],
        reg_covar=settings["reg_covar"],
        n_init=settings["n_init"],
        max_iter=settings["max_iter"],
        random_state=settings["random_state"],
    )


def run_gmm_selected(data_path: Path = GMM_DATA_PATH):
    """Fit the selected P16 recipe on training bookings and score validation."""
    training, validation = load_gmm_subset_profiles(
        data_path, extra_categories=("ReservedRoomType", "Meal")
    )
    spec = gmm_tradeoff_specs()["P16"]
    fields = spec["features"].split("|")
    training_features, validation_features, preprocessing = prepare_gmm_search_inputs(
        training, validation, fields, spec
    )
    model, fit_seconds = _fit_selected_gmm(training_features)
    labels = model.predict(validation_features)
    profiles, concentration = profile_gmm_search_fit(validation, labels, model.n_components)
    metrics = {
        **evaluate_gmm(model, validation_features, labels),
        **preprocessing,
        **concentration,
        "pipeline_id": "P16",
        **GMM_SELECTED_CONFIG,
        "training_bookings": len(training),
        "validation_bookings": len(validation),
        "training_seconds": fit_seconds,
        "em_iterations": model.n_iter_,
        "converged": model.converged_,
    }
    return {"metrics": metrics, "cluster_profiles": profiles}


def run_gmm_selected_evaluation(data_path: Path = GMM_DATA_PATH):
    """Fit P16 on training bookings and compare validation with later arrivals."""
    return _run_gmm_period_evaluation(data_path)


def run_gmm_tuned_evaluation(data_path: Path = GMM_DATA_PATH):
    """Evaluate the tuned five-group GMM and profile its weak assignments."""
    return _run_gmm_period_evaluation(data_path, tuned=True)


def _run_gmm_period_evaluation(data_path, *, tuned=False):
    training, validation, later = load_gmm_selected_evaluation_profiles(
        data_path, extra_categories=("ReservedRoomType", "Meal")
    )
    source_indices = [set(split["_source_index"]) for split in (training, validation, later)]
    if any(
        source_indices[first] & source_indices[second]
        for first, second in combinations(range(len(source_indices)), 2)
    ):
        raise ValueError("A booking was assigned to more than one chronological split.")
    if sum(map(len, source_indices)) != len(set.union(*source_indices)):
        raise ValueError("Chronological split counts do not cover unique source rows.")

    spec = gmm_tradeoff_specs()["P16"]
    fields = spec["features"].split("|")
    settings = GMM_TUNED_CONFIG if tuned else GMM_SELECTED_CONFIG
    pipeline_id = "P16"
    if tuned:
        fields.append("MarketSegment")
        spec = {**spec, "scaler": "standard", "pca": None, "cat_weight": 0.5}
        pipeline_id = "tuned-market-gmm"
    training_features, validation_features, later_features, preprocessing = (
        prepare_gmm_search_inputs(
            training,
            validation,
            fields,
            spec,
            additional_validation=later,
        )
    )
    model, fit_seconds = _fit_selected_gmm(training_features, settings)
    validation_labels = model.predict(validation_features)
    later_labels = model.predict(later_features)
    validation_profiles, _ = profile_gmm_search_fit(
        validation, validation_labels, model.n_components
    )
    later_profiles, _ = profile_gmm_search_fit(later, later_labels, model.n_components)

    profile_fields = {
        "count": "count",
        "percentage": "share_percentage",
        "LeadTime": "median_lead_time_days",
        "TotalNights": "median_total_nights",
        "TotalGuests": "median_total_guests",
        "IsRepeatedGuest_positive_percentage": "repeat_guest_rate_percentage",
        "exact_count_concentration_flag": "exact_count_concentration_flag",
        "categorical_concentration_flag": "categorical_concentration_flag",
        "binary_concentration_flag": "binary_concentration_flag",
    }
    validation_profiles = validation_profiles[["cluster", *profile_fields]].rename(
        columns={name: f"validation_{output}" for name, output in profile_fields.items()}
    )
    later_profiles = later_profiles[["cluster", *profile_fields]].rename(
        columns={name: f"later_{output}" for name, output in profile_fields.items()}
    )
    comparison = validation_profiles.merge(later_profiles, on="cluster", validate="one_to_one")
    comparison["share_change_percentage_points"] = (
        comparison["later_share_percentage"] - comparison["validation_share_percentage"]
    )

    validation_log_likelihood = model.score_samples(validation_features)
    later_log_likelihood = model.score_samples(later_features)
    validation_cutoff = float(np.percentile(validation_log_likelihood, 5))
    training_start = training["arrival_date"].min().date().isoformat()
    training_end = training["arrival_date"].max().date().isoformat()
    validation_start = validation["arrival_date"].min().date().isoformat()
    validation_end = validation["arrival_date"].max().date().isoformat()
    later_start = later["arrival_date"].min().date().isoformat()
    later_end = later["arrival_date"].max().date().isoformat()
    metric_rows = []
    fit_details = []
    for split_name, bookings, labels, log_likelihood, clipped_rows in (
        (
            "validation",
            validation,
            validation_labels,
            validation_log_likelihood,
            preprocessing["validation_rows_clipped"],
        ),
        (
            "later",
            later,
            later_labels,
            later_log_likelihood,
            preprocessing["additional_validation_rows_clipped"],
        ),
    ):
        below_cutoff = log_likelihood < validation_cutoff
        metric_rows.append({
            "split": split_name,
            "start_date": validation_start if split_name == "validation" else later_start,
            "end_date": validation_end if split_name == "validation" else later_end,
            "booking_count": len(bookings),
            "pipeline_id": pipeline_id,
            **settings,
            "training_bookings": len(training),
            "training_start_date": training_start,
            "training_end_date": training_end,
            "rows_clipped": clipped_rows,
            "clipped_share_percentage": 100 * clipped_rows / len(bookings),
            "mean_log_likelihood": float(log_likelihood.mean()),
            "validation_p05_log_likelihood_cutoff": validation_cutoff,
            "bookings_below_validation_p05": int(below_cutoff.sum()),
            "share_below_validation_p05_percentage": 100 * float(below_cutoff.mean()),
        })

        if tuned:
            _, mixed_reference = gmm_search_spaces(training, bookings)
            geometry = evaluate_cluster_geometry(mixed_reference, labels)
            metric_rows[-1].update(
                market_weight=spec["cat_weight"],
                mixed_silhouette=geometry["silhouette"],
                mixed_davies_bouldin=geometry["davies_bouldin"],
            )
            fit_details.append(bookings[["LeadTime", "TotalNights", "TotalGuests"]].assign(
                split=split_name,
                month=bookings["arrival_date"].dt.strftime("%Y-%m"),
                cluster=labels,
                below_cutoff=below_cutoff,
            ))

    results = {
        "cluster_comparison": comparison,
        "split_metrics": pd.DataFrame(metric_rows),
        "training_bookings": len(training),
        "training_start_date": training_start,
        "training_end_date": training_end,
        "validation_bookings": len(validation),
        "validation_start_date": validation_start,
        "validation_end_date": validation_end,
        "later_bookings": len(later),
        "later_start_date": later_start,
        "later_end_date": later_end,
        "fit_seconds": fit_seconds,
        "preprocessing": preprocessing,
    }
    if tuned:
        details = pd.concat(fit_details, ignore_index=True)
        by_month = details.groupby(["split", "month", "cluster"])["below_cutoff"].agg(
            bookings="size", weak_fit_bookings="sum", weak_fit_fraction="mean"
        ).reset_index()
        by_month["weak_fit_percentage"] = 100 * by_month.pop("weak_fit_fraction")
        results["weak_fits_by_month_and_cluster"] = by_month
        results["weak_fit_profiles"] = details.groupby(
            ["split", "cluster", "below_cutoff"]
        ).agg(
            bookings=("LeadTime", "size"),
            median_lead_time_days=("LeadTime", "median"),
            median_total_nights=("TotalNights", "median"),
            median_total_guests=("TotalGuests", "median"),
        ).reset_index()
    return results


def run_gmm_booking_segments(
    data_path: Path = GMM_DATA_PATH, *, settings=GMM_BOOKING_SEGMENTS_CONFIG,
    numeric_weights=GMM_BOOKING_NUMERIC_WEIGHTS, country_weight=GMM_BOOKING_COUNTRY_WEIGHT,
    deduplicate_training=False, timing_powers=(1.0, 1.0), timing_iqr_multipliers=(3.0, 3.0),
):
    """Fit the four-input booking model and summarize both evaluation periods."""
    training, validation, later = load_gmm_selected_evaluation_profiles(
        data_path, extra_categories=("ReservedRoomType", "Meal")
    )
    source = pd.read_csv(data_path, usecols=["Country", "IsCanceled"])
    (train_features, validation_features, later_features), preprocessing = prepare_booking_segment_inputs(
        training, validation, source["Country"].astype("string").str.strip(),
        later=later, deduplicate_training=deduplicate_training,
        timing_powers=timing_powers, timing_iqr_multipliers=timing_iqr_multipliers,
    )
    fields = GMM_SUBSET_INPUTS["B"]
    weights = booking_segment_feature_weights(train_features.shape[1], numeric_weights, country_weight)
    model, fit_seconds = _fit_selected_gmm(train_features * weights, settings)
    evaluation_sets = (("validation", validation, validation_features), ("later", later, later_features))
    metric_rows, profiles, category_profiles = [], [], []
    for split, bookings, features in evaluation_sets:
        features = features * weights
        labels = model.predict(features)
        profile, concentration = profile_gmm_search_fit(bookings, labels, model.n_components)
        likelihood = model.score_samples(features)
        if split == "validation":
            validation_cutoff = float(np.percentile(likelihood, 5))
        numeric_reference, mixed_reference = gmm_search_spaces(training, bookings)
        metric_rows.append({
            "split": split,
            "start_date": bookings["arrival_date"].min().date().isoformat(),
            "end_date": bookings["arrival_date"].max().date().isoformat(),
            "training_bookings": len(train_features),
            "training_bookings_before_deduplication": len(training),
            "training_duplicate_input_rows_removed": len(training) - len(train_features),
            "booking_count": len(bookings),
            "training_features": "|".join((*fields, "Country")),
            "country_weight": country_weight,
            "lead_time_weight": numeric_weights[0],
            "total_nights_weight": numeric_weights[1],
            "total_guests_weight": numeric_weights[2],
            "lead_time_power": timing_powers[0],
            "total_nights_power": timing_powers[1],
            "lead_time_iqr_multiplier": timing_iqr_multipliers[0],
            "total_nights_iqr_multiplier": timing_iqr_multipliers[1],
            "clipping_bounds": preprocessing["clipping_bounds"],
            **settings,
            **evaluate_gmm_search_geometry(labels, numeric_reference, mixed_reference),
            **concentration,
            "mean_log_likelihood": float(likelihood.mean()),
            "validation_p05_log_likelihood_cutoff": validation_cutoff,
            "weak_fit_share_percentage": 100 * float((likelihood < validation_cutoff).mean()),
            "converged": model.converged_,
            "fit_seconds": fit_seconds,
        })
        outcomes = source.loc[bookings["_source_index"], ["IsCanceled"]].reset_index(drop=True)
        observed = outcomes.assign(cluster=labels).groupby("cluster").agg(
            canceled_bookings=("IsCanceled", "sum"),
            cancellation_rate_percentage=("IsCanceled", "mean"),
        )
        observed["cancellation_rate_percentage"] *= 100
        profiles.append(profile.join(observed, on="cluster").assign(split=split))
        for name in ("ReservedRoomType", "Meal"):
            categories = bookings[name].astype("string").str.strip().fillna("Unknown")
            counts = pd.crosstab(labels, categories).rename_axis(index="cluster", columns="category")
            shares = counts.div(counts.sum(axis=1), axis=0).mul(100)
            category_profiles.append(
                counts.stack()
                .rename("count").to_frame()
                .join(shares.stack().rename("percentage"))
                .reset_index()
                .assign(split=split, field=name)
            )

    return {
        "split_metrics": pd.DataFrame(metric_rows),
        "cluster_profiles": pd.concat(profiles, ignore_index=True),
        "room_and_meal_profiles": pd.concat(category_profiles, ignore_index=True),
    }


def gmm_tradeoff_screen_grid(offset: int):
    """Use every K/covariance pair per recipe and balance the two penalties by parity."""
    return [
        (k, cov, (0.001, 0.01)[(offset + k_index + cov_index) % 2])
        for k_index, k in enumerate((2, 3, 5))
        for cov_index, cov in enumerate(FINAL_COVARIANCES)
    ]


def mark_gmm_pareto(fits: pd.DataFrame) -> pd.DataFrame:
    """Flag fits that cannot be improved on one objective without a trade-off elsewhere."""
    out = fits.copy()
    metrics = list(FINAL_GEOMETRY_METRICS)
    out["concentration_risk"] = out[list(TRADEOFF_RISK_FIELDS)].max(axis=1)
    out["eligible"] = out["converged"] & out[metrics].notna().all(axis=1) & out["largest_cluster_percentage"].lt(100)
    if "ari_mean" in out:
        out["eligible"] &= out["usable_seeds"].eq(len(FINAL_SEEDS))
    feasible = out.loc[out["eligible"]].copy()
    out["pareto"] = False
    if feasible.empty:
        return out
    geometry = pd.concat([
        feasible[metric].rank(pct=True, ascending="silhouette" in metric) for metric in metrics
    ], axis=1).mean(axis=1)
    out.loc[feasible.index, "geometry_rank"] = geometry
    out.loc[feasible.index, "compromise_score"] = np.minimum.reduce([
        geometry.to_numpy(),
        1 - feasible["largest_cluster_percentage"].to_numpy() / 100,
        1 - feasible["concentration_risk"].to_numpy() / 100,
        *( [feasible["ari_min"].to_numpy()] if "ari_mean" in feasible else [] ),
    ])
    objectives = [
        ("numeric_silhouette", 1), ("mixed_silhouette", 1),
        ("numeric_davies_bouldin", -1), ("mixed_davies_bouldin", -1),
        ("largest_cluster_percentage", -1), ("smallest_cluster_percentage", 1),
        ("concentration_risk", -1), ("free_parameters", -1),
    ]
    if "ari_mean" in feasible:
        objectives += [("ari_mean", 1), ("ari_min", 1)]
    points = np.round(np.column_stack([feasible[name] * direction for name, direction in objectives]), 10)
    efficient = [
        not (((points >= point).all(axis=1)) & ((points > point).any(axis=1))).any()
        for point in points
    ]
    out.loc[feasible.index, "pareto"] = efficient
    return out


def order_gmm_tradeoff(fits: pd.DataFrame, category: str) -> pd.DataFrame:
    """Apply category-specific evidence and retain visibility of missed thresholds."""
    rows = fits.loc[fits["eligible"]].copy()
    target = pd.Series(True, index=rows.index)
    if category == "customer segmentation":
        target &= rows["largest_cluster_percentage"].le(75) & rows["smallest_cluster_percentage"].ge(5)
        target &= rows["concentration_risk"].le(50)
        ordering = ["geometry_rank", "largest_cluster_percentage", "free_parameters"]
        ascending = [False, True, True]
    elif category == "compromise":
        target &= rows["largest_cluster_percentage"].le(85) & rows["smallest_cluster_percentage"].ge(3)
        target &= rows["concentration_risk"].le(50)
        ordering = ["compromise_score", "geometry_rank", "free_parameters"]
        ascending = [False, False, True]
    else:
        ordering = ["geometry_rank", "largest_cluster_percentage", "free_parameters"]
        ascending = [False, True, True]
    if category != "separation" and "ari_mean" in rows:
        target &= rows["ari_mean"].ge(0.8) & rows["ari_min"].ge(0.65)
    return rows.assign(category_target_met=target).sort_values(
        ["category_target_met", "pareto", *ordering, "fit_id"],
        ascending=[False, False, *ascending, True], kind="stable",
    )


def gmm_conditioning_audit(screening: pd.DataFrame):
    """Replay Step 10's rule with and without the condition-number term."""
    old = rank_final_gmm_fits(screening).loc[lambda table: table["eligible"]].copy()
    old["score_without_conditioning"] = (old["selection_score"] - 0.10 * old["conditioning_score"]) / 0.90
    old["rank_with_conditioning"] = old["selection_score"].rank(ascending=False, method="average")
    old["rank_without_conditioning"] = old["score_without_conditioning"].rank(ascending=False, method="average")
    old["positions_gained"] = old["rank_without_conditioning"] - old["rank_with_conditioning"]
    with_ids = set(old.nlargest(20, "selection_score")["fit_id"])
    without_ids = set(old.nlargest(20, "score_without_conditioning")["fit_id"])
    old["top_20_with"] = old["fit_id"].isin(with_ids)
    old["top_20_without"] = old["fit_id"].isin(without_ids)
    summary = old.groupby("covariance_type", as_index=False).agg(
        fits=("fit_id", "size"), mean_positions_gained=("positions_gained", "mean"),
        top_20_with=("top_20_with", "sum"), top_20_without=("top_20_without", "sum"),
    )
    return old, summary


def run_gmm_tradeoff_experiment(
    data_path: Path = GMM_DATA_PATH, *, archive_root=None, progress=print, deduplicate_training=False,
):
    """Screen the restored recipes and validate trade-off leaders at five seeds."""
    training, validation = load_gmm_subset_profiles(data_path, extra_categories=("ReservedRoomType", "Meal"))
    specs = gmm_tradeoff_specs()
    numeric, mixed = gmm_search_spaces(training, validation)
    positions = np.sort(np.random.default_rng(42).choice(len(validation), min(1000, len(validation)), replace=False))
    archive_metrics, archive_profiles = {}, {}
    if archive_root is not None and not deduplicate_training:
        prior_dir = archive_root / "gmm_coarse_to_fine"
        files = [prior_dir / name for name in ("screening.csv", "cluster_profiles.csv", "sample_positions.csv")]
        if all(path.is_file() for path in files):
            np.testing.assert_array_equal(positions, pd.read_csv(files[2])["validation_position"].to_numpy())
            profiles_by_fit = dict(tuple(pd.read_csv(files[1]).groupby("fit_id", sort=False)))
            prior = pd.read_csv(files[0])
            prior = prior.loc[
                prior["n_components"].isin((2, 3, 5)) & prior["reg_covar"].isin((0.001, 0.01))
                & prior["n_init"].eq(1) & prior["max_iter"].eq(100) & prior["random_state"].eq(42)
                & prior["training_bookings"].eq(len(training)) & prior["validation_bookings"].eq(len(validation))
                & prior["geometry_bookings"].eq(len(positions))
            ]
            for row in prior.to_dict("records"):
                key = row["pipeline_id"], row["n_components"], row["covariance_type"], row["reg_covar"]
                spec = specs[key[0]]
                fields = ("features", "scaler", "transform", "clip", "pca", "cat_weight")
                if not all(row[name] == spec[name] or (pd.isna(row[name]) and spec[name] is None) for name in fields):
                    continue
                archive_metrics[key] = row
                archive_profiles[key] = profiles_by_fit[row["fit_id"]]
    sample = numeric[positions], mixed[positions]
    profile_rows, fits, detailed, stability, sizes, pairs = [], [], [], [], [], []
    fitted_labels = {}

    def prepare(pipeline):
        spec = specs[pipeline]
        return prepare_gmm_search_inputs(
            training, validation, spec["features"].split("|"), spec,
            deduplicate_training=deduplicate_training,
        )

    def fit_one(pipeline, settings, prepared, stage, *, seed=42, n_init=1, full=False):
        k, covariance, reg = settings
        spec = specs[pipeline]
        fit_id = f"{pipeline}-K{k}-{covariance}-R{reg:g}-{stage}-S{seed}"
        key = pipeline, k, covariance, reg
        if stage == "coarse" and key in archive_metrics:
            row = archive_metrics[key].copy()
            profile = archive_profiles[key].copy()
            row["largest_cluster_percentage"] = profile["percentage"].max()
            row["free_parameters"] = gmm_parameter_count(k, row["fit_dimensions"], covariance)
            source = "step9-archive"
        else:
            x, v, diagnostics = prepared
            model, seconds = fit_component_model(
                x, k, reg_covar=reg, covariance_type=covariance,
                max_iter=100 if stage in ("coarse", "reference") else 300,
                n_init=n_init, random_state=seed,
            )
            labels = model.predict(v)
            if stage != "coarse":
                fitted_labels[fit_id] = labels
            profile, concentration = profile_gmm_search_fit(validation, labels, k)
            eigen = gmm_covariance_spectra(model)
            condition = eigen[:, -1] / eigen[:, 0]
            profile = profile.assign(
                covariance_eigenvalues=["|".join(f"{x:.17g}" for x in values) for values in eigen],
                covariance_condition_number=condition, min_covariance_eigenvalue=eigen[:, 0],
                mixture_weight=model.weights_,
            )
            row = {
                **diagnostics, **concentration, "largest_cluster_percentage": profile["percentage"].max(),
                **(evaluate_gmm_search_geometry(labels, numeric, mixed) if full
                   else evaluate_gmm_search_geometry(labels[positions], *sample)),
                "fit_dimensions": model.n_features_in_,
                "free_parameters": gmm_parameter_count(k, model.n_features_in_, covariance),
                "validation_inertia_native": validation_inertia(v, labels, model.means_),
                "training_bic_native": model.bic(x), "validation_mean_log_likelihood_native": model.score(v),
                "min_covariance_eigenvalue": eigen.min(), "max_covariance_condition_number": condition.max(),
                "training_seconds": seconds, "em_iterations": model.n_iter_, "converged": model.converged_,
            }
            source = "new-fit"
        profile_rows.append(profile.assign(fit_id=fit_id, pipeline_id=pipeline, stage=stage, source=source, seed=seed))
        return row | spec | {
            "fit_id": fit_id, "pipeline_id": pipeline, "stage": stage, "source": source,
            "n_components": k, "covariance_type": covariance, "reg_covar": reg,
            "n_init": n_init, "random_state": seed, "max_iter": 100 if stage in ("coarse", "reference") else 300,
            "training_bookings": len(prepared[0]), "validation_bookings": len(validation),
            "training_bookings_before_deduplication": len(training),
            "training_duplicate_input_rows_removed": len(training) - len(prepared[0]),
            "geometry_bookings": len(validation) if full else len(positions),
        }

    for offset, pipeline in enumerate(specs):
        prepared = prepare(pipeline)
        fits.extend(fit_one(pipeline, settings, prepared, "coarse")
                    for settings in gmm_tradeoff_screen_grid(offset))
        if (offset + 1) % 4 == 0:
            progress(f"Broader screen: {offset + 1}/{len(specs)} pipelines.", flush=True)
    screened = mark_gmm_pareto(pd.DataFrame(fits))
    by_cov, cov_summary = gmm_conditioning_audit(screened)
    leaders = []
    used = set()
    for category in TRADEOFF_CATEGORIES:
        available = order_gmm_tradeoff(screened.loc[~screened["pipeline_id"].isin(used)], category)
        chosen = available.drop_duplicates("pipeline_id").head(2)
        leaders.extend(chosen.assign(category=category).to_dict("records"))
        used.update(chosen["pipeline_id"])
    nominations = []
    for leader in leaders:
        pipeline, category = leader["pipeline_id"], leader["category"]
        prepared = prepare(pipeline)
        k, covariance, reg = leader["n_components"], leader["covariance_type"], leader["reg_covar"]
        search = [(k, cov, reg) for cov in FINAL_COVARIANCES]
        search += [(k, covariance, penalty) for penalty in (0.0001, 0.001, 0.01, 0.1) if penalty != reg]
        search += [(count, covariance, reg) for count in (k - 1, k + 1) if 2 <= count <= 6]
        search = list(dict.fromkeys(search))
        rows = [fit_one(pipeline, item, prepared, "detail") | {"category": category} for item in search]
        detailed.extend(rows)
        ranked = order_gmm_tradeoff(mark_gmm_pareto(pd.DataFrame(rows)), category).head(2)
        candidates = []
        for row in ranked.to_dict("records"):
            label = fitted_labels[row["fit_id"]]
            candidates.append(row | evaluate_gmm_search_geometry(label, numeric, mixed)
                              | {"geometry_bookings": len(validation)})
        if candidates:
            nominations.extend(order_gmm_tradeoff(mark_gmm_pareto(pd.DataFrame(candidates)), category)
                               .assign(category=category).to_dict("records"))
        progress(f"Detailed screening finished for {pipeline} ({len(rows)} fits).", flush=True)

    full = pd.DataFrame(nominations)
    ref = fit_one("P02", (3, "full", 0.01), prepare("P02"), "reference", full=True)
    summaries = []
    mean_fields = (*FINAL_GEOMETRY_METRICS, *TRADEOFF_RISK_FIELDS,
                   "largest_cluster_percentage", "smallest_cluster_percentage")
    for nominee in full.drop_duplicates("pipeline_id").to_dict("records"):
        pipeline = nominee["pipeline_id"]
        settings = nominee["n_components"], nominee["covariance_type"], nominee["reg_covar"]
        prepared = prepare(pipeline)
        runs = [fit_one(pipeline, settings, prepared, "stability", seed=seed, n_init=5, full=True)
                | {"category": nominee["category"]} for seed in FINAL_SEEDS]
        stability.extend(runs)
        agreement = []
        for first, second in combinations(runs, 2):
            value = validation_assignment_agreement(fitted_labels[first["fit_id"]], fitted_labels[second["fit_id"]])
            agreement.append(value)
            pairs.append({"pipeline_id": pipeline, "seed_a": first["random_state"],
                          "seed_b": second["random_state"], "ari": value})
        reference_labels = fitted_labels[runs[0]["fit_id"]]
        for row in runs:
            for cluster, seed_cluster, size, overlap in align_gmm_cluster_sizes(
                reference_labels, fitted_labels[row["fit_id"]], settings[0]
            ):
                sizes.append({"pipeline_id": pipeline, "seed": row["random_state"], "cluster": cluster,
                              "seed_cluster": seed_cluster, "count": size, "percentage": 100 * size / len(validation),
                              "overlap_with_seed42": overlap})
        frame = pd.DataFrame(runs)
        usable = frame["converged"] & frame[list(FINAL_GEOMETRY_METRICS)].notna().all(axis=1)
        summaries.append(runs[0] | {
            "ari_mean": np.mean(agreement), "ari_std": np.std(agreement, ddof=1), "ari_min": min(agreement),
            "usable_seeds": usable.sum(), "converged_seeds": frame["converged"].sum(),
            **{f"seed_mean_{field}": frame[field].mean() for field in mean_fields},
            **{f"seed_sd_{field}": frame[field].std(ddof=1) for field in FINAL_GEOMETRY_METRICS},
        })
        progress(f"Stability finished for {pipeline}: {int(usable.sum())}/5 usable seeds.", flush=True)

    finalists = pd.DataFrame(summaries)
    seed_evidence = finalists.copy()
    for field in mean_fields:
        seed_evidence[field] = seed_evidence[f"seed_mean_{field}"]
    evaluated = mark_gmm_pareto(seed_evidence)
    columns = ["eligible", "pareto", "geometry_rank", "compromise_score", "concentration_risk"]
    finalists[columns] = evaluated[columns]
    recommendations, used = [], set()
    for category in TRADEOFF_CATEGORIES:
        ordered = order_gmm_tradeoff(evaluated.loc[~evaluated["pipeline_id"].isin(used)], category)
        if ordered.empty:
            continue
        best = ordered.iloc[0]
        used.add(best["pipeline_id"])
        recommendations.append(
            finalists.loc[best.name].to_dict()
            | {"recommendation": category, "category_target_met": bool(best["category_target_met"])}
        )
    choices = pd.DataFrame(recommendations)
    shown = {ref["fit_id"]: fitted_labels[ref["fit_id"]]}
    shown.update({key: fitted_labels[key] for key in choices.get("fit_id", [])})
    return {
        "pipelines": pd.DataFrame.from_dict(specs, orient="index").rename_axis("pipeline_id").reset_index(),
        "screening": screened, "conditioning_audit": by_cov, "conditioning_summary": cov_summary,
        "detailed_screening": pd.DataFrame(detailed), "detailed_full_validation": full,
        "finalists": finalists, "recommendations": choices, "reference": pd.DataFrame([ref]),
        "cluster_profiles": pd.concat(profile_rows, ignore_index=True), "stability_runs": pd.DataFrame(stability),
        "stability_pairs": pd.DataFrame(pairs), "seed_cluster_sizes": pd.DataFrame(sizes),
        "sample_positions": pd.DataFrame({"validation_position": positions}),
    }, validation, shown
