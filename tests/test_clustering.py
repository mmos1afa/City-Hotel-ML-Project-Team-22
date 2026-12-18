"""Regression checks for booking clustering and its experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import davies_bouldin_score, silhouette_score

from clustering.evaluation import (
    align_gmm_cluster_sizes,
    compute_cluster_metrics,
    density_metrics,
    evaluate_cluster_geometry,
    gmm_covariance_spectra,
    gmm_parameter_count,
    minimum_covariance_eigenvalues,
    validation_assignment_agreement,
    validation_inertia,
)
from clustering.features import GMM_CANDIDATE_SOURCE_COLUMNS, select_gmm_features
from clustering.models import fit_component_model, fit_kmeans
from clustering.preprocessing import (
    fit_gmm_pca,
    encode_gmm_category,
    gmm_original_unit_moments,
    gmm_projected_unit_moments,
    load_training_feature_candidates,
    log1p_gmm_features,
    prepare_gmm_search_inputs,
    standardize_gmm_splits,
)
from clustering.evaluation.profiles import (
    describe_feature_candidates,
    describe_regularized_components,
    profile_gmm_search_fit,
)
from clustering import experiment_search as tuning
from clustering.experiment_search import (
    run_gmm_selected,
    run_gmm_selected_evaluation,
    run_validation_baseline,
)
from main import run_gmm_baseline


def test_gmm_uses_total_nights_per_booking() -> None:
    bookings = pd.DataFrame(
        {
            "LeadTime": [14, 3, 90],
            "StaysInWeekNights": [3, 0, 0],
            "StaysInWeekendNights": [2, 0, 2],
            "Adults": [2, 1, 3],
            "IsCanceled": [1, 0, 0],
        },
        index=[7, 2, 9],
    )
    expected = pd.DataFrame(
        {"LeadTime": [14, 3, 90], "TotalNights": [5, 0, 2]}, index=bookings.index
    )
    pd.testing.assert_frame_equal(select_gmm_features(bookings), expected)


def test_gmm_returns_aligned_membership_probabilities(tmp_path) -> None:
    bookings = pd.DataFrame(
        {
            "LeadTime": [1, 60, 14, 3, 70, 12],
            "StaysInWeekNights": [1, 4, 2, 1, 5, 3],
            "StaysInWeekendNights": [0, 2, 1, 0, 2, 1],
        }
    )
    path = tmp_path / "bookings.csv"
    bookings.to_csv(path, index=False)
    results = run_gmm_baseline(path)
    scaled = results["preprocessor"].transform(select_gmm_features(bookings))
    probabilities = results["probabilities"]
    assert results["model"].n_features_in_ == 2
    assert probabilities.shape == (len(bookings), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(results["labels"], results["model"].predict(scaled))
    np.testing.assert_array_equal(results["labels"], probabilities.argmax(axis=1))


def test_validation_baseline_preserves_temporal_split(tmp_path) -> None:
    """The baseline fits raw training features and only scores validation rows."""
    training = pd.DataFrame(
        {
            "ArrivalDateYear": 2016,
            "ArrivalDateMonth": "April",
            "LeadTime": [1, 2, 3, 20, 21, 22, 98, 100, 102],
            "StaysInWeekNights": [1, 2, 1, 6, 7, 8, 4, 5, 4],
            "StaysInWeekendNights": 0,
        }
    )
    validation = training.assign(ArrivalDateYear=2017, ArrivalDateMonth="January")
    final_test = validation.assign(ArrivalDateMonth="May", LeadTime="reserved")
    path = tmp_path / "bookings.csv"
    pd.concat([training, validation, final_test]).to_csv(path, index=False)

    results = run_validation_baseline(str(path))
    model = results["model"]
    validation_features = select_gmm_features(validation)
    validation_features.index = pd.RangeIndex(len(training), len(training) + len(validation))
    assert results["training_count"] == len(training)
    pd.testing.assert_frame_equal(
        results["validation_features"],
        validation_features,
    )
    assert model.n_components == 3
    assert model.covariance_type == "full"
    assert model.random_state == 42
    assert model.max_iter == 100
    assert model.means_[:, 0].max() > 90
    assert results["summary"]["count"].sum() == len(validation)
    np.testing.assert_allclose(
        results["metrics"]["average_log_likelihood"], model.score(validation_features)
    )


def test_selected_gmm_run_uses_p16_and_profiles_validation(tmp_path) -> None:
    rows = []
    centers = ((20, 1), (80, 2), (150, 4), (240, 7), (350, 10))
    for year, rows_per_group in ((2016, 12), (2017, 4)):
        for group, (lead_time, nights) in enumerate(centers):
            for index in range(rows_per_group):
                rows.append({
                    "ArrivalDateYear": year,
                    "ArrivalDateMonth": "January",
                    "LeadTime": lead_time + index % 3,
                    "StaysInWeekNights": nights,
                    "StaysInWeekendNights": 0,
                    "Adults": group + 1,
                    "Children": 0,
                    "Babies": 0,
                    "IsRepeatedGuest": group % 2,
                    "MarketSegment": "Direct",
                    "CustomerType": "Transient",
                    "ReservedRoomType": "A",
                    "Meal": "BB",
                })
    data_path = tmp_path / "bookings.csv"
    pd.DataFrame(rows).to_csv(data_path, index=False)

    results = run_gmm_selected(data_path)
    metrics = results["metrics"]
    profiles = results["cluster_profiles"]

    assert (metrics["training_bookings"], metrics["validation_bookings"]) == (60, 20)
    assert (
        metrics["n_components"], metrics["covariance_type"], metrics["reg_covar"],
        metrics["n_init"], metrics["max_iter"], metrics["random_state"],
    ) == (5, "spherical", 0.01, 5, 300, 42)
    assert metrics["pipeline_id"] == "P16"
    assert len(profiles) == 5
    assert profiles["count"].gt(0).all()
    assert profiles["count"].sum() == 20
    assert {"LeadTime", "TotalNights", "TotalGuests", "IsRepeatedGuest_positive_percentage"} <= set(profiles)


def test_selected_evaluation_reuses_one_fit_across_disjoint_periods(tmp_path) -> None:
    rows = []
    centers = ((20, 1), (80, 2), (150, 4), (240, 7), (350, 10))
    for year, month, rows_per_group in (
        (2016, "January", 12),
        (2017, "January", 4),
        (2017, "May", 5),
    ):
        for group, (lead_time, nights) in enumerate(centers):
            for index in range(rows_per_group):
                rows.append({
                    "ArrivalDateYear": year,
                    "ArrivalDateMonth": month,
                    "ArrivalDateDayOfMonth": index + 1,
                    "LeadTime": lead_time + index % 3,
                    "StaysInWeekNights": nights,
                    "StaysInWeekendNights": 0,
                    "Adults": group + 1,
                    "Children": 0,
                    "Babies": 0,
                    "IsRepeatedGuest": group % 2,
                    "MarketSegment": "Direct",
                    "CustomerType": "Transient",
                    "ReservedRoomType": "A",
                    "Meal": "BB",
                })
    data_path = tmp_path / "bookings.csv"
    pd.DataFrame(rows).to_csv(data_path, index=False)

    results = run_gmm_selected_evaluation(data_path)
    comparison = results["cluster_comparison"]
    metrics = results["split_metrics"].set_index("split")

    assert results["training_bookings"] == 60
    assert results["validation_bookings"] == 20
    assert results["later_bookings"] == 25
    assert comparison["cluster"].tolist() == list(range(5))
    assert comparison["validation_count"].sum() == 20
    assert comparison["later_count"].sum() == 25
    assert {"validation_exact_count_concentration_flag", "later_binary_concentration_flag"} <= set(comparison)
    assert metrics.loc["validation", "booking_count"] == 20
    assert metrics.loc["later", "booking_count"] == 25
    assert metrics.loc["validation", "validation_p05_log_likelihood_cutoff"] == metrics.loc[
        "later", "validation_p05_log_likelihood_cutoff"
    ]
    assert results["training_start_date"] == "2016-01-01"
    assert results["training_end_date"] == "2016-01-12"
    assert metrics.loc["validation", "start_date"] == "2017-01-01"
    assert metrics.loc["later", "start_date"] == "2017-05-01"


def test_gmm_search_profile_keeps_empty_components_with_missing_profiles() -> None:
    validation = pd.DataFrame({
        "LeadTime": [5, 50],
        "TotalNights": [1, 4],
        "TotalGuests": [1, 2],
        "IsRepeatedGuest": [0, 1],
        "HasMinor": [False, False],
        "MarketSegment": ["Direct", "Online TA"],
        "CustomerType": ["Transient", "Transient"],
        "ReservedRoomType": ["A", "A"],
        "Meal": ["BB", "BB"],
    })

    profiles, _ = profile_gmm_search_fit(validation, np.array([0, 2]), 3)
    empty = profiles.set_index("cluster").loc[1]

    assert empty["count"] == 0
    assert empty["percentage"] == 0
    assert pd.isna(empty["LeadTime"])
    assert pd.isna(empty["IsRepeatedGuest_positive_percentage"])


def test_shared_geometry_preserves_sampling_and_invalid_label_handling() -> None:
    features = pd.DataFrame({"LeadTime": [1, 2, 3, 5, 90, 92, 96, 100]})
    model, labels = fit_kmeans(features, {"n_clusters": 2})
    davies_bouldin = davies_bouldin_score(features, labels)

    assert compute_cluster_metrics(features, labels, model, sample_size=5, seed=42) == {
        "silhouette": silhouette_score(features, labels, sample_size=5, random_state=42),
        "davies_bouldin": davies_bouldin,
        "inertia": model.inertia_,
    }
    assert evaluate_cluster_geometry(features, labels) == {
        "silhouette": silhouette_score(features, labels),
        "davies_bouldin": davies_bouldin,
    }

    single_cluster = np.zeros(len(features), dtype=int)
    with pytest.raises(ValueError, match="at least two clusters"):
        compute_cluster_metrics(features, single_cluster, model)
    invalid_geometry = evaluate_cluster_geometry(features, single_cluster)
    assert all(np.isnan(value) for value in invalid_geometry.values())


def test_density_metrics_convert_to_original_units() -> None:
    """The Jacobian shifts each split's BIC in proportion to its sample size."""
    from sklearn.mixture import GaussianMixture

    training = np.array([[-2, -1], [-1, 1], [1, -1], [2, 1]])
    validation = np.array([[0, 0], [1, 1]])
    model = GaussianMixture(n_components=1, random_state=42).fit(training)
    scales = np.array([10, 2])
    shift = np.array([20, 3])
    raw_model = GaussianMixture(n_components=1, random_state=42)
    raw_model.fit(training * scales + shift)

    adjusted = density_metrics(model, training, validation, np.log(scales).sum())
    raw_training = training * scales + shift
    raw_validation = validation * scales + shift
    np.testing.assert_allclose(
        [adjusted["training_bic_original_units"], adjusted["validation_bic_original_units"],
         adjusted["validation_mean_log_likelihood_original_units"]],
        [raw_model.bic(raw_training), raw_model.bic(raw_validation),
         raw_model.score(raw_validation)],
        atol=1e-5,
    )


def test_inertia_uses_the_assigned_gaussian_mean() -> None:
    """Inertia must respect posterior assignments even if a different mean is closer."""
    points = np.array([[0.0, 0.0], [1.0, 1.0]])
    means = np.array([[0.0, 0.0], [2.0, 1.0]])
    assert validation_inertia(points, np.array([1, 0]), means) == 7.0


def test_regularized_gmm_uses_training_scaler_and_covariance_floor() -> None:
    training = pd.DataFrame(
        {"LeadTime": [1, 2, 3, 40, 45, 50], "TotalNights": [1, 1, 1, 3, 3, 3]}
    )
    validation = pd.DataFrame({"LeadTime": [100, 120], "TotalNights": [1, 5]})
    scaler, scaled_training, scaled_validation = standardize_gmm_splits(training, validation)
    np.testing.assert_allclose(scaler.mean_, training.mean())
    np.testing.assert_allclose(scaled_validation, (validation - training.mean()) / scaler.scale_)
    model, _ = fit_component_model(scaled_training, 2, reg_covar=0.01)
    assert model.reg_covar == 0.01
    assert model.covariance_type == "full"
    assert (minimum_covariance_eigenvalues(model) >= 0.01 - 1e-12).all()


def test_regularization_profiles_count_one_night_assignments() -> None:
    from types import SimpleNamespace

    validation = pd.DataFrame({"LeadTime": [3, 6, 12], "TotalNights": [1, 2, 1]})
    model = SimpleNamespace(n_components=3, reg_covar=0.01, weights_=np.full(3, 1 / 3))
    labels = np.array([0, 0, 2])
    profile = describe_regularized_components(
        validation, labels, model, np.zeros((3, 2)), np.ones((3, 2)), np.full(3, 0.01)
    )
    assert profile["one_night_count"].tolist() == [1, 0, 1]
    np.testing.assert_allclose(profile["one_night_percentage"], [50, np.nan, 100])
    assert validation_assignment_agreement(labels, [2, 2, 1]) == 1


def test_feature_selection_uses_training_rows_and_preserves_unknown_party_size(tmp_path) -> None:
    fields = dict.fromkeys(GMM_CANDIDATE_SOURCE_COLUMNS, "0")
    fields.update(LeadTime="10", StaysInWeekNights="2", StaysInWeekendNights="1", Adults="2",
                  Children="", MarketSegment="Undefined")
    training = dict(fields, ArrivalDateYear=2016, ArrivalDateMonth="April")
    validation = dict(training, ArrivalDateYear=2017, ArrivalDateMonth="January", LeadTime="excluded")
    reserved = dict(validation, ArrivalDateMonth="May")
    path = tmp_path / "bookings.csv"
    pd.DataFrame([training, validation, reserved]).to_csv(path, index=False)

    features = load_training_feature_candidates(path)
    assert len(features) == 1
    assert features["TotalNights"].tolist() == [3]
    assert features["TotalGuests"].isna().all()
    summary, frequencies = describe_feature_candidates(features)
    assert summary.set_index("feature").loc["TotalGuests", "missing_count"] == 1
    assert frequencies.query("feature == 'MarketSegment'")["value"].tolist() == ["Undefined"]


def test_feature_subset_fits_use_only_the_requested_columns(tmp_path, monkeypatch) -> None:
    training = pd.DataFrame({
        "ArrivalDateYear": 2016,
        "ArrivalDateMonth": "July",
        "LeadTime": [2, 5, 8, 110, 120, 135],
        "StaysInWeekNights": [1, 1, 2, 3, 4, 5],
        "StaysInWeekendNights": [0, 0, 1, 1, 0, 1],
        "Adults": [1, 2, 1, 2, 2, 2],
        "Children": [0, 0, 1, 0, 1, 1],
        "Babies": [0, 0, 0, 0, 0, 1],
        "IsRepeatedGuest": [0, 1, 0, 0, 0, 0],
        "MarketSegment": ["Direct", "Direct", "Direct", "Online TA", "Online TA", "Online TA"],
        "CustomerType": "Transient",
    })
    validation = training.assign(ArrivalDateYear=2017, ArrivalDateMonth="April")
    reserved = validation.assign(ArrivalDateMonth="May", LeadTime="excluded")
    path = tmp_path / "bookings.csv"
    pd.concat([training, validation, reserved]).to_csv(path, index=False)
    seen_inputs = []

    def capture_inputs(features, components, *, reg_covar):
        seen_inputs.append(tuple(features.columns))
        assert (components, reg_covar) == (2, 0.01)
        return fit_component_model(features, components, reg_covar=reg_covar)

    monkeypatch.setattr(tuning, "REGULARIZATION_COMPONENT_COUNTS", (2,))
    monkeypatch.setattr(tuning, "fit_component_model", capture_inputs)
    metrics, profiles, categories, bookings, assignments = tuning.run_feature_subset_experiment(path)
    assert seen_inputs == [("LeadTime", "TotalNights"), ("LeadTime", "TotalNights", "TotalGuests")]
    assert bookings["TotalGuests"].tolist() == [1, 2, 2, 2, 3, 4]
    assert bookings["HasMinor"].tolist() == [False, False, True, False, True, True]
    assert metrics["validation_bookings"].tolist() == [6, 6]
    assert profiles.groupby("subset")["count"].sum().tolist() == [6, 6]
    assert set(categories["feature"]) == {"MarketSegment", "CustomerType"}
    assert all(len(labels) == 6 for labels in assignments.values())

    archive = tmp_path / "step6"
    archive.mkdir()
    for name, table in (("results", metrics), ("cluster_profiles", profiles), ("categorical_profiles", categories)):
        table.to_csv(archive / f"{name}.csv", index=False)
    seen_inputs.clear()
    comparisons, _, _, _ = tuning.run_feature_transformation_experiment(path, baseline_artifacts=archive)
    assert seen_inputs == [
        ("LeadTime", "TotalNights"), ("LeadTime", "TotalNights", "TotalGuests"),
    ] * 2
    reference = comparisons.query("transformation == 'scaler-only'")
    assert reference["source"].eq("step6-archive").all()
    np.testing.assert_allclose(reference["silhouette_common_3d"], metrics["silhouette_common_3d"])

    pca_metrics, pca_profiles, _, directions, coordinates, labels = tuning.run_pca_experiment(
        path, baseline_results=archive / "results.csv"
    )
    assert pca_metrics["fit_dimensions"].tolist() == [3, 2]
    assert pca_metrics["source"].tolist() == ["step6-verified-refit", "new-fit"]
    assert pca_profiles.groupby("model")["count"].sum().tolist() == [6, 6]
    assert directions["component"].tolist() == ["PC1", "PC2", "PC3"]
    assert coordinates.shape == (6, 2)
    assert all(len(assigned) == 6 for assigned in labels.values())


def test_selected_deduplication_fits_scaler_on_unique_training_inputs():
    training = pd.DataFrame({
        "LeadTime": [10, 10, 40],
        "TotalNights": [2, 2, 3],
        "Unused": ["A", "B", "C"],
    })
    validation = training.iloc[:2]
    fields = ["LeadTime", "TotalNights"]
    spec = {"scaler": "standard", "clip": False, "transform": "none", "pca": None}
    fit, held, _ = prepare_gmm_search_inputs(
        training, validation, fields, spec, deduplicate_training=True,
    )
    np.testing.assert_allclose(fit, [[-1, -1], [1, 1]])
    np.testing.assert_allclose(held, [[-1, -1], [-1, -1]])


def test_booking_deduplication_includes_country_and_keeps_both_evaluation_splits():
    training = pd.DataFrame({
        "_source_index": [0, 1, 2, 3],
        "LeadTime": [10, 10, 10, 20],
        "TotalNights": [2, 2, 2, 3],
        "TotalGuests": [2, 2, 2, 1],
    })
    country = pd.Series(["PT", "PT", "GB", "GB", "PT", "PT", "GB"])
    validation = training.iloc[:2].assign(_source_index=[4, 5])
    later = training.iloc[2:3].assign(_source_index=[6])
    actual, _ = tuning.prepare_booking_segment_inputs(
        training, validation, country, later=later, deduplicate_training=True,
    )
    expected, _ = tuning.prepare_booking_segment_inputs(
        training.iloc[[0, 2, 3]], validation, country, later=later,
    )
    assert [len(block) for block in actual] == [3, 2, 1]
    for matrix, reference in zip(actual, expected):
        np.testing.assert_allclose(matrix, reference)


def test_logged_gmm_marginal_moments_return_original_units() -> None:
    from types import SimpleNamespace

    original = pd.DataFrame({"LeadTime": [0, 3], "TotalNights": [1, 3], "TotalGuests": [1, 3]})
    logged = log1p_gmm_features(original, ("LeadTime",))
    pd.testing.assert_frame_equal(logged[["TotalNights", "TotalGuests"]], original[["TotalNights", "TotalGuests"]])
    scaler, _, _ = standardize_gmm_splits(logged, logged)
    model = SimpleNamespace(means_=np.zeros((1, 3)), covariances_=np.eye(3)[None, :, :])
    means, spreads = gmm_original_unit_moments(model, scaler, ("LeadTime",))
    log_mean, log_variance = np.log(2), np.log(2) ** 2
    expected_mean = np.exp(log_mean + log_variance / 2) - 1
    expected_sd = np.sqrt((np.exp(log_variance) - 1) * np.exp(2 * log_mean + log_variance))
    np.testing.assert_allclose(means, [[expected_mean, 2, 2]])
    np.testing.assert_allclose(spreads, [[expected_sd, 1, 1]])


def test_logged_density_metrics_use_split_specific_jacobians() -> None:
    from types import SimpleNamespace

    model = SimpleNamespace(bic=lambda features: 100.0, score=lambda features: -4.0)
    adjusted = density_metrics(
        model, [0, 1, 2], [1, 2], np.log(3),
        training_log1p_total=np.log(8), validation_log1p_total=np.log(20),
    )
    np.testing.assert_allclose(
        [adjusted["training_bic_original_units"], adjusted["validation_bic_original_units"],
         adjusted["validation_mean_log_likelihood_original_units"]],
        [100 + 2 * np.log(27 * 8), 100 + 2 * np.log(9 * 20), -4 - np.log(9 * 20) / 2],
    )


def test_pca_uses_only_training_and_back_projects_gaussian_moments() -> None:
    from types import SimpleNamespace

    training = pd.DataFrame(
        {"LeadTime": [0, 15, 30, 90, 120], "TotalNights": [1, 4, 7, 3, 9], "TotalGuests": [1, 3, 1, 4, 2]}
    )
    validation = training + 50
    scaler, train_scaled, val_scaled = standardize_gmm_splits(training, validation)
    pca, train_pcs, val_pcs = fit_gmm_pca(train_scaled, val_scaled)
    np.testing.assert_allclose(pca.mean_, train_scaled.mean(), atol=1e-15)
    np.testing.assert_allclose(train_pcs.mean(), 0, atol=1e-15)
    assert not np.allclose(val_pcs.mean(), 0)
    model = SimpleNamespace(
        n_features_in_=2, means_=np.array([[1.5, -0.5]]),
        covariances_=np.array([[[2.0, 0.25], [0.25, 1.0]]]),
    )
    means, spreads = gmm_projected_unit_moments(model, pca, scaler)
    np.testing.assert_allclose(means, scaler.inverse_transform(pca.inverse_transform([[1.5, -0.5, 0.0]])))
    basis_raw = pca.components_[:2] * scaler.scale_
    expected_variances = [axis @ model.covariances_[0] @ axis for axis in basis_raw.T]
    np.testing.assert_allclose(spreads, [np.sqrt(expected_variances)])


def test_search_category_weight_is_a_distance_between_levels() -> None:
    training = pd.Series(["Direct", "Online TA", "Groups"] * 3, name="MarketSegment")
    validation = pd.Series(["Groups", "Unseen"], name="MarketSegment")
    encoded, held_out = encode_gmm_category(training, validation, 0.5)
    assert encoded.shape == (9, 2)
    np.testing.assert_allclose(np.linalg.norm(encoded[0] - encoded[1]), 0.5)
    np.testing.assert_allclose(np.linalg.norm(encoded[1] - encoded[2]), 0.5)
    np.testing.assert_allclose(held_out[0], encoded[2])
    np.testing.assert_allclose(held_out[1], 0)


def test_search_clipping_uses_train_fences_and_preserves_concentrated_counts() -> None:
    training = pd.DataFrame({
        "LeadTime": [1, 2, 3, 4], "TotalNights": [2, 2, 2, 2], "TotalGuests": [2, 2, 2, 3],
        "HasMinor": [False, False, False, True],
    })
    validation = pd.DataFrame({
        "LeadTime": [500], "TotalNights": [20], "TotalGuests": [6], "HasMinor": [True],
    })
    _, held_out, diagnostics = prepare_gmm_search_inputs(
        training, validation, tuple(training.columns),
        {"scaler": "minmax", "transform": "none", "clip": True, "pca": None, "cat_weight": 0},
    )
    assert diagnostics["clipping_bounds"] == "LeadTime=7.75"
    assert diagnostics["training_rows_clipped"] == 0
    assert diagnostics["validation_rows_clipped"] == 1
    np.testing.assert_allclose(held_out[0], [2.25, 18, 4, 1])


def test_screening_grid_covers_requested_choices_and_preserves_weight_controls() -> None:
    designs = tuning.gmm_screening_pipelines()
    assert len(designs) == designs["pipeline_id"].nunique() == 36
    assert set(designs["scaler"]) == {"standard", "robust", "minmax"}
    assert set(designs["transform"]) == {"none", "log1p", "yeo-johnson"}
    assert set(designs["pca"].dropna()) == {0.80, 0.90, 0.95}
    assert designs["pca"].isna().any()
    assert set(designs["clip"]) == {False, True}
    anchors = designs.query("recipe == 0 and cat_weight > 0")
    assert all(set(group["cat_weight"]) == {0.5, 1.0} for _, group in anchors.groupby("subset"))


def test_shortlist_skips_equivalent_and_high_concentration_assignments() -> None:
    ranked = pd.DataFrame({
        "pipeline_id": ["first", "duplicate", "concentrated", "different"],
        "eligible": [True, True, True, True],
        "concentration_risk": [0, 0, 70, 10],
        "screening_score": [1.0, 0.9, 0.8, 0.7],
        "numeric_geometry_rank": [1.0, 0.9, 0.8, 0.7],
        "mixed_geometry_rank": [1.0, 0.9, 0.8, 0.7],
        "n_components": [2, 2, 2, 2],
    })
    labels = {
        "first": [0, 0, 1, 1], "duplicate": [1, 1, 0, 0],
        "concentrated": [0, 1, 0, 1], "different": [0, 1, 1, 1],
    }
    shortlist = tuning.shortlist_gmm_pipelines(ranked, lambda row: labels[row["pipeline_id"]])
    assert shortlist["pipeline_id"].tolist() == ["first", "different"]


def test_final_gmm_grid_crosses_k_covariance_and_regularization() -> None:
    combined = set()
    for pipeline in tuning.FINAL_PIPELINES:
        grid = tuning.final_gmm_coarse_grid(pipeline)
        assert len(grid) == len(set(grid)) == 36
        for k in range(2, 11):
            rows = [(covariance, reg) for count, covariance, reg in grid if count == k]
            assert {covariance for covariance, _ in rows} == set(tuning.FINAL_COVARIANCES)
            assert len({reg for _, reg in rows}) == 4
        combined.update(grid)
    assert len(combined) == 9 * 4 * 5
    neighbors = tuning.final_gmm_neighbors(2, "diag", 1e-6)
    assert all(2 <= k <= 10 and reg in tuning.FINAL_REGULARIZERS for k, _, reg in neighbors)
    assert (2, "diag", 1e-6) not in neighbors


def test_covariance_spectra_and_parameter_counts_for_each_structure() -> None:
    from types import SimpleNamespace

    fixtures = (
        ("full", [[[1, 0], [0, 3]], [[4, 0], [0, 2]]], [[1, 3], [2, 4]], 11),
        ("tied", [[1, 0], [0, 3]], [[1, 3], [1, 3]], 8),
        ("diag", [[3, 1], [4, 2]], [[1, 3], [2, 4]], 9),
        ("spherical", [1, 4], [[1, 1], [4, 4]], 7),
    )
    for covariance, values, expected, parameter_count in fixtures:
        model = SimpleNamespace(covariance_type=covariance, covariances_=np.array(values),
                                n_components=2, n_features_in_=2)
        np.testing.assert_allclose(gmm_covariance_spectra(model), expected)
        assert gmm_parameter_count(2, 2, covariance) == parameter_count


def test_alignment_compares_cluster_sizes_after_swapped_seed_labels() -> None:
    assert align_gmm_cluster_sizes([0, 0, 0, 1], [1, 1, 1, 0], 2) == [
        (0, 1, 3, 3), (1, 0, 1, 1),
    ]


def test_tradeoff_grid_revisits_every_covariance_and_balances_penalties() -> None:
    assert len(tuning.gmm_tradeoff_specs()) == 44
    first, second = map(tuning.gmm_tradeoff_screen_grid, (0, 1))
    assert len(first) == len(second) == 12
    assert len(set(first) | set(second)) == 24
    for k in (2, 3, 5):
        assert sorted(reg for count, _, reg in first if count == k) == [0.001, 0.001, 0.01, 0.01]


def test_tradeoff_pareto_retains_balance_alternative_and_rejects_degeneracy() -> None:
    fits = pd.DataFrame({
        "fit_id": ["strong geometry", "balanced", "dominated", "collapsed"],
        "numeric_silhouette": [0.6, 0.3, 0.2, 0.7],
        "mixed_silhouette": [0.6, 0.3, 0.2, 0.7],
        "numeric_davies_bouldin": [0.5, 1.0, 2.0, 0.2],
        "mixed_davies_bouldin": [0.5, 1.0, 2.0, 0.2],
        "largest_cluster_percentage": [90, 55, 65, 100],
        "smallest_cluster_percentage": [10, 45, 35, 0],
        "converged": True, "free_parameters": 10,
        "ari_mean": [1.0, 0.9, 0.8, 1.0], "ari_min": [1.0, 0.8, 0.7, 1.0],
        "usable_seeds": 5,
        **{name: 0 for name in tuning.TRADEOFF_RISK_FIELDS},
    })
    evaluated = tuning.mark_gmm_pareto(fits)
    assert evaluated["pareto"].tolist() == [True, True, False, False]
    assert not bool(evaluated.loc[3, "eligible"])
    assert tuning.order_gmm_tradeoff(evaluated, "customer segmentation").iloc[0]["fit_id"] == "balanced"
