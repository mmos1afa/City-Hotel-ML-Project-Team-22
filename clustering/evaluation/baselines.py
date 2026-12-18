"""Reproduce the earlier booking baseline reports."""

from argparse import ArgumentParser
from time import perf_counter

import numpy as np
import pandas as pd

from clustering.evaluation import (
    _run_booking_comparison, evaluate_cluster_geometry, selected_gmm_predictions, summarize_cluster_sizes,
)
from clustering.features import BASELINE_NUMERIC_FEATURES, select_baseline_features
from clustering.models import GMM_BASELINE_CONFIG, fit_gmm, fit_kmeans
from clustering.preprocessing import (
    GMM_DATA_PATH, PROJECT_ROOT, TEST_START, build_baseline_preprocessor, save_clustering_artifacts,
)
from clustering.tuning import BASELINE_CLUSTERS, BASELINE_FIT_SETTINGS


def compare_booking_baselines(data_path=GMM_DATA_PATH, *, clusters=BASELINE_CLUSTERS, artifact_dir=None,
                              include_selected=False):
    """Fit both models on the same historical arrivals and compare later arrivals."""
    bookings = pd.read_csv(data_path)
    before_2017 = bookings["ArrivalDateYear"].lt(TEST_START.year)
    training = bookings.loc[before_2017]
    test = bookings.loc[~before_2017]
    if not 2 <= clusters < len(training):
        raise ValueError("Choose at least 2 clusters and fewer clusters than training bookings.")

    preprocessor = build_baseline_preprocessor()
    training_matrix = preprocessor.fit_transform(select_baseline_features(training))

    start = perf_counter()
    kmeans, _ = fit_kmeans(training_matrix, {"n_clusters": clusters, **BASELINE_FIT_SETTINGS})
    kmeans_seconds = perf_counter() - start
    start = perf_counter()
    gmm, _, _ = fit_gmm(
        training_matrix, {**GMM_BASELINE_CONFIG, **BASELINE_FIT_SETTINGS, "n_components": clusters},
    )
    gmm_seconds = perf_counter() - start
    if not gmm.converged_:
        raise ValueError("The GMM did not converge. Its scores would be unreliable.")

    features = select_baseline_features(test)
    matrix = preprocessor.transform(features)
    sample = np.random.default_rng(42).choice(len(test), min(5000, len(test)), replace=False)
    predictions = [
        ("K-Means", clusters, kmeans.predict(matrix), kmeans_seconds),
        ("GMM", clusters, gmm.predict(matrix), gmm_seconds),
    ]
    if include_selected:
        predictions.append(selected_gmm_predictions(bookings, training, test))

    scores, profiles = [], []
    for name, requested, labels, seconds in predictions:
        scores.append({
            "model": name, "split": "2017_onward", "requested_groups": requested,
            "assigned_groups": len(set(labels)), "fitted_bookings": len(training),
            "test_bookings": len(test), "scored_bookings": len(sample), "fit_seconds": seconds,
            **evaluate_cluster_geometry(matrix[sample], labels[sample]),
        })
        sizes = summarize_cluster_sizes(labels)
        medians = features.assign(cluster=labels).groupby("cluster")[BASELINE_NUMERIC_FEATURES].median()
        profiles.append(sizes.join(medians, on="cluster").assign(model=name, split="2017_onward"))
    if artifact_dir is not None:
        save_clustering_artifacts(
            {"preprocessor": preprocessor, "kmeans": kmeans, "gmm": gmm}, artifact_dir,
        )
    return pd.DataFrame(scores), pd.concat(profiles, ignore_index=True)


def main():
    parser = ArgumentParser(description="Reproduce the earlier booking baseline reports.")
    parser.add_argument("--original", action="store_true", help="Run the earlier no-PCA report.")
    args = parser.parse_args()
    report = _run_booking_comparison(with_pca=not args.original)
    directory = "booking_baseline_report" if args.original else "booking_pca_report"
    output = PROJECT_ROOT / "outputs" / "clustering" / directory
    output.mkdir(parents=True, exist_ok=True)
    if args.original:
        names = {
            ("matched", "GMM full"): "GMM matched sample",
            ("matched", "Ward"): "Ward matched sample",
            ("full training", "GMM full"): "GMM original full training",
        }
        scores, profiles = (report[key] for key in ("scores", "profiles"))
        for table in (scores, profiles):
            table["model"] = [names[pair] for pair in zip(table.cohort, table.model)]
        scores = scores.rename(columns={
            "common_silhouette": "silhouette", "common_davies_bouldin": "davies_bouldin",
        })[["model", "split", "fitted_bookings", "bookings", "scored_bookings", "silhouette", "davies_bouldin"]]
        report = {"scores": scores, "profiles": profiles.drop(columns=["cohort", "representation"])}
    for name, table in report.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(report["scores"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
