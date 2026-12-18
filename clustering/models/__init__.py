"""Clustering model creation and training."""

from __future__ import annotations

from time import perf_counter

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import accuracy_score, f1_score, pairwise_distances_argmin
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

BASELINE_KMEANS_CONFIG = {
    "n_clusters": 7,
    "init": "k-means++",  # Use smart starting cluster centers.
    "n_init": 10,  # Try ten starts and keep the best result.
    "max_iter": 300,  # Allow up to 300 steps for each start.
    "random_state": 42,  # Keep the baseline result repeatable.
}

def make_kmeans(
    config: dict[str, Any],
) -> KMeans:  # creates k-means model but does not train
    """Create a K-Means model using the chosen settings, without training it."""
    # config.get(..., default) uses the default value if that setting is missing.
    return KMeans(
        n_clusters=config.get("n_clusters", 3),  # Start with 3 groups.
        init=config.get("init", "k-means++"),  # How starting centers are chosen.
        n_init=config.get("n_init", 10),  # Try 10 different starting positions.
        max_iter=config.get("max_iter", 300),  # Maximum training steps per try.
        random_state=config.get("random_state", 42),  # Same result on reruns.
    )


def fit_kmeans(  # trains k-means model and returns the trained model and the labels for each row in the processed data
    X_processed: Any,
    config: dict[str, Any],
) -> tuple[KMeans, np.ndarray]:
    """Train K-Means on processed bookings and return the model and labels."""
    # Create the K-Means model using the selected settings.
    model = make_kmeans(config)

    # Train on every processed booking. Each returned label is its cluster number for each row.
    labels = model.fit_predict(X_processed)

    # model stores the learned cluster centers; labels map rows to clusters.
    return model, labels


def fit_booking_ward(training, test, *, clusters):
    """Fit Ward and assign new bookings to the nearest fitted group center."""
    labels = AgglomerativeClustering(n_clusters=clusters, linkage="ward").fit_predict(training)
    groups = np.unique(labels)
    centers = np.stack([training[labels == group].mean(axis=0) for group in groups])
    return labels, groups[pairwise_distances_argmin(test, centers)]


def make_gmm(config: dict[str, Any]) -> GaussianMixture:
    """Return an unfitted Gaussian mixture model with the supplied settings."""
    defaults = {"n_components": 3, "covariance_type": "diag", "random_state": 42}
    return GaussianMixture(**(defaults | config))


def fit_gmm(
    X: Any, config: dict[str, Any]
) -> tuple[GaussianMixture, np.ndarray, np.ndarray]:
    """Return fitted GMM, aligned labels, and membership probabilities."""
    model = make_gmm(config)
    model.fit(X)
    probabilities = model.predict_proba(X)
    return model, probabilities.argmax(axis=1), probabilities


GMM_BASELINE_CONFIG = {
    "n_components": 3,
    "covariance_type": "full",
    "random_state": 42,
    "max_iter": 100,
    "n_init": 1,
}


def fit_component_model(
    training, components, *, reg_covar=None, covariance_type="full",
    max_iter=100, n_init=1, random_state=42,
):
    """Fit a fresh model with baseline settings and time only the fit."""
    settings = GMM_BASELINE_CONFIG | {
        "n_components": components, "covariance_type": covariance_type,
        "max_iter": max_iter, "n_init": n_init, "random_state": random_state,
    }
    if reg_covar is not None:
        settings["reg_covar"] = reg_covar
    model = make_gmm(settings)
    start = perf_counter()
    model.fit(training)
    return model, perf_counter() - start


# Shared explanation-tree helpers

NUMERIC = ["LeadTime", "TotalNights", "TotalGuests"]
DISPLAY_NAMES = {
    "LeadTime": "Days booked ahead",
    "TotalNights": "Nights",
    "TotalGuests": "Guests",
}

def fit_surrogate_tree(bookings, labels, *, max_depth=6, min_samples_leaf=25, random_state=42):
    """Fit a small tree using unscaled booking counts and nominal country indicators."""
    encoder = OneHotEncoder(
        min_frequency=0.01, handle_unknown="infrequent_if_exist", sparse_output=False,
    )
    encoder.fit(bookings[["Country"]])
    inputs = surrogate_inputs(bookings, encoder)
    tree = DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state,
    )
    tree.fit(inputs, np.asarray(labels))
    return tree, encoder


def surrogate_inputs(bookings, encoder):
    countries = encoder.transform(bookings[["Country"]])
    country_columns = pd.DataFrame(
        countries, columns=encoder.get_feature_names_out(["Country"]), index=bookings.index,
    )
    return pd.concat([bookings[NUMERIC], country_columns], axis=1)


def surrogate_fidelity(bookings, labels, tree, encoder):
    """Measure how well the tree copies the supplied GMM labels."""
    predictions = tree.predict(surrogate_inputs(bookings, encoder))
    return (
        accuracy_score(labels, predictions),
        f1_score(labels, predictions, average="macro", zero_division=0),
    )


def explain_tree_row(bookings, tree, encoder):
    """Return the tree label and exact branch path for one booking."""
    inputs = surrogate_inputs(bookings, encoder)
    return explain_tree_path(inputs, tree, booking_condition)


def booking_condition(feature, value, threshold, go_left):
    if feature.startswith("Country_"):
        country = feature.removeprefix("Country_")
        if country == "infrequent_sklearn":
            operator = "is outside" if go_left else "is in"
            return f"Country {operator} the pooled rare-country category"
        operator = "!=" if go_left else "="
        return f"Country {operator} {country}"
    operator = "<=" if go_left else ">"
    return f"{DISPLAY_NAMES[feature]} {value:g} {operator} {threshold:g}"


def explain_tree_path(inputs, tree, format_condition):
    """Follow the fitted classifier for a row and report each decision."""
    features = inputs.columns
    row = inputs.iloc[0]
    tree_nodes = tree.tree_
    node = 0
    conditions = []
    while tree_nodes.children_left[node] != tree_nodes.children_right[node]:
        feature = features[tree_nodes.feature[node]]
        threshold = tree_nodes.threshold[node]
        # Scikit-learn evaluates split inputs in float32.
        value = float(np.float32(row[feature]))
        go_left = value <= threshold
        conditions.append(format_condition(feature, value, threshold, go_left))
        node = tree_nodes.children_left[node] if go_left else tree_nodes.children_right[node]

    proportions = tree.predict_proba(inputs)[0]
    return {
        "cluster": int(tree.predict(inputs)[0]),
        "leaf_purity": float(proportions.max()),
        "leaf_samples": int(tree_nodes.n_node_samples[node]),
        "conditions": conditions,
    }
