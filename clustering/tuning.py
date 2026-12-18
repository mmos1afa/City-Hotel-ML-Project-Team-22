"""Fixed settings selected for the final hotel clustering demo."""

# Booking baselines
BASELINE_CLUSTERS = 5
BASELINE_SAMPLE_SIZE = 5000
BASELINE_FIT_SETTINGS = {"n_init": 5, "max_iter": 300, "random_state": 42}
BASELINE_PCA_VARIANCE = 0.90

# Tuned Gaussian Mixture Model
TUNED_GMM_CONFIG = {
    "n_components": 5, "covariance_type": "spherical", "reg_covar": 0.07892282979617302,
    "n_init": 5, "max_iter": 300, "random_state": 42,
}

TUNED_GMM_PREPROCESSING = {
    "numeric_weights": (0.8817481933551868, 0.879160586695335, 1.129721584282912),
    "country_weight": 1.0315233541983868,
    "timing_powers": (1.0236739091880847, 1.2226348152321946),
    "timing_iqr_multipliers": (3.311705252638213, 3.740081630506662),
}

# Weekly Agglomerative (Ward)
WEEKLY_WARD_CLUSTERS = 3
BASELINE_WARD_SEASON_WEIGHT = 1.0
FINAL_WARD_SEASON_WEIGHT = 0.95


def __getattr__(name):
    """Keep imports in older experiment scripts working."""
    if name.startswith("__"):
        raise AttributeError(name)
    from clustering import experiment_search

    return getattr(experiment_search, name)
