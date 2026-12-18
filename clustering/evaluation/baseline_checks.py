"""Check baseline settings on pre-2017 development data, then score finalists in 2017."""

from time import perf_counter

import numpy as np
import pandas as pd

from clustering.features import build_weeks
from clustering.preprocessing import lookback, pre_2017_weeks
from clustering.models.ward import MIN_HISTORY, match_ward
from clustering.evaluation import evaluate_cluster_geometry
from clustering.features import select_baseline_features
from clustering.models import GMM_BASELINE_CONFIG, make_gmm
from clustering.preprocessing import GMM_DATA_PATH, PROJECT_ROOT, TEST_START, build_baseline_preprocessor
from clustering.evaluation import median_pickup
from clustering.tuning import (
    BASELINE_CLUSTERS, BASELINE_FIT_SETTINGS, BASELINE_WARD_SEASON_WEIGHT,
    FINAL_WARD_SEASON_WEIGHT, WEEKLY_WARD_CLUSTERS,
)

OUTPUT = PROJECT_ROOT / "outputs" / "clustering" / "baseline_checks"
GMM_DEFAULT = {
    **GMM_BASELINE_CONFIG, **BASELINE_FIT_SETTINGS, "n_components": BASELINE_CLUSTERS,
    "reg_covar": 1e-6,
}
WARD_DEFAULT = {
    "clusters": WEEKLY_WARD_CLUSTERS, "linkage": "ward", "season_weight": BASELINE_WARD_SEASON_WEIGHT,
}


def score_gmm(config, training, evaluation):
    transformer = build_baseline_preprocessor()
    train = transformer.fit_transform(select_baseline_features(training))
    test = transformer.transform(select_baseline_features(evaluation))
    sample = np.random.default_rng(42).choice(len(test), min(5000, len(test)), replace=False)
    start = perf_counter()
    model = make_gmm(config).fit(train)
    seconds = perf_counter() - start
    labels = model.predict(test)
    sizes = np.bincount(labels, minlength=config["n_components"])
    return dict(
        **config, converged=model.converged_, iterations=model.n_iter_, seconds=seconds,
        smallest_share=sizes.min() / len(test), largest_share=sizes.max() / len(test),
        training_rows=len(train), evaluation_rows=len(test),
        **evaluate_cluster_geometry(test[sample], labels[sample]),
    )


def compare_gmm():
    bookings = pd.read_csv(GMM_DATA_PATH)
    arrival = pd.to_datetime(
        bookings.ArrivalDateYear.astype(str) + " " + bookings.ArrivalDateMonth.str.strip() + " "
        + bookings.ArrivalDateDayOfMonth.astype(str), format="%Y %B %d",
    )
    development_start = pd.Timestamp("2016-07-01")
    train = bookings.loc[arrival.lt(development_start)]
    development = bookings.loc[arrival.ge(development_start) & arrival.lt(TEST_START)]
    variants = {
        "GMM baseline": {},
        **{f"{k} components": {"n_components": k} for k in (3, 4, 6, 7)},
        **{cov: {"covariance_type": cov} for cov in ("diag", "tied", "spherical")},
        "Regularization 0.001": {"reg_covar": 0.001},
        "Regularization 0.01": {"reg_covar": 0.01},
        "One start": {"n_init": 1},
        "100 iterations": {"max_iter": 100},
        "Seed 7 (stability check)": {"random_state": 7},
    }
    configs = {name: GMM_DEFAULT | changes for name, changes in variants.items()}
    screen = pd.DataFrame([
        {"model": name, **score_gmm(config, train, development)} for name, config in configs.items()
    ])
    eligible = screen.loc[screen.converged & screen.smallest_share.ge(.05)
                          & screen["model"].ne("Seed 7 (stability check)")]
    winner = eligible.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]["model"]
    # The 2017 cohort is opened only after the development choice is fixed.
    train = bookings.loc[arrival.lt(TEST_START)]
    test = bookings.loc[arrival.ge(TEST_START)]
    results = pd.DataFrame([
        {"model": name, **score_gmm(configs[name], train, test)}
        for name in dict.fromkeys(("GMM baseline", winner))
    ])
    return screen, results, winner


def score_ward(config, weeks, cohort):
    rows = []
    for index in cohort.index:
        incoming = cohort.loc[[index]]
        week = incoming.iloc[0]
        history = lookback(weeks, week, 30)
        if len(history) < MIN_HISTORY:
            continue
        group, distances, matched, _ = match_ward(history, incoming, **config)
        pickup = median_pickup(matched, 30)
        error = max(0., week.active_30 + pickup) - week.completed
        rows.append({"group": group, "viable_groups": len(distances), "error": error})
    results = pd.DataFrame(rows)
    return dict(
        **config, weeks=len(results), mae=results.error.abs().mean(), bias=results.error.mean(),
        min_viable_groups=results.viable_groups.min(),
        frequently_assigned_groups=int(results.group.value_counts().ge(3).sum()),
    )


def compare_ward():
    weeks, _ = build_weeks(GMM_DATA_PATH)
    training = pre_2017_weeks(weeks)
    development = training.loc[training.week.ge("2016-05-02")]
    variants = {
        "Ward baseline": {},
        **{f"{k} groups": {"clusters": k} for k in (2, 4, 5, 6)},
        **{link: {"linkage": link} for link in ("single", "average", "complete")},
        **{f"Season {weight:g}": {"season_weight": weight} for weight in (0., .5, 1.25, 1.5)},
        "Selected Ward": {"season_weight": FINAL_WARD_SEASON_WEIGHT},
    }
    configs = {name: WARD_DEFAULT | changes for name, changes in variants.items()}
    screen = pd.DataFrame([
        {"model": name, **score_ward(config, training, development)} for name, config in configs.items()
    ])
    eligible = screen.loc[screen.min_viable_groups.eq(screen.clusters)
                          & screen.frequently_assigned_groups.ge(2)]
    winner = eligible.sort_values("mae").iloc[0]["model"]
    test = weeks.loc[weeks.week.ge(TEST_START)]
    results = pd.DataFrame([
        {"model": name, **score_ward(configs[name], training, test)}
        for name in dict.fromkeys(("Ward baseline", "Selected Ward", winner))
    ])
    return screen, results, winner


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=("gmm", "ward"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, run in (("gmm", compare_gmm), ("ward", compare_ward)):
        if args.model is not None and args.model != name:
            continue
        development, test, winner = run()
        development.to_csv(OUTPUT / f"{name}_development.csv", index=False)
        test.to_csv(OUTPUT / f"{name}_2017.csv", index=False)
        print(f"{name.upper()} development choice: {winner}", flush=True)
        print(test.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
