"""Compare Ward forecast alternatives with an explicit validation checkpoint."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from clustering.features import build_weeks
from clustering.preprocessing import (
    GMM_DATA_PATH, PROJECT_ROOT, TEST_START, lookback, pre_2017_weeks, seasonal_ward_matrices,
)
from clustering.tuning import FINAL_WARD_SEASON_WEIGHT

OUTPUT = PROJECT_ROOT / "outputs" / "clustering" / "ward_validation_redo"
CURRENT = ("full curves", 3, FINAL_WARD_SEASON_WEIGHT, "group median")
PICKUPS = ("group median", "closest 5", "closest 10", "half group + closest 5", "half group + closest 10")


def forecast_cohort(history_pool, weeks, configurations):
    rows = []
    trees = sorted({config[:3] for config in configurations})
    for index in weeks.index:
        upcoming = weeks.loc[[index]]
        week = upcoming.iloc[0]
        past = lookback(history_pool, week, 30)
        matrices = {}
        for geometry, groups, weight in trees:
            if weight not in matrices:
                matrices[weight] = seasonal_ward_matrices(past, upcoming, season_weight=weight)
            full, visible, incoming = matrices[weight]
            fit = full if geometry == "full curves" else visible
            labels = AgglomerativeClustering(n_clusters=groups, linkage="ward").fit_predict(fit)
            ranked = sorted(np.unique(labels), key=lambda label: past.active_0[labels == label].median())
            groups_by_position = [np.flatnonzero(labels == label) for label in ranked]
            viable = {rank: positions for rank, positions in enumerate(groups_by_position, 1)
                      if len(positions) >= 4}
            matched = min(viable, key=lambda rank: np.linalg.norm(
                visible[viable[rank]].mean(axis=0) - incoming[0],
            ))
            positions = viable[matched]
            distances = np.linalg.norm(visible[positions] - incoming[0], axis=1)
            residual = past.completed.to_numpy() - past.active_30.to_numpy()
            ranked_pickup = residual[positions[np.argsort(distances, kind="stable")]]
            median = np.median(ranked_pickup)
            nearest_5 = np.median(ranked_pickup[:5])
            nearest_10 = np.median(ranked_pickup[:10])
            pickups = (
                median, nearest_5, nearest_10, (median + nearest_5) / 2, (median + nearest_10) / 2,
            )
            for method, pickup in zip(PICKUPS, pickups):
                config = (geometry, groups, weight, method)
                if config not in configurations:
                    continue
                forecast = max(0., week.active_30 + pickup)
                rows.append(dict(
                    model=config, week=week.week, group=matched, actual=week.completed, predicted=forecast,
                    error=forecast - week.completed, smallest_history_group=min(map(len, groups_by_position)),
                    matched_history_weeks=len(positions), last_history_available=past.available.max(),
                ))
    return pd.DataFrame(rows)


def summarize(rows):
    return rows.assign(absolute_error=rows.error.abs()).groupby("model", sort=False).agg(
        weeks=("week", "size"), mae=("absolute_error", "mean"), bias=("error", "mean"),
        smallest_history_group=("smallest_history_group", "min"),
        used_groups=("group", lambda labels: int(labels.value_counts().ge(3).sum())),
    ).reset_index()


def main():
    weeks, _ = build_weeks(GMM_DATA_PATH)
    history = pre_2017_weeks(weeks)
    earlier = history.loc[history.week.ge("2016-05-02")]
    development, validation = earlier.iloc[:-11], earlier.iloc[-11:]
    test = weeks.loc[weeks.week.ge(TEST_START)]
    candidates = set(product(("full curves", "cutoff only"), (2, 3, 4), (.5, .95, 1.25), PICKUPS))
    screen = summarize(forecast_cohort(history, development, candidates))
    # Shortlist by the first block only. Settings remain fixed on validation and 2017.
    shortlist = set(screen.loc[screen.smallest_history_group.ge(4)].nsmallest(5, "mae").model)
    shortlist.add(CURRENT)
    dev = forecast_cohort(history, development, shortlist)
    val = forecast_cohort(history, validation, shortlist)
    checked = summarize(val)
    usable = summarize(pd.concat([dev, val], ignore_index=True))
    valid_candidates = set(usable.loc[(usable.smallest_history_group >= 4) & (usable.used_groups >= 2), "model"])
    current_mae = float(checked.loc[checked.model.map(lambda config: config == CURRENT), "mae"].iloc[0])
    passing = checked.loc[checked.model.isin(valid_candidates) & checked.mae.lt(current_mae)]
    winner = passing.nsmallest(1, "mae").iloc[0].model if len(passing) else CURRENT
    finalists = {CURRENT, winner}
    test_forecasts = forecast_cohort(history, test, finalists)
    test_scores = summarize(test_forecasts)
    test_shares = test_forecasts.groupby(["model", "group"], as_index=False).size()
    test_shares["share"] = test_shares["size"] / len(test)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "development_screen": screen, "validation": checked.assign(usable=checked.model.isin(valid_candidates)),
        "test_scores": test_scores, "test_forecasts": test_forecasts, "test_group_shares": test_shares,
    }
    for name, table in outputs.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    print("Development:", len(development), development.week.min().date(), development.week.max().date())
    print("Validation:", len(validation), validation.week.min().date(), validation.week.max().date())
    print("Selected before opening 2017:", winner)
    print("Validation\n", outputs["validation"].round(4).to_string(index=False))
    print("Test\n", test_scores.round(4).to_string(index=False))
    print("Test group shares\n", test_shares.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
