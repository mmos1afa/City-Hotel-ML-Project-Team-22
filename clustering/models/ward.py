"""Fit tuned Ward and forecast booking pickup for an arrival week."""

from math import ceil

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

from clustering.evaluation import pace_profile
from clustering.features import PREFIX, WeekInput, build_weeks, parse_week, parse_week_date
from clustering.models import explain_tree_path
from clustering.preprocessing import (
    GMM_DATA_PATH, TEST_START, lookback, pre_2017_weeks, season_coordinates, seasonal_ward_matrices,
)
from clustering.tuning import FINAL_WARD_SEASON_WEIGHT, WEEKLY_WARD_CLUSTERS

MIN_HISTORY = 28
MIN_GROUP = 4
GROUPS = {1: "Very quiet", 2: "Builds up from a low count", 3: "Busy early"}
GROUP_NAMES = {
    2: {1: "Lower early booking count", 2: "Busy early"},
    3: GROUPS,
}
TREE_FEATURE_NAMES = {
    "active_90": "Active bookings 90 days out",
    "active_60": "Active bookings 60 days out",
    "active_30": "Active bookings 30 days out",
    "season_sin": "Season (sine)",
    "season_cos": "Season (cosine)",
}


def fit_ward_groups(full, history, clusters, linkage="ward"):
    """Fit Ward and rank the main groups by their typical week-start backlog."""
    model = AgglomerativeClustering(
        n_clusters=clusters, linkage=linkage, compute_full_tree=True,
    ).fit(full)
    labels = model.labels_
    ordered = sorted(np.unique(labels), key=lambda label: history.active_0[labels == label].median())
    return model, [np.flatnonzero(labels == label) for label in ordered]


def match_ward(history, incoming, *, inspect_children=False, season_weight=FINAL_WARD_SEASON_WEIGHT,
               clusters=WEEKLY_WARD_CLUSTERS, linkage="ward"):
    full, visible, current = seasonal_ward_matrices(
        history, incoming, season_weight=season_weight,
    )
    model, group_positions = fit_ward_groups(full, history, clusters, linkage)
    distances = {
        rank: float(np.linalg.norm(visible[positions].mean(axis=0) - current[0]))
        for rank, positions in enumerate(group_positions, 1) if len(positions) >= MIN_GROUP
    }
    group = min(distances, key=distances.__getitem__)
    positions = group_positions[group - 1]
    children = []
    if inspect_children:
        children = split_branch(model.children_, history, positions, visible, current[0])
    return group, distances, history.iloc[positions], children


def split_branch(merges, history, positions, visible, incoming):
    nodes = {i: [i] for i in range(len(history))}
    selected = set(positions)
    for node, (left, right) in enumerate(merges, len(history)):
        nodes[node] = nodes[left] + nodes[right]
        if set(nodes[node]) == selected:
            if min(len(nodes[left]), len(nodes[right])) < MIN_GROUP:
                return []
            # Display the lower-backlog child first, regardless of internal node numbering.
            children = sorted((nodes[left], nodes[right]),
                              key=lambda child: history.active_30.iloc[child].median())
            return [
                (history.iloc[child], float(np.linalg.norm(visible[child].mean(axis=0) - incoming)))
                for child in children
            ]
    return []


def tree_inputs(weeks):
    features = weeks[PREFIX].copy()
    features["season_sin"], features["season_cos"] = season_coordinates(weeks.week).T
    return features


def format_week_condition(feature, value, threshold, go_left):
    operator = "<=" if go_left else ">"
    return f"{TREE_FEATURE_NAMES[feature]} ({value:.3g}) {operator} {threshold:.3g}"


def explain_ward_with_tree(history, incoming, *, clusters=WEEKLY_WARD_CLUSTERS,
                           season_weight=FINAL_WARD_SEASON_WEIGHT):
    """Learn to copy historical 30-day Ward decisions, then grade on later decisions."""
    inputs, targets = [], []
    for row in history.itertuples(index=False):
        earlier = lookback(history, row, 30)
        if len(earlier) >= MIN_HISTORY:
            frame = history.loc[history.week.eq(row.week), ["week", *PREFIX]]
            rank, _, _, _ = match_ward(earlier, frame, clusters=clusters, season_weight=season_weight)
            targets.append(rank)
            inputs.append(frame)
    if not inputs:
        return None

    x = tree_inputs(pd.concat(inputs, ignore_index=True))
    y = np.asarray(targets)
    holdout = ceil(.2 * len(y)) if len(y) >= 10 else 0
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=42)
    if holdout:
        tree.fit(x.iloc[:-holdout], y[:-holdout])
        predictions = tree.predict(x.iloc[-holdout:])
        agreement = accuracy_score(y[-holdout:], predictions)
        macro_f1 = f1_score(y[-holdout:], predictions, average="macro", zero_division=0)

    tree.fit(x, y)
    details = explain_tree_path(tree_inputs(incoming), tree, format_week_condition)
    details.update(
        holdout_weeks=holdout, holdout_agreement=agreement if holdout else None,
        holdout_macro_f1=macro_f1 if holdout else None,
        rules=export_text(tree, feature_names=list(TREE_FEATURE_NAMES)),
    )
    return details


def predict_week(week, historical_weeks, *, target=None, explain=True, clusters=WEEKLY_WARD_CLUSTERS,
                 season_weight=FINAL_WARD_SEASON_WEIGHT):
    """Return the evaluated 30-day estimate plus optional subgroup-based follow-up."""
    if target is not None and target < 0:
        raise ValueError("The booking target must be nonnegative.")
    history = lookback(historical_weeks, week, 30).sort_values("week")
    if len(history) < MIN_HISTORY:
        raise ValueError(f"Need at least {MIN_HISTORY} finished historical weeks by the 30-day cutoff.")
    incoming = week.as_frame()
    rank, distances, parent, children = match_ward(
        history, incoming, inspect_children=True, clusters=clusters, season_weight=season_weight,
    )
    parent_profile = pace_profile(parent)
    subgroups = [
        {"subgroup": index, "distance": distance, **pace_profile(rows)}
        for index, (rows, distance) in enumerate(children, 1)
    ]
    subgroup = min(subgroups, key=lambda child: child["distance"], default=None)
    details = {
        "week": week.week, "history_weeks": len(history), "group": rank,
        "last_history_available": history.available.max(),
        "distances": distances, "group_profile": parent_profile, "subgroups": subgroups,
        "subgroup": subgroup, "forecast": max(0., week.active_30 + parent_profile["typical_gain_after_30"]),
        "tree": explain_ward_with_tree(
            history, incoming, clusters=clusters, season_weight=season_weight,
        ) if explain else None,
        "followup": None,
    }
    if week.active_14 is not None:
        reference = subgroup or parent_profile
        observed_gain = week.active_14 - week.active_30
        typical_gain = reference["typical_gain_to_14"]
        estimate = max(0., week.active_14 + reference["typical_gain_after_14"])
        if target is None:
            status = ("Investigate the slowdown. Booking growth is below the historical reference."
                      if observed_gain < typical_gain
                      else "Wait and monitor. Booking growth is at or above the historical reference.")
        elif estimate < target and observed_gain < typical_gain:
            status = "Investigate the slowdown and consider whether a discount is warranted."
        elif estimate < target:
            status = "Review the target gap. Booking growth is at or above the typical pace."
        else:
            status = "Wait and monitor. The follow-up estimate reaches the target."
        details["followup"] = {
            "actual_gain": observed_gain, "typical_gain": typical_gain,
            "estimate": estimate, "target": target, "status": status,
        }
    return details


def replay_week(value, history):
    monday = parse_week_date(value)
    selected = history.loc[history.week.eq(monday)]
    if selected.empty:
        raise ValueError("That Monday is unavailable as a complete arrival week in the CSV.")
    row = selected.iloc[0]
    week = WeekInput(monday, *(int(row[f"active_{day}"]) for day in (90, 60, 30, 14)))
    return week, int(row.completed)


def predict_week_csv(rows, *, target=None, data_path=GMM_DATA_PATH, clusters=WEEKLY_WARD_CLUSTERS):
    """Accept weekly counts or reconstruct them from reservation-level records."""
    fields = ["week", *PREFIX, "active_14"]
    if "week" in rows:
        missing = [field for field in fields[:-1] if field not in rows]
        if missing:
            raise ValueError("Missing weekly CSV fields: " + ", ".join(missing))
        counts = rows.copy()
        counts["week"] = counts.week.map(
            lambda value: value if isinstance(value, pd.Timestamp) else parse_week_date(str(value))
        )
    else:
        try:
            counts, _ = build_weeks(rows, observed_weeks_only=True)
        except KeyError as error:
            raise ValueError(f"The reservation CSV is missing required columns: {error}") from error
    counts = counts.loc[counts.week.ge(TEST_START)].sort_values("week")
    if counts.empty:
        raise ValueError("The CSV has no arrival weeks from 2017 onward.")
    if counts.week.duplicated().any():
        raise ValueError("Enter one row per arrival Monday in a weekly counts CSV.")
    history = pre_2017_weeks(build_weeks(data_path)[0])
    forecasts = []
    for row in counts.to_dict("records"):
        values = [row[name] for name in PREFIX]
        if pd.notna(row.get("active_14")):
            values.append(row["active_14"])
        counts_at_cutoffs = [float(value) for value in values]
        if any(not value.is_integer() for value in counts_at_cutoffs):
            raise ValueError("Weekly booking counts must be whole numbers.")
        week = WeekInput(row["week"], *(int(value) for value in counts_at_cutoffs))
        result = predict_week(week, history, target=target, clusters=clusters)
        followup = result["followup"] or {}
        subgroup = result["subgroup"]
        tree = result["tree"]
        forecasts.append({
            **week.as_frame().iloc[0].to_dict(), "active_14": week.active_14,
            "group": GROUP_NAMES[clusters][result["group"]],
            "subgroup": f'{result["group"]}.{subgroup["subgroup"]}' if subgroup else None,
            "forecast_30": result["forecast"], "estimate_14": followup.get("estimate"),
            "target": target, "pace_advice": followup.get("status"),
            "tree_group": GROUP_NAMES[clusters][tree["cluster"]] if tree else None,
            "tree_agrees": tree["cluster"] == result["group"] if tree else None,
            "completed_in_csv": row.get("completed"),
        })
    return pd.DataFrame(forecasts)


def run_week_prediction(*, row=None, replay=None, target=None, rules_path=None, data_path=GMM_DATA_PATH,
                        clusters=WEEKLY_WARD_CLUSTERS, require_followup=False):
    if replay is None and not row:
        print("Enter arrival Monday, active bookings at 90, 60 and 30 days, then optional 14-day count.")
        print("Example  2017-04-17,182,267,306,307")
        try:
            row = input("Arrival week > ")
        except EOFError as error:
            raise ValueError("Enter a week row or pass it after --predict-week.") from error

    if replay is None:
        week, actual = parse_week(row, require_followup=require_followup), None
    history, _ = build_weeks(data_path)
    if replay is not None:
        week, actual = replay_week(replay, history)
    result = predict_week(week, pre_2017_weeks(history), target=target, clusters=clusters)
    group_names = GROUP_NAMES[clusters]
    print(f"Arrival week                 {week.week.date()}")
    print("\n30-day group selection")
    print(f"Active bookings (90/60/30)   {week.active_90} / {week.active_60} / {week.active_30}")
    print(f"Finished historical weeks    {result['history_weeks']}")
    print(f"Ward group                   {result['group']} ({group_names[result['group']]})")
    for rank, distance in result["distances"].items():
        print(f"  Distance to group {rank}       {distance:.2f}")
    print(f"30-day forecast              {result['forecast']:g} completed bookings")
    if target is not None:
        print(f"Hotel target                 {target:g} completed bookings")
    tree = result["tree"]
    if tree is None:
        print("\nExplanation tree             More historical 30-day decisions are needed.")
    else:
        print(f"Explanation tree group      {tree['cluster']} ({group_names[tree['cluster']]})")
        print("Groups agree                 " + ("Yes" if tree["cluster"] == result["group"] else
                                                     "No (forecast uses Ward)"))
        print("\nDecision tree path")
        for rule in tree["conditions"] or ["Root leaf"]:
            print(f"  - {rule}")
        print(f"Tree leaf                    {tree['leaf_samples']} weeks, {tree['leaf_purity']:.1%} in its reported group")
        if tree["holdout_weeks"]:
            print(
                f"Tree agreement               {tree['holdout_agreement']:.1%} on "
                f"{tree['holdout_weeks']} later historical decisions, macro F1 {tree['holdout_macro_f1']:.2f}"
            )
        if rules_path is not None:
            rules_path.parent.mkdir(parents=True, exist_ok=True)
            rules_path.write_text(tree["rules"], encoding="utf-8")
            print(f"Tree rules saved to          {rules_path}")

    followup = result["followup"]
    if followup is not None:
        print("\n14-day subgroup and pace check")
        if result["subgroup"]:
            print(f"Closest subgroup             {result['group']}.{result['subgroup']['subgroup']} (matched using day-30 inputs)")
            for child in result["subgroups"]:
                print(
                    f"  {result['group']}.{child['subgroup']}  {child['weeks']} past weeks, "
                    f"median active at 30/14 days {child['typical_30']:g}/{child['typical_14']:g}, "
                    f"median gain {child['typical_gain_to_14']:+g}"
                )
        else:
            print(f"Pace reference               Parent group (minimum {MIN_GROUP} weeks per child)")
        print(f"Active bookings              {week.active_14}")
        print(f"Gain since 30 days out       {followup['actual_gain']:+g} (historical median {followup['typical_gain']:+g})")
        print(f"Follow-up estimate           {followup['estimate']:g} completed bookings")
        print(f"Pace decision                {followup['status']}")
    if actual is not None:
        print(f"\nActual completed bookings   {actual} (historical replay)")
