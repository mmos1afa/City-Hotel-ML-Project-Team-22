"""Run the model comparisons, measure performance, and profile groups."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn import config_context
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, f1_score, silhouette_samples, silhouette_score

from clustering.features import (
    BASELINE_BINARY_FEATURES, BASELINE_CATEGORICAL_FEATURES, BASELINE_NUMERIC_FEATURES,
    baseline_inputs, build_weeks, gmm_inputs, select_baseline_features, WeekInput,
)
from clustering.models import GMM_BASELINE_CONFIG, fit_booking_ward, make_gmm
from clustering.preprocessing import (
    GMM_DATA_PATH, TEST_START, build_baseline_preprocessor,
    gmm_search_spaces, load_gmm_selected_evaluation_profiles, lookback,
    pre_2017_weeks, seasonal_ward_matrices,
)
from clustering.tuning import (
    BASELINE_CLUSTERS, BASELINE_FIT_SETTINGS, BASELINE_PCA_VARIANCE, BASELINE_SAMPLE_SIZE,
    BASELINE_WARD_SEASON_WEIGHT, FINAL_WARD_SEASON_WEIGHT,
)


# Evaluation commands

def run_baselines(test_bookings=None, *, with_pca=True):
    """Run the matched booking baselines on separate training and test rows."""
    return _run_booking_comparison(test_bookings=test_bookings, project_only=True, with_pca=with_pca)


def evaluate_tuned_gmm():
    """Test the tuned GMM in its original scoring space and the shared baseline space."""
    from clustering.models.gmm import fit_tuned_gmm

    bookings = pd.read_csv(GMM_DATA_PATH)
    before_2017 = bookings.ArrivalDateYear.lt(TEST_START.year)
    training, test = bookings.loc[before_2017], bookings.loc[~before_2017]
    fitted = fit_tuned_gmm(entries=gmm_inputs(test))
    if not fitted["metrics"]["model_converged"]:
        raise ValueError("The selected GMM did not converge.")
    decisions = fitted["prediction_rows"].set_axis(test.index)
    name = "Tuned GMM"
    labels = decisions["cluster"].to_numpy()

    reference_train = training.sample(n=min(BASELINE_SAMPLE_SIZE, len(training)), random_state=42).sort_index()
    preprocessor = build_baseline_preprocessor().fit(select_baseline_features(reference_train))
    test_features = select_baseline_features(test)
    reference_test = preprocessor.transform(test_features)
    sample = np.random.default_rng(42).choice(len(test), min(BASELINE_SAMPLE_SIZE, len(test)), replace=False)
    fit_details = {
        "model": name, "groups": len(fitted["names"]), "training_bookings": len(training),
        "fit_seconds": fitted["metrics"]["fit_seconds"],
    }
    original_training, early_2017, later_2017 = load_gmm_selected_evaluation_profiles(
        GMM_DATA_PATH, extra_categories=("ReservedRoomType", "Meal"),
    )
    scores = []
    for period, cohort in (("Jan-Apr 2017", early_2017), ("May-Aug 2017", later_2017)):
        _, mixed = gmm_search_spaces(original_training, cohort)
        period_decisions = decisions.loc[cohort["_source_index"]]
        scores.append({
            **fit_details, "scoring_space": "Original GMM mixed features", "test_period": period,
            "test_bookings": len(cohort), "scored_bookings": len(cohort),
            **evaluate_cluster_geometry(mixed, period_decisions["cluster"].to_numpy()),
            **gmm_tree_scores(period_decisions),
        })
    scores.append({
        **fit_details, "scoring_space": "Shared booking baseline", "test_period": "Jan-Aug 2017",
        "test_bookings": len(test), "scored_bookings": len(sample),
        **evaluate_cluster_geometry(reference_test[sample], labels[sample]),
        **gmm_tree_scores(decisions),
    })
    profiles = booking_profiles(test_features, labels).assign(model=name)
    profiles["profile"] = profiles["cluster"].map(fitted["names"])
    outcomes = decisions.assign(canceled=test["IsCanceled"]).groupby("cluster").agg(
        canceled_bookings=("canceled", "sum"), borderline_bookings=("borderline", "sum"),
        tree_agreements=("tree_matches", "sum"),
    )
    profiles = profiles.join(outcomes, on="cluster")
    profiles["cancellation_rate_pct"] = profiles["canceled_bookings"] / profiles["count"] * 100
    return pd.DataFrame(scores), profiles


def gmm_tree_scores(decisions):
    """Measure the final GMM surrogate's agreement on a held-out cohort."""
    return {
        "tree_test_bookings": len(decisions),
        "tree_agreements": int(decisions["tree_matches"].sum()),
        "tree_agreement_pct": float(decisions["tree_matches"].mean() * 100),
        "tree_macro_f1": float(f1_score(decisions["cluster"], decisions["tree_cluster"], average="macro")),
    }


def compare_ward_models(*, include_tree=False):
    """Replay 2017 forecasts using only pre-2017 outcomes known at the cutoff."""
    from clustering.models.ward import MIN_HISTORY, predict_week

    weeks, _ = build_weeks(GMM_DATA_PATH)
    training = pre_2017_weeks(weeks)
    rows = []
    for row in weeks.loc[weeks.week.ge(TEST_START)].itertuples(index=False):
        if len(lookback(training, row, 30)) < MIN_HISTORY:
            continue
        week = WeekInput(row.week, row.active_90, row.active_60, row.active_30, row.active_14)
        for model, weight in (
            ("Ward baseline", BASELINE_WARD_SEASON_WEIGHT),
            ("Tuned Ward", FINAL_WARD_SEASON_WEIGHT),
        ):
            result = predict_week(
                week, training, explain=include_tree and weight == FINAL_WARD_SEASON_WEIGHT,
                season_weight=weight,
            )
            forecast = result["forecast"]
            followup = result["followup"]
            estimate_14 = followup["estimate"]
            child = result["subgroup"]
            tree = result["tree"]
            rows.append({
                "model": model, "week": week.week, "season_weight": weight, "group": result["group"],
                "active_30": week.active_30, "active_14": week.active_14,
                "training_weeks": result["history_weeks"],
                "last_training_available": result["last_history_available"],
                "forecast": forecast, "actual": row.completed, "error": forecast - row.completed,
                "subgroup": f'{result["group"]}.{child["subgroup"]}' if child else None,
                "estimate_14": estimate_14, "error_14": estimate_14 - row.completed,
                "observed_gain_to_14": followup["actual_gain"], "typical_gain_to_14": followup["typical_gain"],
                "pace_advice": followup["status"],
                "tree_group": tree["cluster"] if tree else None,
                "tree_agrees": tree["cluster"] == result["group"] if tree else None,
            })
    forecasts = pd.DataFrame(rows)
    scores = forecasts.assign(
        absolute_error=forecasts.error.abs(), absolute_error_14=forecasts.error_14.abs(),
    ).groupby(
        ["model", "season_weight"], sort=False, as_index=False,
    ).agg(weeks=("week", "size"), mae=("absolute_error", "mean"), bias=("error", "mean"),
          mae_14=("absolute_error_14", "mean"), bias_14=("error_14", "mean"),
          tree_test_weeks=("tree_agrees", "count"),
          tree_agreements=("tree_agrees", lambda values: int(values.eq(True).sum())))
    tested = scores["tree_test_weeks"].replace(0, np.nan)
    scores["tree_agreement_pct"] = scores["tree_agreements"] / tested * 100
    return scores, forecasts


def ward_historical_profiles():
    """Describe the tuned three-group tree and its usable historical children."""
    from clustering.models.ward import GROUPS, fit_ward_groups, split_branch
    from clustering.tuning import WEEKLY_WARD_CLUSTERS

    weeks, _ = build_weeks(GMM_DATA_PATH)
    past = pre_2017_weeks(weeks)
    full, visible, current = seasonal_ward_matrices(
        past, past.iloc[:1], season_weight=FINAL_WARD_SEASON_WEIGHT,
    )
    tree, group_positions = fit_ward_groups(full, past, WEEKLY_WARD_CLUSTERS)
    rows = []
    for group, positions in enumerate(group_positions, 1):
        branches = split_branch(tree.children_, past, positions, visible, current[0])
        children = [(f"{group}.{i}", weeks) for i, (weeks, _) in enumerate(branches, 1)]
        for subgroup, history in [(None, past.iloc[positions]), *children]:
            rows.append({
                "group": group, "group_name": GROUPS[group], "subgroup": subgroup,
                "historical_share_pct": len(history) / len(past) * 100,
                "typical_0": history["active_0"].median(),
                "typical_completed": history["completed"].median(),
                **pace_profile(history),
            })
    return pd.DataFrame(rows)


def markdown_table(headings, rows):
    """Format report rows without a separate table-rendering dependency."""
    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *(line(row) for row in rows)])


def render_project_results(tables):
    """Turn the saved test and historical tables into a tutor-facing summary."""
    baselines = tables["booking_scores"]
    baseline_rows = []
    for (model, representation), group in baselines.groupby(["model", "representation"], sort=False):
        train, test = group.set_index("split").loc[["train", "test"]].itertuples()
        baseline_rows.append((
            model, representation, f"{train.common_silhouette:.4f}", f"{test.common_silhouette:.4f}",
            f"{test.common_davies_bouldin:.4f}", f"{test.common_negative_pct:.2f}%",
        ))
    gmm_scores = tables["tuned_gmm_scores"]
    gmm = tables["tuned_gmm_profiles"].sort_values("count", ascending=False)
    ward = tables["ward_scores"]
    forecasts = tables["tuned_ward_forecasts"]
    history = tables["tuned_ward_history_profiles"]
    subgroup_names = {
        "2.1": "Late pickup", "2.2": "Steady build",
        "3.1": "Busy early, then catches up", "3.2": "Busier earlier",
    }
    n_weeks = len(forecasts)
    tested = forecasts.loc[forecasts["tree_agrees"].notna()]
    ward_misses = []
    for model, rows in tables["ward_forecasts"].groupby("model", sort=False):
        for horizon, column in ((30, "error"), (14, "error_14")):
            errors = rows[column]
            absolute = errors.abs()
            ward_misses.append((
                model, horizon, f"{absolute.mean():.2f}", f"{errors.mean():+.2f}",
                f"{absolute.le(20).sum()}/{len(errors)} ({absolute.le(20).mean():.1%})",
                int(absolute.gt(40).sum()), f"{errors.gt(0).sum()} / {errors.lt(0).sum()} / {errors.eq(0).sum()}",
                f"{absolute.max():g}",
            ))
    group_rows = []
    for row in history.itertuples():
        matched = forecasts.loc[forecasts["group"].eq(row.group)]
        if pd.notna(row.subgroup):
            matched = matched.loc[matched["subgroup"].eq(row.subgroup)]
        count = len(matched)
        group_rows.append((
            f"{row.group} · {row.group_name}" if pd.isna(row.subgroup)
            else f"↳ {row.subgroup} · {subgroup_names[row.subgroup]}",
            f"{row.weeks} ({row.historical_share_pct:.1f}%)",
            f"{row.typical_30:g} → {row.typical_14:g} → {row.typical_0:g}",
            f"{row.typical_completed:g}", f"{count} ({count / n_weeks:.1%})",
            f"{matched['error_14'].abs().mean():.2f}" if count else "—",
        ))
    agreement_rows = []
    for agrees, rows in tested.groupby("tree_agrees", sort=False):
        agreement_rows.append((
            "Agree" if agrees else "Disagree", len(rows), f"{len(rows) / len(tested):.1%}",
            f"{rows['error'].abs().mean():.2f}", f"{rows['error_14'].abs().mean():.2f}",
        ))

    sections = [
        "# City Hotel held-out results",
        "Booking models were fitted on pre-2017 arrivals. Weekly forecasts used only finished "
        "historical weeks available at the 30-day cutoff. The booking baselines cluster "
        "reservations. The weekly Ward models cluster arrival weeks.",
        "## Booking baselines with matched preprocessing",
        "Both algorithms use the same 5,000 historical bookings, shared numeric scaling, binary flags, "
        "and one-hot encoding. The test columns use the same 5,000 test bookings and the same "
        "feature distances. Ward without fitting PCA achieved the highest shared-space test silhouette "
        "among these baseline runs.",
        markdown_table(
            ["Model", "Fitting inputs", "Train silhouette", "Test silhouette", "Test Davies–Bouldin",
             "Negative silhouette"], baseline_rows,
        ),
        "## Tuned GMM on 2017 bookings",
        markdown_table(
            ["Period", "Scoring space", "Rows scored", "Silhouette", "Tree matches", "Tree agreement", "Tree macro F1"],
            ((row.test_period, row.scoring_space, f"{row.scored_bookings:,}", f"{row.silhouette:.4f}",
              f"{row.tree_agreements:,}/{row.tree_test_bookings:,}", f"{row.tree_agreement_pct:.2f}%",
              f"{row.tree_macro_f1:.3f}") for row in gmm_scores.itertuples()),
        ),
        "The shared-space geometry uses the 5,000-booking comparison sample. The tree agreement in "
        "that row uses the full January–August cohort. Membership and tree agreement refer to "
        "cluster assignment. A booking is borderline when its top two membership scores differ by "
        "at most 20 percentage points. The cancellation columns below use observed outcomes after assignment.",
        markdown_table(
            ["GMM profile", "Bookings", "Share", "Median days / nights / guests", "Canceled", "Cancellation rate",
             "Borderline", "Tree agreement"],
            ((row.profile, f"{row.count:,}", f"{row.percentage:.1f}%",
              f"{row.LeadTime:g} / {row.TotalNights:g} / {row.TotalGuests:g}",
              f"{row.canceled_bookings:,}", f"{row.cancellation_rate_pct:.1f}%",
              f"{row.borderline_bookings:,} ({row.borderline_bookings / row.count:.1%})",
              f"{row.tree_agreements / row.count:.1%}") for row in gmm.itertuples()),
        ),
        "## Weekly Ward forecast misses",
        markdown_table(
            ["Model", "Season weight", "Weeks tested", "30-day average miss", "14-day average miss"],
            ((row.model, f"{row.season_weight:.2f}", row.weeks, f"{row.mae:.2f}", f"{row.mae_14:.2f}")
             for row in ward.itertuples()),
        ),
        markdown_table(
            ["Model", "Days out", "Average miss", "Average signed error", "Within 20 bookings",
             "Over 40", "High / low / exact", "Largest miss"], ward_misses,
        ),
        "Average miss is mean absolute error in completed bookings. Positive signed error means "
        "overprediction. The two settings tied at 30 days, and the baseline was slightly closer at "
        "14 days on these test weeks.",
        "## Tuned Ward groups and subgroups",
        markdown_table(
            ["Historical branch", "Historical weeks", "Median active at 30 → 14 → 0 days",
             "Median completed", "Test assignments", "14-day average miss"], group_rows,
        ),
        "Historical percentages use all 76 training weeks. Test percentages use all 34 test weeks. "
        "Subgroup rows are part of their parent totals. The four quiet weeks established a historical "
        "pattern, with zero test matches and no measured test error for that branch.",
        "## Tuned Ward tree agreement",
        "The tree predicts the main Ward group at 30 days. The forecasts below still come from Ward "
        "and its subgroup pace calculation.",
        markdown_table(
            ["Tree versus Ward", "Test weeks", "Share of tested weeks", "30-day Ward average miss",
             "14-day Ward average miss"], agreement_rows,
        ),
        "## Week-by-week tuned Ward test",
        markdown_table(
            ["Arrival Monday", "Ward group", "Subgroup", "Tree group", "Agree", "Actual completed",
             "30-day forecast", "30-day signed miss", "14-day forecast", "14-day signed miss"],
            ((row.week.date(), row.group, row.subgroup or "—", int(row.tree_group)
              if pd.notna(row.tree_group) else "—", ("Yes" if row.tree_agrees else "No")
              if pd.notna(row.tree_agrees) else "—", row.actual, f"{row.forecast:g}",
              f"{row.error:+g}", f"{row.estimate_14:g}", f"{row.error_14:+g}") for row in forecasts.itertuples()),
        ),
        "The archive includes the selected GMM picture, the Ward dendrogram, and test charts for "
        "booking scores, cancellation and group percentages, and forecast errors.",
    ]
    return "\n\n".join(sections) + "\n"


# Fit and score the booking comparisons

def score_labels(reference, model_space, labels):
    if not 1 < len(np.unique(labels)) < len(labels):
        return np.full(len(labels), np.nan), np.full(len(labels), np.nan)
    with config_context(working_memory=64):
        common = silhouette_samples(reference, labels)
        native = common if model_space is reference else silhouette_samples(model_space, labels)
    return common, native


def fit_assignments(name, training, test):
    if name == "Ward":
        train_labels, test_labels = fit_booking_ward(training, test, clusters=BASELINE_CLUSTERS)
        return train_labels, test_labels, {}

    covariance = "spherical" if name == "GMM spherical" else "full"
    config = {
        **GMM_BASELINE_CONFIG, **BASELINE_FIT_SETTINGS,
        "n_components": BASELINE_CLUSTERS, "covariance_type": covariance,
    }
    model = make_gmm(config).fit(training)
    eigenvalues = np.linalg.eigvalsh(model.covariances_) if covariance == "full" else model.covariances_
    diagnostics = {
        "converged": model.converged_,
        "iterations": model.n_iter_,
        "covariance_directions_near_floor": int((eigenvalues <= 1.01 * model.reg_covar).sum()),
        "covariance_directions": eigenvalues.size,
        "median_test_membership": float(np.median(model.predict_proba(test).max(axis=1))),
    }
    return model.predict(training), model.predict(test), diagnostics


def _run_booking_comparison(*, test_bookings=None, project_only=False, with_pca=True):
    bookings = pd.read_csv(GMM_DATA_PATH)
    before_2017 = bookings.ArrivalDateYear.lt(TEST_START.year)
    history = select_baseline_features(bookings.loc[before_2017])
    test = (select_baseline_features(bookings.loc[~before_2017]) if test_bookings is None
            else baseline_inputs(test_bookings))
    train = history.sample(n=min(BASELINE_SAMPLE_SIZE, len(history)), random_state=42).sort_index()
    rng = np.random.default_rng(42)
    test_sample = rng.choice(len(test), min(BASELINE_SAMPLE_SIZE, len(test)), replace=False)
    scores, profiles, cluster_scores, diagnostics, projections, agreement, predictions = (
        [], [], [], [], [], [], []
    )
    methods = ("Ward", "GMM spherical") if project_only else ("GMM full", "Ward")
    if not project_only and with_pca:
        methods += ("GMM spherical",)
    cohorts = [("matched", train, slice(None), methods)]
    if not project_only:
        full_sample = np.random.default_rng(42).choice(
            len(history), min(BASELINE_SAMPLE_SIZE, len(history)), replace=False,
        )
        cohorts.append(("full training", history, full_sample, ("GMM full",)))

    for cohort, raw_train, train_sample, methods in cohorts:
        preprocessor = build_baseline_preprocessor()
        train_ref = preprocessor.fit_transform(raw_train)
        test_ref = preprocessor.transform(test)
        representations = [("no PCA", train_ref, test_ref)]
        if with_pca:
            pca = PCA(n_components=BASELINE_PCA_VARIANCE, svd_solver="full").fit(train_ref)
            representations.append(("PCA 90%", pca.transform(train_ref), pca.transform(test_ref)))
            projections.append(dict(
                cohort=cohort, inputs=train_ref.shape[1], components=pca.n_components_,
                variance_retained=pca.explained_variance_ratio_.sum(),
                first_two_variance=pca.explained_variance_ratio_[:2].sum(),
            ))
        for name in methods:
            test_assignments = {}
            for space, train_matrix, test_matrix in representations:
                train_labels, test_labels, fit = fit_assignments(name, train_matrix, test_matrix)
                tags = dict(model=name, cohort=cohort, representation=space)
                if fit:
                    diagnostics.append({**tags, **fit})
                predictions.append(pd.DataFrame({
                    "row": np.arange(1, len(test) + 1), "cluster": test_labels, **tags,
                }))
                test_assignments[space] = test_labels
                for split, raw, reference, native, labels, sample in (
                    ("train", raw_train, train_ref, train_matrix, train_labels, train_sample),
                    ("test", test, test_ref, test_matrix, test_labels, test_sample),
                ):
                    ref_sample = reference[sample]
                    native_sample = ref_sample if native is reference else native[sample]
                    sample_labels = labels[sample]
                    common, in_space = score_labels(ref_sample, native_sample, sample_labels)
                    tags_split = {**tags, "split": split}
                    scores.append({
                        **tags_split, "fitted_bookings": len(raw_train), "bookings": len(raw),
                        "scored_bookings": len(sample_labels), "dimensions": native.shape[1],
                        "common_silhouette": common.mean(), "model_space_silhouette": in_space.mean(),
                        "common_davies_bouldin": (
                            davies_bouldin_score(ref_sample, sample_labels)
                            if 1 < len(np.unique(sample_labels)) < len(sample_labels) else np.nan
                        ),
                        "common_negative_pct": (common < 0).mean() * 100 if np.isfinite(common).any() else np.nan,
                    })
                    profiles.append(booking_profiles(raw, labels).assign(**tags_split))
                    cluster_scores.append(pd.DataFrame({
                        "cluster": sample_labels, "silhouette": common, "negative": common < 0,
                    }).groupby("cluster", as_index=False).agg(
                        scored_bookings=("silhouette", "size"), common_silhouette=("silhouette", "mean"),
                        negative_bookings=("negative", "sum"),
                    ).assign(**tags_split))
            if with_pca:
                agreement.append(dict(
                    cohort=cohort, model=name,
                    test_adjusted_rand=adjusted_rand_score(test_assignments["no PCA"], test_assignments["PCA 90%"]),
                ))
    return {
        "scores": pd.DataFrame(scores), "profiles": pd.concat(profiles, ignore_index=True),
        "cluster_scores": pd.concat(cluster_scores, ignore_index=True),
        "gmm_diagnostics": pd.DataFrame(diagnostics), "pca_dimensions": pd.DataFrame(projections),
        "assignment_agreement": pd.DataFrame(agreement),
        "predictions": pd.concat(predictions, ignore_index=True),
    }


def selected_gmm_predictions(bookings, training, test):
    """Fit the tuned GMM with its own inputs and assign the shared evaluation rows."""
    from clustering.models.gmm import fit_tuned_booking_model

    training, test = (
        select_baseline_features(rows).assign(_source_index=rows.index)
        for rows in (training, test)
    )
    model, seconds, _, test_matrix, _ = fit_tuned_booking_model(
        training, test, bookings["Country"].astype("string").str.strip(),
    )
    if not model.converged_:
        raise ValueError("The selected GMM did not converge.")
    return "Tuned GMM", model.n_components, model.predict(test_matrix), seconds


# Group profiles and booking pickup

def booking_profiles(features, labels):
    groups = features.assign(cluster=labels).groupby("cluster")
    medians = groups[BASELINE_NUMERIC_FEATURES].median()
    flags = groups[BASELINE_BINARY_FEATURES].mean().mul(100).add_suffix("_pct")

    def most_common(values):
        modes = values.mode()
        return modes.iloc[0] if len(modes) else np.nan

    categories = groups[BASELINE_CATEGORICAL_FEATURES].agg(most_common).add_suffix("_mode")
    return summarize_cluster_sizes(labels).join(
        medians.join(flags).join(categories), on="cluster",
    )


def profile_names(profiles):
    """Name the five final components using booking medians."""
    names = np.select(
        [profiles.TotalGuests.eq(1), profiles.TotalGuests.ge(3),
         profiles.TotalNights.ge(6), profiles.LeadTime.ge(130)],
        ['Short-notice solo', 'Larger party', 'Longer stay for two', 'Far-ahead booking'],
        default='Typical stay for two',
    )
    return dict(zip(profiles.cluster, names))


def median_pickup(weeks, horizon):
    """Typical additional completed bookings after a checkpoint."""
    return float((weeks.completed - weeks[f"active_{horizon}"]).median())


def pace_profile(weeks):
    return {
        "weeks": len(weeks),
        "typical_30": float(weeks.active_30.median()),
        "typical_14": float(weeks.active_14.median()),
        "typical_gain_to_14": float((weeks.active_14 - weeks.active_30).median()),
        "typical_gain_after_14": median_pickup(weeks, 14),
        "typical_gain_after_30": median_pickup(weeks, 30),
    }


# Cluster metrics

def compute_cluster_metrics(
    X: pd.DataFrame,  # processed data after scaling and one-hot encoding
    labels: Any,  # assigned cluster labels for each row in X
    algorithm: Any,  # fitted model
    sample_size: int
    | None = 5000,  # maximum number of samples to use for silhouette score calculation
    seed: int = 42,  # random seed for reproducibility of silhouette score sampling
) -> dict[
    str, float
]:  # returns a dictionary with silhouette, Davies-Bouldin, and inertia scores
    """Return silhouette, Davies-Bouldin, and inertia for fitted K-Means.

    X is the processed DataFrame; labels must match its row order.
    algorithm is the fitted K-Means model for these rows. Only silhouette
    uses a sample. DBSCAN noise handling will be added in its own step.
    """
    number_of_clusters = len(set(labels))  # [0,1,2,0,0,1,3]set-> [0,1,2,3]len->4
    if number_of_clusters < 2 or number_of_clusters >= len(
        labels
    ):  # number of clusters must be at least 2 and less than the number of rows
        raise ValueError(
            "Evaluation needs at least two clusters and fewer clusters than rows."
        )

    return {
        **_compute_cluster_geometry(X, labels, sample_size=sample_size, seed=seed),
        "inertia": float(algorithm.inertia_),
    }


def _compute_cluster_geometry(
    features: Any,
    labels: Any,
    *,
    sample_size: int | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    """Measure separation and compactness with optional silhouette sampling."""
    return {
        "silhouette": float(
            silhouette_score(features, labels, sample_size=sample_size, random_state=seed)
        ),
        "davies_bouldin": float(davies_bouldin_score(features, labels)),
    }


def summarize_cluster_sizes(labels: Any) -> pd.DataFrame:
    """Return per-cluster counts and percentages, including noise."""
    # Count how many bookings received each label, then order labels as 0, 1, 2, ...
    counts = pd.Series(labels, name="cluster").value_counts().sort_index()

    # Convert the counts into a normal table with columns named "cluster" and "count".
    summary = counts.rename("count").rename_axis("cluster").reset_index()

    # Divide each cluster count by the total number of bookings to get its percentage.
    summary["percentage"] = summary["count"] / counts.sum() * 100
    return summary


def compare_models(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Turn metric dictionaries from several clustering runs into one table."""
    # Each dictionary becomes one row. Its keys become table column names.
    comparison = pd.DataFrame(results)

    # Put the model name first when it was included in each result dictionary.
    if "model" in comparison.columns:
        other_columns = [column for column in comparison.columns if column != "model"]
        comparison = comparison[["model", *other_columns]]

    return comparison


def evaluate_cluster_geometry(features: Any, labels: Any) -> dict[str, float]:
    """Score the assignments using distances in the supplied feature space."""
    if 1 < len(set(labels)) < len(labels):
        # Compute the exact score with bounded chunks of pairwise distances.
        with config_context(working_memory=64):
            return _compute_cluster_geometry(features, labels)
    return {"silhouette": float("nan"), "davies_bouldin": float("nan")}


def evaluate_gmm_search_geometry(labels: Any, numeric: Any, mixed: Any) -> dict[str, float]:
    """Calculate separation in the two fixed reference spaces."""
    return {
        f"{name}_{metric}": value
        for name, space in (("numeric", numeric), ("mixed", mixed))
        for metric, value in evaluate_cluster_geometry(space, labels).items()
    }


def evaluate_gmm(model, validation_features, labels):
    """Measure model fit and how well the validation groups separate."""
    return {
        **evaluate_cluster_geometry(validation_features, labels),
        "bic": float(model.bic(validation_features)),
        "average_log_likelihood": float(model.score(validation_features)),
    }


def density_metrics(
    model, training, validation, log_scale_product, *,
    training_log1p_total=0.0, validation_log1p_total=0.0,
):
    """Report native density metrics and express them in original feature units."""
    training_bic = model.bic(training)
    validation_bic = model.bic(validation)
    validation_score = model.score(validation)
    training_correction, validation_correction = gmm_log_density_corrections(
        len(training), len(validation), log_scale_product,
        training_log1p_total=training_log1p_total, validation_log1p_total=validation_log1p_total,
    )
    return {
        "training_bic_native": training_bic,
        "validation_bic_native": validation_bic,
        "validation_mean_log_likelihood_native": validation_score,
        "training_bic_original_units": training_bic + 2 * training_correction,
        "validation_bic_original_units": validation_bic + 2 * validation_correction,
        "validation_mean_log_likelihood_original_units": (
            validation_score - validation_correction / len(validation)
        ),
    }


def gmm_log_density_corrections(
    training_count, validation_count, log_scale_product, *,
    training_log1p_total=0.0, validation_log1p_total=0.0,
):
    """Return the split totals of the negative log-Jacobian."""
    return (
        training_count * log_scale_product + training_log1p_total,
        validation_count * log_scale_product + validation_log1p_total,
    )


def validation_inertia(validation_points, labels, component_means) -> float:
    """Sum squared distances to assigned means in the supplied coordinate space."""
    residuals = np.asarray(validation_points) - component_means[labels]
    return float(np.square(residuals).sum())


def minimum_covariance_eigenvalues(model):
    """Return the variance along the tightest direction of each full covariance."""
    return gmm_covariance_spectra(model)[:, 0]


def covariance_condition_numbers(model):
    """Measure the ratio between the widest and tightest variance directions."""
    eigenvalues = gmm_covariance_spectra(model)
    return eigenvalues[:, -1] / eigenvalues[:, 0]


def gmm_covariance_spectra(model):
    """Return sorted eigenvalues per component for all sklearn covariance types."""
    covariance_type = getattr(model, "covariance_type", "full")
    covariance = model.covariances_
    if covariance_type == "full":
        return np.linalg.eigvalsh(covariance)
    if covariance_type == "tied":
        return np.tile(np.linalg.eigvalsh(covariance), (model.n_components, 1))
    if covariance_type == "diag":
        return np.sort(covariance, axis=1)
    return np.repeat(covariance[:, None], model.n_features_in_, axis=1)


def gmm_parameter_count(k: int, d: int, covariance: str) -> int:
    """Count fitted weights, means, and independent covariance parameters."""
    covariance_parameters = {
        "full": k * d * (d + 1) // 2,
        "tied": d * (d + 1) // 2,
        "diag": k * d,
        "spherical": k,
    }
    return k - 1 + k * d + covariance_parameters[covariance]


def validation_assignment_agreement(reference_labels, labels) -> float:
    """Measure chance-adjusted agreement, regardless of component numbering."""
    return float(adjusted_rand_score(reference_labels, labels))


def align_gmm_cluster_sizes(
    reference: Sequence[int] | np.ndarray, labels: Sequence[int] | np.ndarray, k: int
) -> list[tuple[int, int, int, int]]:
    """Match components by validation overlap and report counts in reference order."""
    overlap = np.zeros((k, k), dtype=int)
    np.add.at(overlap, (reference, labels), 1)
    reference_ids, seed_ids = linear_sum_assignment(-overlap)
    return [
        (
            int(cluster),
            int(seed_cluster),
            int(overlap[:, seed_cluster].sum()),
            int(overlap[cluster, seed_cluster]),
        )
        for cluster, seed_cluster in zip(reference_ids, seed_ids)
    ]
