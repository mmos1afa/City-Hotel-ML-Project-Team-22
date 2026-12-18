"""Step 2A Tuned K-Means: 5 Behavioral Features + clip_yeo_johnson + PCA=3 + Optuna + Validation."""

from __future__ import annotations

import argparse
from itertools import combinations
from typing import Any

import numpy as np
import optuna
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

from clustering.Mostafa.utils import (
    DATA_PATH,
    DEFAULT_SEED,
    KMEANS_INPUT_FEATURES,
    KMEANS_PROFILE_NUMERIC_FEATURES,
    OUTPUT_DIR,
    add_engineered_features,
    compute_channel_ranges,
    evaluate_clustering,
    fit_surrogate_tree,
    load_bookings,
    profile_clusters,
    train_and_score_surrogate_tree,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Locked Optuna-winning settings and 5%-40% Optuna cluster-size bounds.
TUNED_KMEANS_PCA = 3
TUNED_KMEANS_K = 7
TUNED_KMEANS_CONFIG = {
    "n_clusters": TUNED_KMEANS_K,
    "init": "k-means++",
    "n_init": 20,
    "max_iter": 300,
    "random_state": DEFAULT_SEED,
}
OPTUNA_KMEANS_MIN_CLUSTER_PCT = 5.0
OPTUNA_KMEANS_MAX_CLUSTER_PCT = 40.0

# Human-written persona names and hotel actions for Clusters 0..6 (metrics computed at runtime).
KMEANS_PERSONAS: dict[int, dict[str, str]] = {
    0: {
        "name": "Engaged Short-Horizon Weekend OTA",
        "short_name": "Weekend OTA",
        "action": "Upsell dining/parking/late checkout; offer a direct-rebooking incentive.",
    },
    1: {
        "name": "High-ADR Weekday Customizers",
        "short_name": "Weekday High-ADR",
        "action": "Protect ADR, fulfill special requests early, and convert OTA guests to direct loyalty.",
    },
    2: {
        "name": "Premium Extended-Stay Families & Planners",
        "short_name": "Extended Families",
        "action": "Bundle multi-night family perks, confirm room preferences pre-arrival, and apply a moderate deposit.",
    },
    3: {
        "name": "Short-Notice Weekend Solo & Light Stays",
        "short_name": "Short Weekend Solo",
        "action": "Target with dynamic weekend flash pricing and direct-channel loyalty perks.",
    },
    4: {
        "name": "High-Risk Far-Ahead Mixed Stays",
        "short_name": "High-Risk Mixed",
        "action": "Require partial/non-refundable deposit or automated 30-day pre-arrival reconfirmation.",
    },
    5: {
        "name": "High-Risk Far-Ahead Weekday Couples",
        "short_name": "High-Risk Weekday",
        "action": "Enforce strict deposit/cancellation terms, apply overbooking buffer, and prompt pre-stay engagement.",
    },
    6: {
        "name": "Last-Minute Corporate & Repeat Loyalists",
        "short_name": "Last-Min Loyalists",
        "action": "Provide express check-in, corporate rate retention, and zero-friction direct repeat perks.",
    },
}


class UpperWinsorizer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Clip numeric features at fitted training upper quantiles (99%) before scaling."""

    def __init__(self, upper_quantile: float = 0.99) -> None:
        self.upper_quantile = upper_quantile

    def fit(self, X: Any, y: Any = None) -> UpperWinsorizer:
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.upper_bounds_ = np.quantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.minimum(np.asarray(X, dtype=float), self.upper_bounds_)


def build_kmeans_preprocessor(
    pca_components: int | None = TUNED_KMEANS_PCA,
) -> Pipeline:
    """Build 99% winsorize + Yeo-Johnson + optional PCA pipeline for the 5 behavioral inputs."""
    num_pipe = Pipeline(
        [
            ("winsorize", UpperWinsorizer(0.99)),
            ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=True)),
        ]
    )
    steps: list[tuple[str, Any]] = [
        (
            "features",
            ColumnTransformer(
                [("numeric", num_pipe, KMEANS_INPUT_FEATURES)],
                remainder="drop",
                sparse_threshold=0.0,
            ),
        )
    ]
    if pca_components is not None:
        steps.append(
            ("pca", PCA(n_components=pca_components, random_state=DEFAULT_SEED))
        )
    return Pipeline(steps)


def fit_tuned_kmeans(
    bookings: pd.DataFrame,
    *,
    n_clusters: int = TUNED_KMEANS_K,
    pca_components: int | None = TUNED_KMEANS_PCA,
    random_state: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit Tuned K-Means (5 behavioral inputs -> clip_yeo_johnson -> PCA=3 -> K=7), evaluate & profile."""
    # 1) Prepare the 5 continuous inputs and apply clip_yeo_johnson + PCA.
    X_raw = add_engineered_features(bookings)[KMEANS_INPUT_FEATURES].astype(float)
    preprocessor = build_kmeans_preprocessor(pca_components)
    X_proc = np.asarray(preprocessor.fit_transform(X_raw), dtype=float)

    # 2) Fit K-Means and evaluate/profile via shared utils.py helpers.
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=random_state,
    )
    labels = model.fit_predict(X_proc)
    evaluation = evaluate_clustering(X_proc, labels, model, seed=DEFAULT_SEED)
    profile = profile_clusters(
        bookings, labels, numeric_columns=KMEANS_PROFILE_NUMERIC_FEATURES
    )

    return {
        "X_raw": X_raw,
        "preprocessor": preprocessor,
        "X_proc": X_proc,
        "model": model,
        "labels": labels,
        "evaluation": evaluation,
        "profile": profile,
    }


def run_tuned_kmeans(
    bookings: pd.DataFrame | None = None,
    *,
    data_path: Any = DATA_PATH,
    save_csv: bool = True,
) -> dict[str, Any]:
    """Run Step 2A Tuned K-Means, save unscaled profile CSV, and print metrics/means."""
    fit_res = fit_tuned_kmeans(
        load_bookings(data_path) if bookings is None else bookings
    )
    m, prof = fit_res["evaluation"]["metrics"], fit_res["profile"]

    if save_csv:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        prof["combined_summary"].to_csv(
            OUTPUT_DIR / "cluster_profiles_mean_median.csv", index=False
        )

    print(
        f"\n=== STEP 2A TUNED K-MEANS: behavioral_num_5 -> clip_yeo_johnson -> PCA({TUNED_KMEANS_PCA}) -> K={TUNED_KMEANS_K} ==="
    )
    print(
        f"Sil={m['silhouette']:.4f}, DB={m['davies_bouldin']:.4f}, Inertia={m['inertia']:.2f}, Sizes={m['smallest_cluster_percentage']:.2f}%-{m['largest_cluster_percentage']:.2f}%"
    )
    print(prof["numeric_means"].round(2).to_string(index=False))
    if save_csv:
        print(
            f"Saved unscaled profile table -> {OUTPUT_DIR / 'cluster_profiles_mean_median.csv'}"
        )
    return fit_res


def tune_kmeans_with_optuna(
    bookings: pd.DataFrame, *, n_trials: int = 24
) -> dict[str, Any]:
    """Zero-leakage Constrained Optuna search over (PCA in [3, 4, None], K in [5, 8], 5%-40% size)."""
    X_raw = add_engineered_features(bookings)[KMEANS_INPUT_FEATURES].astype(float)
    spaces: dict[str, tuple[np.ndarray, float]] = {}
    for pca_opt in [3, 4, None]:
        pipe = build_kmeans_preprocessor(pca_opt)
        X_proc = np.asarray(pipe.fit_transform(X_raw), dtype=float)
        var_pct = (
            float(pipe.named_steps["pca"].explained_variance_ratio_.sum() * 100.0)
            if pca_opt is not None
            else 100.0
        )
        spaces[str(pca_opt)] = (X_proc, var_pct)

    cache: dict[tuple[str, int], dict[str, Any]] = {}

    def objective(trial: optuna.Trial) -> float:
        pca_key, k_val = (
            trial.suggest_categorical("pca_components", ["3", "4", "None"]),
            trial.suggest_int("n_clusters", 5, 8),
        )
        if (pca_key, k_val) not in cache:
            X_proc, var_pct = spaces[pca_key]
            model = KMeans(
                n_clusters=k_val,
                init="k-means++",
                n_init=20,
                max_iter=300,
                random_state=DEFAULT_SEED,
            )
            lbls = model.fit_predict(X_proc)
            met = evaluate_clustering(X_proc, lbls, model, seed=DEFAULT_SEED)["metrics"]
            sil, db = float(met["silhouette"]), float(met["davies_bouldin"])
            min_p, max_p = (
                float(met["smallest_cluster_percentage"]),
                float(met["largest_cluster_percentage"]),
            )

            score = sil - 0.15 * max(0.0, db - 1.0)
            score -= 0.05 * max(0.0, OPTUNA_KMEANS_MIN_CLUSTER_PCT - min_p)
            score -= 0.02 * max(0.0, max_p - OPTUNA_KMEANS_MAX_CLUSTER_PCT)
            cache[(pca_key, k_val)] = {
                "pca_components": pca_key,
                "var_kept_pct": round(var_pct, 2),
                "n_clusters": k_val,
                "objective_score": round(score, 4),
                "silhouette": round(sil, 4),
                "davies_bouldin": round(db, 4),
                "min_cluster_pct": round(min_p, 2),
                "max_cluster_pct": round(max_p, 2),
                "meets_constraints": bool(
                    OPTUNA_KMEANS_MIN_CLUSTER_PCT <= min_p
                    and max_p <= OPTUNA_KMEANS_MAX_CLUSTER_PCT
                ),
                "_labels": lbls,
            }
        res = cache[(pca_key, k_val)]
        for k_attr, v_attr in res.items():
            if not k_attr.startswith("_"):
                trial.set_user_attr(k_attr, v_attr)
        return float(res["objective_score"])

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=DEFAULT_SEED)
    )
    study.optimize(objective, n_trials=n_trials)

    all_configs_df = (
        pd.DataFrame(
            [
                {k: v for k, v in c.items() if not k.startswith("_")}
                for c in cache.values()
            ]
        )
        .sort_values("objective_score", ascending=False)
        .reset_index(drop=True)
    )
    top3_rows = []
    for rank, cfg in enumerate(
        sorted(cache.values(), key=lambda c: float(c["objective_score"]), reverse=True)[
            :3
        ],
        start=1,
    ):
        lbls = cfg["_labels"]
        nm = profile_clusters(bookings, lbls)["numeric_means"]
        t6 = train_and_score_surrogate_tree(
            X_raw, lbls, max_depth=6, min_samples_leaf=25, random_state=DEFAULT_SEED
        )
        ota_rng, cd_rng = compute_channel_ranges(bookings, lbls)
        c_min, c_max = (
            float(nm["IsCanceled"].min() * 100.0),
            float(nm["IsCanceled"].max() * 100.0),
        )
        a_min, a_max = float(nm["ADR"].min()), float(nm["ADR"].max())
        r_min, r_max = float(nm["TotalRevenue"].min()), float(nm["TotalRevenue"].max())
        top3_rows.append(
            {
                "rank": rank,
                "pca_components": cfg["pca_components"],
                "var_kept_pct": cfg["var_kept_pct"],
                "n_clusters": cfg["n_clusters"],
                "objective_score": cfg["objective_score"],
                "silhouette": cfg["silhouette"],
                "davies_bouldin": cfg["davies_bouldin"],
                "min_cluster_pct": cfg["min_cluster_pct"],
                "max_cluster_pct": cfg["max_cluster_pct"],
                "cancel_range_pct": f"{c_min:.1f}%-{c_max:.1f}%",
                "cancel_spread_pp": round(c_max - c_min, 2),
                "adr_range_eur": f"{a_min:.1f}-{a_max:.1f}",
                "adr_spread_eur": round(a_max - a_min, 2),
                "rev_range_eur": f"{r_min:.0f}-{r_max:.0f}",
                "rev_spread_eur": round(r_max - r_min, 1),
                "max_family_pct": round(float(nm["HasFamily"].max() * 100.0), 2),
                "max_repeat_pct": round(float(nm["IsRepeatedGuest"].max() * 100.0), 2),
                "ota_range": ota_rng,
                "corp_dir_range": cd_rng,
                "tree_d6_fidelity_pct": round(float(t6["holdout_accuracy_pct"]), 2),
            }
        )

    return {
        "trials_df": pd.DataFrame(
            [{"trial": t.number, **t.user_attrs} for t in study.trials]
        ),
        "all_configs_df": all_configs_df,
        "top3_profile_df": pd.DataFrame(top3_rows),
    }


def validate_kmeans_stability(bookings: pd.DataFrame) -> dict[str, Any]:
    """Run leak-free 2015-2016 -> 2017 chronological check (Hungarian-aligned) + 10-seed/subsample ARI."""
    # 1) Fit preprocessing + K-Means strictly on 2015-2016 Train, then predict unseen 2017 Test.
    train_mask = bookings["ArrivalDateYear"].isin([2015, 2016]).to_numpy()
    train_df, test_df = (
        bookings[train_mask].copy(),
        bookings[bookings["ArrivalDateYear"] == 2017].copy(),
    )
    X_tr_raw = add_engineered_features(train_df)[KMEANS_INPUT_FEATURES].astype(float)
    X_te_raw = add_engineered_features(test_df)[KMEANS_INPUT_FEATURES].astype(float)

    tr_pipe = build_kmeans_preprocessor(TUNED_KMEANS_PCA)
    X_tr_pca3 = np.asarray(tr_pipe.fit_transform(X_tr_raw), dtype=float)
    tr_model = KMeans(**TUNED_KMEANS_CONFIG).fit(X_tr_pca3)
    X_te_pca3 = np.asarray(tr_pipe.transform(X_te_raw), dtype=float)

    # 2) Hungarian matching aligns Train IDs to canonical Seed-42 personas.
    full_fit = fit_tuned_kmeans(bookings)
    overlap = np.zeros((TUNED_KMEANS_K, TUNED_KMEANS_K), dtype=int)
    for tr_c, full_c in zip(
        tr_model.labels_, np.asarray(full_fit["labels"])[train_mask]
    ):
        overlap[int(tr_c), int(full_c)] += 1
    r_ind, c_ind = linear_sum_assignment(-overlap)
    label_map = {int(r): int(c) for r, c in zip(r_ind, c_ind)}
    overlap_pct = float(overlap[r_ind, c_ind].sum() / len(train_df) * 100.0)

    train_lbls = np.array([label_map[int(c)] for c in tr_model.labels_], dtype=int)
    test_lbls = np.array(
        [label_map[int(c)] for c in tr_model.predict(X_te_pca3)], dtype=int
    )

    # 3) Compare Train vs 2017 Silhouette, per-cluster shares/outcomes, and rank consistency (Spearman rho).
    tr_metrics = evaluate_clustering(
        X_tr_pca3, train_lbls, tr_model, seed=DEFAULT_SEED
    )["metrics"]
    te_metrics = evaluate_clustering(X_te_pca3, test_lbls, tr_model, seed=DEFAULT_SEED)[
        "metrics"
    ]
    tr_p, te_p = (
        profile_clusters(train_df, train_lbls),
        profile_clusters(test_df, test_lbls),
    )
    tr_sz, te_sz = (
        tr_p["cluster_sizes"].set_index("cluster"),
        te_p["cluster_sizes"].set_index("cluster"),
    )
    tr_mn, te_mn = (
        tr_p["numeric_means"].set_index("cluster"),
        te_p["numeric_means"].set_index("cluster"),
    )

    comp_df = pd.DataFrame(
        [
            {
                "cluster": int(cid),
                "persona": KMEANS_PERSONAS[int(cid)]["short_name"],
                "train_pct": round(float(tr_sz.loc[cid, "percentage"]), 2),
                "test_pct": round(float(te_sz.loc[cid, "percentage"]), 2),
                "share_drift_pp": round(
                    float(te_sz.loc[cid, "percentage"] - tr_sz.loc[cid, "percentage"]),
                    2,
                ),
                "train_cancel_pct": round(
                    float(tr_mn.loc[cid, "IsCanceled"] * 100.0), 2
                ),
                "test_cancel_pct": round(
                    float(te_mn.loc[cid, "IsCanceled"] * 100.0), 2
                ),
                "train_adr": round(float(tr_mn.loc[cid, "ADR"]), 2),
                "test_adr": round(float(te_mn.loc[cid, "ADR"]), 2),
                "train_revenue": round(float(tr_mn.loc[cid, "TotalRevenue"]), 2),
                "test_revenue": round(float(te_mn.loc[cid, "TotalRevenue"]), 2),
                "train_family_pct": round(
                    float(tr_mn.loc[cid, "HasFamily"] * 100.0), 2
                ),
                "test_family_pct": round(float(te_mn.loc[cid, "HasFamily"] * 100.0), 2),
                "train_repeat_pct": round(
                    float(tr_mn.loc[cid, "IsRepeatedGuest"] * 100.0), 2
                ),
                "test_repeat_pct": round(
                    float(te_mn.loc[cid, "IsRepeatedGuest"] * 100.0), 2
                ),
            }
            for cid in sorted(tr_sz.index)
        ]
    )

    # 4) Grade 2015-16 surrogate trees on unseen 2017 bookings.
    tree6, _ = fit_surrogate_tree(
        X_tr_raw,
        train_lbls,
        max_depth=6,
        min_samples_leaf=25,
        random_state=DEFAULT_SEED,
    )
    tree10, _ = fit_surrogate_tree(
        X_tr_raw,
        train_lbls,
        max_depth=10,
        min_samples_leaf=25,
        random_state=DEFAULT_SEED,
    )

    # 5) Check 10 random seeds and 5 random 80%-subsample refits via ARI.
    X_full_raw, X_full_pca3 = full_fit["X_raw"], full_fit["X_proc"]
    seeds = [0, 7, 13, 21, 42, 77, 99, 123, 2024, 2025]
    seed_models = {
        s: KMeans(**{**TUNED_KMEANS_CONFIG, "random_state": s}).fit(X_full_pca3)
        for s in seeds
    }
    inertias = [float(m.inertia_) for m in seed_models.values()]
    pairwise_seed_aris = [
        float(adjusted_rand_score(seed_models[a].labels_, seed_models[b].labels_))
        for a, b in combinations(seeds, 2)
    ]

    sub_seeds = [101, 202, 303, 404, 505]
    sub_lbls = {}
    for ss in sub_seeds:
        s_pipe = build_kmeans_preprocessor(TUNED_KMEANS_PCA)
        X_sub = np.asarray(
            s_pipe.fit_transform(X_full_raw.sample(frac=0.8, random_state=ss)),
            dtype=float,
        )
        sub_lbls[ss] = (
            KMeans(**TUNED_KMEANS_CONFIG)
            .fit(X_sub)
            .predict(np.asarray(s_pipe.transform(X_full_raw), dtype=float))
        )

    return {
        "label_map": label_map,
        "alignment_overlap_pct": overlap_pct,
        "train_metrics": tr_metrics,
        "test_metrics": te_metrics,
        "comparison_df": comp_df,
        "max_abs_share_drift_pp": float(comp_df["share_drift_pp"].abs().max()),
        "tvd_pct": float(0.5 * comp_df["share_drift_pp"].abs().sum()),
        "spearman_cancel_rho": float(
            spearmanr(comp_df["train_cancel_pct"], comp_df["test_cancel_pct"])[0]
        ),
        "spearman_adr_rho": float(
            spearmanr(comp_df["train_adr"], comp_df["test_adr"])[0]
        ),
        "spearman_rev_rho": float(
            spearmanr(comp_df["train_revenue"], comp_df["test_revenue"])[0]
        ),
        "test_2017_tree_d6_acc": float(
            accuracy_score(test_lbls, tree6.predict(X_te_raw))
        ),
        "test_2017_tree_d10_acc": float(
            accuracy_score(test_lbls, tree10.predict(X_te_raw))
        ),
        "pairwise_seed_aris": pairwise_seed_aris,
        "sub_vs_full_aris": [
            float(adjusted_rand_score(seed_models[42].labels_, sub_lbls[ss]))
            for ss in sub_seeds
        ],
        "pairwise_sub_aris": [
            float(adjusted_rand_score(sub_lbls[a], sub_lbls[b]))
            for a, b in combinations(sub_seeds, 2)
        ],
        "inertia_cv_pct": float(np.std(inertias, ddof=1) / np.mean(inertias) * 100.0),
    }


def main() -> None:
    """CLI entrypoint: run Tuned K-Means, plus optional --tune (Optuna) or --validate (2017 + stability)."""
    parser = argparse.ArgumentParser(
        description="Step 2A Tuned K-Means Personas (clip_yeo_johnson + PCA=3 + Optuna)."
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run 5%-40% Constrained Optuna search and Top-3 profiling.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run 2015-2016 -> 2017 and 10-seed/subsample stability audit.",
    )
    args = parser.parse_args()

    bookings = load_bookings(DATA_PATH)
    run_tuned_kmeans(bookings)

    if args.tune:
        opt_res = tune_kmeans_with_optuna(bookings)
        print(
            "\n=== CONSTRAINED OPTUNA K-MEANS (5 <= K <= 8, 5%-40% size, PCA var >= 70%) ==="
        )
        print(opt_res["all_configs_df"].to_string(index=False))
        print(
            "\n--- Optuna Top-3 Candidates Profiled on Untouched Held-Out Outcomes ---"
        )
        print(opt_res["top3_profile_df"].to_string(index=False))

    if args.validate:
        val = validate_kmeans_stability(bookings)
        print("\n=== TEMPORAL (2015-2016 -> 2017) & MULTI-SEED STABILITY AUDIT ===")
        print(
            f"Hungarian Alignment Overlap (Train -> Full Seed-42): {val['alignment_overlap_pct']:.2f}% | Map={val['label_map']}"
        )
        print(
            f"Train Sil={val['train_metrics']['silhouette']:.4f} -> 2017 Test Sil={val['test_metrics']['silhouette']:.4f} | Cancel rho={val['spearman_cancel_rho']:.4f}, ADR rho={val['spearman_adr_rho']:.4f}, Rev rho={val['spearman_rev_rho']:.4f}"
        )
        print(
            f"2017 Unseen Surrogate Tree: D6={val['test_2017_tree_d6_acc'] * 100:.2f}%, D10={val['test_2017_tree_d10_acc'] * 100:.2f}%"
        )
        print(
            f"10-Seed ARI mean={np.mean(val['pairwise_seed_aris']):.4f} (min={np.min(val['pairwise_seed_aris']):.4f}, CV={val['inertia_cv_pct']:.6f}%) | Subsample ARI mean={np.mean(val['sub_vs_full_aris']):.4f}"
        )
        print(val["comparison_df"].to_string(index=False))


if __name__ == "__main__":
    main()
