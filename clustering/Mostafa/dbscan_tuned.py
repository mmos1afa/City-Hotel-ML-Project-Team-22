"""Step 2B Tuned DBSCAN: Unclipped Outlier Screening + Constrained Optuna (symmetric with kmeans_tuned)."""

from __future__ import annotations

import argparse
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from clustering.Mostafa.utils import (
    DATA_PATH,
    DBSCAN_INPUT_FEATURES,
    DBSCAN_PROFILE_NUMERIC_FEATURES,
    DEFAULT_SEED,
    OUTPUT_DIR,
    add_engineered_features,
    evaluate_clustering,
    load_bookings,
    profile_clusters,
    profile_outliers_vs_normal,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Manual grid reference vs 7D Optuna-winning parameters (1%-6% review queue).
MANUAL_DBSCAN_EPS = 1.3000
MANUAL_DBSCAN_MIN_SAMPLES = 50
TUNED_DBSCAN_EPS = 1.5393
TUNED_DBSCAN_MIN_SAMPLES = 98

# Concrete hotel red-flag rules used strictly to explain why DBSCAN (-1) flagged a booking.
DBSCAN_AUDIT_RULES: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("Waitlist Block (DaysInWaitingList > 0)", lambda d: d["DaysInWaitingList"] > 0),
    ("Serial Canceler (PreviousCancellations >= 1)", lambda d: d["PreviousCancellations"] >= 1),
    ("Chronic Modifier (BookingChanges >= 3)", lambda d: d["BookingChanges"] >= 3),
    ("Baby / Extreme Party (Babies >= 1 or Guests >= 5)", lambda d: (d["Babies"] >= 1) | (d["TotalGuests"] >= 5)),
    ("Zero-Rate / Pricing Error (ADR == 0)", lambda d: d["ADR"] == 0),
    ("Extreme High Rate (ADR >= 250)", lambda d: d["ADR"] >= 250),
    ("Ultra-Long Stay (TotalNights >= 14)", lambda d: d["TotalNights"] >= 14),
    ("Extreme Advance Hold (LeadTime >= 365)", lambda d: d["LeadTime"] >= 365),
]


def assign_audit_triggers(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Evaluate all audit rules per booking and return readable trigger labels + boolean mask matrix."""
    mask_df = pd.DataFrame({label: fn(df) for label, fn in DBSCAN_AUDIT_RULES}, index=df.index)
    reasons = [("; ".join([c for c, on in mask_df.iloc[i].items() if bool(on)]) or "Multi-Factor Rare Combination") for i in range(len(df))]
    return pd.Series(reasons, index=df.index), mask_df


def build_reason_breakdown(df: pd.DataFrame, labels: np.ndarray, mask_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize concrete hotel audit triggers among all DBSCAN -1 anomalies."""
    out_mask = labels == -1
    out_df, out_flags = df[out_mask], mask_df[out_mask]
    n_out, n_tot = len(out_df), len(df)

    def _row(name: str, sub: pd.DataFrame) -> dict[str, Any]:
        cnt = len(sub)
        return {
            "audit_trigger": name, "flagged_count": cnt,
            "pct_of_anomalies": round(cnt / n_out * 100.0, 2) if n_out else 0.0,
            "pct_of_dataset": round(cnt / n_tot * 100.0, 2),
            "cancel_pct": round(float(sub["IsCanceled"].mean() * 100.0), 2) if cnt else 0.0,
            "mean_adr": round(float(sub["ADR"].mean()), 2) if cnt else 0.0,
            "mean_revenue": round(float(sub["TotalRevenue"].mean()), 2) if cnt else 0.0,
        }

    rows = [_row(col, out_df[out_flags[col]]) for col in mask_df.columns]
    rows.append(_row("Multi-Factor Rare Combination", out_df[~out_flags.any(axis=1)]))
    return pd.DataFrame(rows).sort_values("flagged_count", ascending=False).reset_index(drop=True)


def fit_tuned_dbscan(bookings: pd.DataFrame, *, eps: float = TUNED_DBSCAN_EPS, min_samples: int = TUNED_DBSCAN_MIN_SAMPLES) -> dict[str, Any]:
    """Fit Tuned DBSCAN (8 unclipped inputs -> StandardScaler, No PCA), evaluate & profile."""
    # 1) Prepare data and Z-score the 8 unclipped features (NO clipping/PCA so outliers stay separated).
    df_anom = add_engineered_features(bookings)
    X_anom_raw = df_anom[DBSCAN_INPUT_FEATURES].copy()
    scaler = StandardScaler().fit(X_anom_raw.to_numpy(dtype=float))
    X_std = scaler.transform(X_anom_raw.to_numpy(dtype=float))

    # 2) Fit single-threaded kd_tree DBSCAN, then evaluate & profile via shared utils.py helpers.
    model = DBSCAN(eps=eps, min_samples=min_samples, algorithm="kd_tree", n_jobs=1).fit(X_std)
    labels = model.labels_
    evaluation = evaluate_clustering(X_std, labels, sample_size=5000, seed=DEFAULT_SEED)
    profile = profile_clusters(df_anom, labels, numeric_columns=DBSCAN_PROFILE_NUMERIC_FEATURES)
    norm_vs_out = profile_outliers_vs_normal(df_anom, labels)
    reason_strings, mask_df = assign_audit_triggers(df_anom)
    reasons_df = build_reason_breakdown(df_anom, labels, mask_df)
    m = evaluation["metrics"]

    return {
        "df_anom": df_anom, "X_anom_raw": X_anom_raw, "scaler": scaler, "X_std": X_std, "z_norms": np.linalg.norm(X_std, axis=1),
        "model": model, "labels": labels, "evaluation": evaluation, "profile": profile,
        "n_clusters": int(m["n_clusters"]), "n_outliers": int(m["noise_count"]),
        "noise_pct": float(m["noise_percentage"]), "largest_pct": float(m["largest_cluster_percentage"]),
        "norm_vs_out": norm_vs_out, "reasons_df": reasons_df, "reason_strings": reason_strings,
    }


def run_tuned_dbscan(bookings: pd.DataFrame | None = None, *, data_path: Any = DATA_PATH, save_csv: bool = True) -> dict[str, Any]:
    """Run Step 2B Tuned DBSCAN, save outlier & trigger CSVs, and print lifts/triggers."""
    fit_res = fit_tuned_dbscan(load_bookings(data_path) if bookings is None else bookings)
    nvo_path, rsn_path = OUTPUT_DIR / "dbscan_anomaly_normal_vs_outlier.csv", OUTPUT_DIR / "dbscan_anomaly_reason_breakdown.csv"

    if save_csv:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fit_res["norm_vs_out"].to_csv(nvo_path, index=False)
        fit_res["reasons_df"].to_csv(rsn_path, index=False)

    m = fit_res["evaluation"]["metrics"]
    print(f"\n=== STEP 2B TUNED DBSCAN: unclipped StandardScaler ({len(DBSCAN_INPUT_FEATURES)} feats, No PCA) -> eps={TUNED_DBSCAN_EPS:.4f}, min={TUNED_DBSCAN_MIN_SAMPLES} ===")
    print(f"Sil={m['silhouette']:.4f}, DB={m['davies_bouldin']:.4f} | {fit_res['n_clusters']} normal clusters (largest={fit_res['largest_pct']:.2f}%) + {fit_res['n_outliers']:,} anomalies (-1 = {fit_res['noise_pct']:.2f}%)")
    print(fit_res["norm_vs_out"][["metric", "normal_mean", "outlier_mean", "outlier_vs_normal_lift"]].to_string(index=False))
    print("\n--- Audit Triggers Among Flagged (-1) Bookings ---")
    print(fit_res["reasons_df"].to_string(index=False))
    if save_csv:
        print(f"Saved -> {nvo_path}, {rsn_path}")
    return fit_res


def tune_dbscan_with_optuna(bookings: pd.DataFrame, *, n_trials: int = 30, subsample_size: int = 12000) -> dict[str, Any]:
    """Zero-leakage Constrained Optuna search for 8D unclipped DBSCAN under 1%-6% audit-queue rules."""
    df = add_engineered_features(bookings)
    X_full_std = StandardScaler().fit_transform(df[DBSCAN_INPUT_FEATURES].to_numpy(dtype=float))
    sub_idx = np.random.default_rng(DEFAULT_SEED).choice(len(df), size=subsample_size, replace=False)
    X_sub, z_sub = X_full_std[sub_idx], np.linalg.norm(X_full_std[sub_idx], axis=1)
    scale_factor = len(df) / subsample_size

    def _set_attrs(trial: optuna.Trial, **attrs: Any) -> float:
        for k, v in attrs.items():
            trial.set_user_attr(k, v)
        return float(attrs["objective_score"])

    def objective(trial: optuna.Trial) -> float:
        eps = float(trial.suggest_float("eps", 0.70, 1.55))
        ms_sub = int(trial.suggest_int("min_samples_sample", 10, 40))
        ms_full = max(30, int(round(ms_sub * scale_factor)))

        lbls = DBSCAN(eps=eps, min_samples=ms_sub, algorithm="kd_tree", n_jobs=1).fit_predict(X_sub)
        stats = evaluate_clustering(X_sub, lbls, compute_scores=False)["metrics"]
        n_cl, noise_pct, largest_pct = int(stats["n_clusters"]), float(stats["noise_percentage"]), float(stats["largest_cluster_percentage"])

        if n_cl == 0 or noise_pct == 0.0 or noise_pct >= 50.0:
            return _set_attrs(trial, eps=round(eps, 4), min_samples_sub=ms_sub, min_samples_full=ms_full, n_clusters=n_cl, noise_pct=round(noise_pct, 2), largest_pct=0.0, outlier_z_ratio=0.0, meets_constraints=False, objective_score=-10.0)

        noise_mask = lbls == -1
        z_ratio = float(z_sub[noise_mask].mean() / max(z_sub[~noise_mask].mean(), 1e-6))
        sil = float(silhouette_score(X_sub[~noise_mask], lbls[~noise_mask], sample_size=min(2000, int((~noise_mask).sum())), random_state=DEFAULT_SEED)) if n_cl >= 2 else 0.0

        # Reward high outlier Z-separation while enforcing 1%-6% noise, <=25 clusters, and >=40% bulk.
        score = min(z_ratio, 6.0) / 6.0 + (0.20 * max(0.0, sil) if n_cl >= 2 else 0.0)
        score -= 2.0 * max(0.0, 1.0 - noise_pct) + 0.5 * max(0.0, noise_pct - 6.0)
        score -= 0.05 * max(0, n_cl - 25) + 0.05 * max(0.0, 40.0 - largest_pct)
        meets = bool(1.0 <= noise_pct <= 6.0 and n_cl <= 25 and largest_pct >= 40.0)
        return _set_attrs(trial, eps=round(eps, 4), min_samples_sub=ms_sub, min_samples_full=ms_full, n_clusters=n_cl, noise_pct=round(noise_pct, 2), largest_pct=round(largest_pct, 2), outlier_z_ratio=round(z_ratio, 3), meets_constraints=meets, objective_score=round(score, 4))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=DEFAULT_SEED))
    study.optimize(objective, n_trials=n_trials)

    trials_df = pd.DataFrame([{"trial": t.number, **t.user_attrs} for t in study.trials]).sort_values("objective_score", ascending=False).reset_index(drop=True)
    pool = trials_df[trials_df["meets_constraints"] == True]  # noqa: E712
    pool = pool if len(pool) >= 3 else trials_df

    # Pick Top 3 distinct parameter pairs and refit them on all 53,273 bookings.
    selected: list[dict[str, Any]] = []
    for _, row in pool.iterrows():
        if not any(abs(float(row["eps"]) - float(s["eps"])) < 0.08 and abs(int(row["min_samples_full"]) - int(s["min_samples_full"])) < 15 for s in selected):
            selected.append(row.to_dict())
        if len(selected) == 3:
            break

    top3_rows = []
    for rank, cand in enumerate(selected, start=1):
        res = fit_tuned_dbscan(bookings, eps=float(cand["eps"]), min_samples=int(cand["min_samples_full"]))
        nm = res["labels"] == -1
        norm_df, out_df = res["df_anom"][~nm], res["df_anom"][nm]
        ultra = out_df[out_df["TotalNights"] >= 14]
        nvo = res["norm_vs_out"].set_index("column")
        top3_rows.append({
            "rank": rank, "eps": float(cand["eps"]), "min_samples_full": int(cand["min_samples_full"]),
            "full_n_clusters": res["n_clusters"], "full_largest_pct": round(res["largest_pct"], 2),
            "full_noise_count": res["n_outliers"], "full_noise_pct": round(res["noise_pct"], 2),
            "normal_cancel_pct": round(float(norm_df["IsCanceled"].mean() * 100.0), 2),
            "outlier_cancel_pct": round(float(out_df["IsCanceled"].mean() * 100.0), 2),
            "outlier_revenue": round(float(out_df["TotalRevenue"].mean()), 2),
            "wait_lift": float(nvo.loc["DaysInWaitingList", "outlier_vs_normal_lift"]),
            "prev_cancel_lift": float(nvo.loc["PreviousCancellations", "outlier_vs_normal_lift"]),
            "babies_lift": float(nvo.loc["Babies", "outlier_vs_normal_lift"]),
            "ultra_long_cancel_pct": round(float(ultra["IsCanceled"].mean() * 100.0), 2) if len(ultra) else 0.0,
        })

    return {"trials_df": trials_df, "top3_profile_df": pd.DataFrame(top3_rows)}


def main() -> None:
    """CLI entrypoint: run Tuned DBSCAN outlier screening, plus optional --tune Optuna search."""
    parser = argparse.ArgumentParser(description="Step 2B Tuned DBSCAN (8 Unclipped Anomaly Features + Optuna).")
    parser.add_argument("--tune", action="store_true", help="Run 1%-6% audit-queue Constrained Optuna search.")
    args = parser.parse_args()

    bookings = load_bookings(DATA_PATH)
    run_tuned_dbscan(bookings)

    if args.tune:
        opt = tune_dbscan_with_optuna(bookings)
        print("\n=== CONSTRAINED OPTUNA DBSCAN (1% <= noise% <= 6%, clusters <= 25, largest >= 40%) ===")
        print(opt["top3_profile_df"].to_string(index=False))


if __name__ == "__main__":
    main()
