"""Tuned-model bundle + GUI-ready live prediction & Depth-6 Surrogate Tree comparison API."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from clustering.Mostafa.dbscan_tuned import (
    TUNED_DBSCAN_EPS,
    TUNED_DBSCAN_MIN_SAMPLES,
    assign_audit_triggers,
    fit_tuned_dbscan,
)
from clustering.Mostafa.kmeans_tuned import (
    KMEANS_PERSONAS,
    TUNED_KMEANS_K,
    TUNED_KMEANS_PCA,
    fit_tuned_kmeans,
)
from clustering.Mostafa.utils import (
    BUNDLE_PATH,
    DATA_PATH,
    DBSCAN_INPUT_FEATURES,
    DEFAULT_SEED,
    KMEANS_INPUT_FEATURES,
    explain_tree_row,
    load_bookings,
    train_and_score_surrogate_tree,
)

# Four contrasting test bookings used to demonstrate Tuned K-Means personas and Tuned DBSCAN anomaly screening.
DEMO_BOOKINGS: list[tuple[str, dict[str, Any]]] = [
    ("Demo 1: Last-Minute Corporate Repeater", {"LeadTime": 3, "StaysInWeekendNights": 0, "StaysInWeekNights": 1, "Adults": 1, "Children": 0, "Babies": 0, "TotalOfSpecialRequests": 0, "BookingChanges": 0, "DaysInWaitingList": 0, "PreviousCancellations": 0, "ADR": 92.0}),
    ("Demo 2: High-Risk Far-Ahead Weekday Couple", {"LeadTime": 140, "StaysInWeekendNights": 0, "StaysInWeekNights": 3, "Adults": 2, "Children": 0, "Babies": 0, "TotalOfSpecialRequests": 0, "BookingChanges": 0, "DaysInWaitingList": 0, "PreviousCancellations": 0, "ADR": 105.0}),
    ("Demo 3: Premium Extended-Stay Family", {"LeadTime": 135, "StaysInWeekendNights": 2, "StaysInWeekNights": 3, "Adults": 2, "Children": 2, "Babies": 0, "TotalOfSpecialRequests": 2, "BookingChanges": 0, "DaysInWaitingList": 0, "PreviousCancellations": 0, "ADR": 165.0}),
    ("Demo 4: Suspicious Extreme Outlier Booking", {"LeadTime": 400, "StaysInWeekendNights": 6, "StaysInWeekNights": 14, "Adults": 2, "Children": 0, "Babies": 2, "TotalOfSpecialRequests": 0, "BookingChanges": 5, "DaysInWaitingList": 90, "PreviousCancellations": 4, "ADR": 0.0}),
]


def _build_dbscan_bundle_entry(
    model: Any,
    eps: float,
    tree_res: dict[str, Any],
    *,
    feature_names: list[str],
    scaler: Any,
) -> dict[str, Any]:
    """Index Tuned DBSCAN core points with 1-NN kd_tree so unseen live bookings can be scored."""
    return {
        "eps": float(eps),
        "core_nn": NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(model.components_),
        "core_labels": model.labels_[model.core_sample_indices_],
        "tree": tree_res["tree"],
        "scaler": scaler,
        "feature_names": list(feature_names),
    }


def fit_and_save_bundle(
    data_path: Path = DATA_PATH,
    bundle_path: Path = BUNDLE_PATH,
    *,
    bookings: pd.DataFrame | None = None,
    tuned_km: dict[str, Any] | None = None,
    tuned_db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit both Tuned models + D6 Surrogate Trees on 100% of rows and export ONE compressed bundle."""
    df = load_bookings(data_path) if bookings is None else bookings
    t0 = time.perf_counter()

    # 1) Reuse fitted Tuned models from main.py if supplied; fit fresh when called standalone.
    km_res = fit_tuned_kmeans(df, n_clusters=TUNED_KMEANS_K, pca_components=TUNED_KMEANS_PCA, random_state=DEFAULT_SEED) if tuned_km is None else tuned_km
    db_res = fit_tuned_dbscan(df, eps=TUNED_DBSCAN_EPS, min_samples=TUNED_DBSCAN_MIN_SAMPLES) if tuned_db is None else tuned_db

    # 2) Grade (80/20) and fit (100%) Depth-6 surrogate trees for the 2 Tuned models only.
    trees = {
        "tuned_kmeans": train_and_score_surrogate_tree(km_res["X_raw"], km_res["labels"]),
        "tuned_dbscan_outliers": train_and_score_surrogate_tree(db_res["X_anom_raw"], db_res["labels"]),
    }

    # Compute each K-Means cluster's expected Cancel%, ADR, and Revenue directly at runtime.
    km_means = km_res["profile"]["numeric_means"].set_index("cluster")
    cluster_stats = {
        int(cid): {
            "expected_cancel_pct": round(float(r["IsCanceled"] * 100.0), 1),
            "expected_adr": round(float(r["ADR"]), 1),
            "expected_revenue": round(float(r["TotalRevenue"]), 1),
        }
        for cid, r in km_means.iterrows()
    }

    # 3) Save preprocessors, models, core index, and D6 trees into one compressed joblib bundle.
    bundle = {
        "metadata": {
            "data_path": str(data_path),
            "n_rows": len(df),
            "fit_scope": "100% full dataset (Tuned models only)",
            "build_seconds": round(time.perf_counter() - t0, 2),
            "tree_holdout_fidelity_pct": {k: round(t["holdout_accuracy_pct"], 2) for k, t in trees.items()},
        },
        "tuned_kmeans": {
            "preprocessor": km_res["preprocessor"],
            "model": km_res["model"],
            "feature_names": list(KMEANS_INPUT_FEATURES),
            "cluster_stats": cluster_stats,
            "tree": trees["tuned_kmeans"]["tree"],
        },
        "tuned_dbscan_outliers": _build_dbscan_bundle_entry(
            db_res["model"],
            TUNED_DBSCAN_EPS,
            trees["tuned_dbscan_outliers"],
            feature_names=DBSCAN_INPUT_FEATURES,
            scaler=db_res["scaler"],
        ),
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    return bundle


def load_bundle(bundle_path: Path = BUNDLE_PATH, *, force_rebuild: bool = False) -> dict[str, Any]:
    """Load saved bundle from disk, or build it from scratch if missing."""
    return joblib.load(bundle_path) if (not force_rebuild and bundle_path.exists()) else fit_and_save_bundle(bundle_path=bundle_path)


def normalize_booking_input(booking: dict[str, Any]) -> pd.DataFrame:
    """Validate and standardize 1 raw GUI/CLI booking dict into a 1-row DataFrame for the Tuned models."""
    lead_time = float(booking.get("LeadTime", 30.0))
    children, babies = float(booking.get("Children", 0.0)), float(booking.get("Babies", 0.0))

    if "TotalNights" in booking and "WeekendRatio" in booking:
        total_nights, weekend_ratio = float(booking["TotalNights"]), float(booking["WeekendRatio"])
        wknd_nights = float(booking.get("StaysInWeekendNights", round(total_nights * weekend_ratio)))
        week_nights = float(booking.get("StaysInWeekNights", max(0.0, total_nights - wknd_nights)))
    else:
        wknd_nights = float(booking.get("StaysInWeekendNights", 1.0))
        week_nights = float(booking.get("StaysInWeekNights", 2.0))
        total_nights = wknd_nights + week_nights
        weekend_ratio = wknd_nights / max(total_nights, 1.0)

    if "TotalGuests" in booking:
        total_guests = float(booking["TotalGuests"])
        adults = float(booking.get("Adults", max(1.0, total_guests - children - babies)))
    else:
        adults = float(booking.get("Adults", 2.0))
        total_guests = adults + children + babies

    if lead_time < 0 or total_nights < 0 or total_guests < 1 or not (0.0 <= weekend_ratio <= 1.0):
        raise ValueError("Invalid booking inputs: check LeadTime >= 0, Nights >= 0, Guests >= 1, WeekendRatio in [0,1].")

    return pd.DataFrame([{
        "LeadTime": lead_time,
        "StaysInWeekendNights": wknd_nights,
        "StaysInWeekNights": week_nights,
        "TotalNights": total_nights,
        "WeekendRatio": weekend_ratio,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "TotalGuests": total_guests,
        "TotalOfSpecialRequests": float(booking.get("TotalOfSpecialRequests", 0.0)),
        "BookingChanges": float(booking.get("BookingChanges", 0.0)),
        "DaysInWaitingList": float(booking.get("DaysInWaitingList", 0.0)),
        "PreviousCancellations": float(booking.get("PreviousCancellations", 0.0)),
        # ADR is optional and used strictly for post-flagging audit trigger display, never as a clustering input.
        "ADR": float(booking.get("ADR", 105.0)),
    }])


def _predict_dbscan_point(X_pt: np.ndarray, entry: dict[str, Any]) -> tuple[int, float]:
    """Find nearest core point: within eps -> inherit its cluster, else -> -1 outlier."""
    dists, indices = entry["core_nn"].kneighbors(X_pt)
    min_dist = float(dists[0][0])
    return (int(entry["core_labels"][int(indices[0][0])]) if min_dist <= float(entry["eps"]) else -1), min_dist


def predict_booking(booking: dict[str, Any], *, bundle: dict[str, Any] | None = None, bundle_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Compare Direct Predict vs Depth-6 Surrogate Tree across the 2 Tuned models."""
    loaded = load_bundle(bundle_path) if bundle is None else bundle
    row_df = normalize_booking_input(booking)
    t0 = time.perf_counter()

    fidelities = loaded["metadata"]["tree_holdout_fidelity_pct"]
    models_out: dict[str, dict[str, Any]] = {}

    # 1) Score Tuned K-Means and attach persona name, runtime outcomes, and hotel action.
    km_entry = loaded["tuned_kmeans"]
    km_raw = row_df[km_entry["feature_names"]]
    km_direct = int(km_entry["model"].predict(np.asarray(km_entry["preprocessor"].transform(km_raw), dtype=float))[0])
    km_tree = explain_tree_row(km_raw, km_entry["tree"], km_entry["feature_names"])
    km_persona, km_stats = KMEANS_PERSONAS[km_direct], km_entry["cluster_stats"][km_direct]
    models_out["tuned_kmeans"] = {
        "direct_cluster": km_direct,
        "tree_cluster": int(km_tree["predicted_cluster"]),
        "agrees": km_direct == int(km_tree["predicted_cluster"]),
        "leaf_purity_pct": round(km_tree["leaf_purity_pct"], 1),
        "leaf_samples": km_tree["leaf_samples"],
        "rule_path": km_tree["rule_path"],
        "holdout_fidelity_pct": fidelities["tuned_kmeans"],
        "persona_name": km_persona["name"],
        **km_stats,
        "action": km_persona["action"],
    }

    # 2) Score Tuned DBSCAN outlier status, z-score, and concrete audit triggers.
    db_entry = loaded["tuned_dbscan_outliers"]
    db_raw = row_df[db_entry["feature_names"]]
    db_std = db_entry["scaler"].transform(db_raw.to_numpy(dtype=float))
    (db_direct, db_dist), db_tree = _predict_dbscan_point(db_std, db_entry), explain_tree_row(db_raw, db_entry["tree"], db_entry["feature_names"])
    triggers, _ = assign_audit_triggers(row_df)
    is_dir_anom, is_tree_anom = db_direct == -1, int(db_tree["predicted_cluster"]) == -1
    models_out["tuned_dbscan_outliers"] = {
        "direct_cluster": db_direct,
        "direct_status": "FLAGGED ANOMALY (-1)" if is_dir_anom else f"NORMAL (Cluster {db_direct})",
        "tree_cluster": int(db_tree["predicted_cluster"]),
        "tree_status": "FLAGGED ANOMALY (-1)" if is_tree_anom else f"NORMAL (Cluster {int(db_tree['predicted_cluster'])})",
        "agrees_exact": db_direct == int(db_tree["predicted_cluster"]),
        "agrees_anomaly_flag": is_dir_anom == is_tree_anom,
        "nearest_core_dist": round(db_dist, 4),
        "eps": float(db_entry["eps"]),
        "z_norm": round(float(np.linalg.norm(db_std[0])), 2),
        "audit_triggers": str(triggers.iloc[0]) if (is_dir_anom or is_tree_anom) else "None (Within Normal Bounds)",
        "leaf_purity_pct": round(db_tree["leaf_purity_pct"], 1),
        "leaf_samples": db_tree["leaf_samples"],
        "rule_path": db_tree["rule_path"],
        "holdout_fidelity_pct": fidelities["tuned_dbscan_outliers"],
    }

    return {"normalized_input": row_df.iloc[0].to_dict(), "models": models_out, "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def format_prediction_report(result: dict[str, Any], label: str | None = None) -> str:
    """Format a prediction report as a clean ASCII Direct vs D6 Tree comparison table for the Tuned models."""
    inp, m = result["normalized_input"], result["models"]
    lines = [
        f"=== {label or 'Live Booking Prediction + Depth-6 Tree Comparison (Tuned Models)'} ===",
        (
            f"Raw Input   : Lead={inp['LeadTime']:.0f}d, Nights={inp['TotalNights']:.0f} "
            f"(WkndRatio={inp['WeekendRatio']:.2f}), Guests={inp['TotalGuests']:.0f} "
            f"(Babies={inp['Babies']:.0f}), Req={inp['TotalOfSpecialRequests']:.0f}, "
            f"Chg={inp['BookingChanges']:.0f}, Wait={inp['DaysInWaitingList']:.0f}d, "
            f"PrevC={inp['PreviousCancellations']:.0f}, ADR=EUR {inp['ADR']:.1f}"
        ),
        "Model                    | Direct Predict        | D6 Tree Predict       | Match | Purity | Key Note / Audit",
        "-" * 108,
    ]
    specs = [
        ("Tuned KMeans (K=7)", "tuned_kmeans", lambda d: f"Cluster {d['direct_cluster']}", lambda d: f"Cluster {d['tree_cluster']}"),
        ("Tuned DBSCAN Outliers", "tuned_dbscan_outliers", lambda d: d["direct_status"], lambda d: d["tree_status"]),
    ]
    for disp_name, key, f_dir, f_tree in specs:
        d = m[key]
        ok = "YES" if d.get("agrees", d.get("agrees_anomaly_flag")) else "NO"
        if key == "tuned_kmeans":
            note = f"{d['persona_name']} (Cancel {d['expected_cancel_pct']}%, Rev EUR {d['expected_revenue']:.0f})"
        else:
            note = f"z={d['z_norm']:.2f} | Triggers: {d['audit_triggers']}"
        lines.append(f"{disp_name:<24} | {f_dir(d):<21} | {f_tree(d):<21} | {ok:<5} | {d['leaf_purity_pct']:5.1f}% | {note}")

    tk, td = m["tuned_kmeans"], m["tuned_dbscan_outliers"]
    lines.extend([
        f"Tuned KMeans Action      : {tk['action']}",
        f"Tuned KMeans Tree Rule   : {tk['rule_path']}",
        f"Tuned DBSCAN Tree Rule   : {td['rule_path']}",
        f"Total Inference Time     : {result['inference_ms']:.2f} ms",
    ])
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for building the Tuned-only bundle or predicting showcase/custom bookings."""
    parser = argparse.ArgumentParser(description="Tuned-model live prediction & D6 Decision Tree comparator.")
    parser.add_argument("--build-bundle", action="store_true", help="Fit Tuned models on 100% of rows and save bundle.")
    parser.add_argument("--demo-all", action="store_true", help="Run the 4 contrasting showcase bookings.")
    parser.add_argument("--bundle", type=Path, default=BUNDLE_PATH, help="Path to models_bundle.joblib.")
    for flag, kw in [
        ("--lead-time", {"type": float, "default": None}),
        ("--weekend-nights", {"type": float, "default": None}),
        ("--week-nights", {"type": float, "default": None}),
        ("--adults", {"type": float, "default": None}),
        ("--children", {"type": float, "default": 0.0}),
        ("--babies", {"type": float, "default": 0.0}),
        ("--requests", {"type": float, "default": 0.0}),
        ("--changes", {"type": float, "default": 0.0}),
        ("--waitlist", {"type": float, "default": 0.0}),
        ("--prev-cancels", {"type": float, "default": 0.0}),
        ("--adr", {"type": float, "default": 105.0}),
    ]:
        parser.add_argument(flag, **kw)
    args = parser.parse_args()

    bundle = load_bundle(args.bundle, force_rebuild=args.build_bundle)
    meta = bundle["metadata"]
    print(f"Bundle Ready -> {args.bundle} ({args.bundle.stat().st_size / (1024.0 * 1024.0):.2f} MB | {meta['n_rows']:,} rows | {meta['fit_scope']} | build={meta['build_seconds']}s)")
    print(f"Holdout D6 Tree Fidelities (%): {meta['tree_holdout_fidelity_pct']}\n")

    if args.lead_time is not None:
        custom = {
            "LeadTime": args.lead_time,
            "StaysInWeekendNights": 1.0 if args.weekend_nights is None else args.weekend_nights,
            "StaysInWeekNights": 2.0 if args.week_nights is None else args.week_nights,
            "Adults": 2.0 if args.adults is None else args.adults,
            "Children": args.children,
            "Babies": args.babies,
            "TotalOfSpecialRequests": args.requests,
            "BookingChanges": args.changes,
            "DaysInWaitingList": args.waitlist,
            "PreviousCancellations": args.prev_cancels,
            "ADR": args.adr,
        }
        print(format_prediction_report(predict_booking(custom, bundle=bundle), label="Custom Live Booking"))
    elif args.demo_all or not args.build_bundle:
        for title, b_dict in DEMO_BOOKINGS:
            print(format_prediction_report(predict_booking(b_dict, bundle=bundle), label=title), "\n", sep="")


if __name__ == "__main__":
    main()
