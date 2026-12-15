"""Service layer connecting the 3D UI to saved outputs, artifacts, or mock stubs."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
ARTIFACTS_DIR = ROOT / "artifacts"

_ARTIFACT_CACHE: dict[str, Any] = {}


def _load_artifact(task: str) -> Any | None:
    """Return a cached joblib artifact if present under artifacts/<task>/."""
    if task in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[task]

    task_dir = ARTIFACTS_DIR / task
    if not task_dir.is_dir():
        return None
    candidates = sorted(task_dir.glob("*.joblib"))
    if not candidates:
        return None
    artifact = joblib.load(candidates[0])
    _ARTIFACT_CACHE[task] = artifact
    return artifact


def reload_artifact(task: str) -> dict[str, Any]:
    """Clear cache and attempt to load the latest saved artifact for a task."""
    _ARTIFACT_CACHE.pop(task, None)
    artifact = _load_artifact(task)
    task_dir = ARTIFACTS_DIR / task
    files = [p.name for p in sorted(task_dir.glob("*.joblib"))] if task_dir.is_dir() else []
    return {
        "task": task,
        "artifact_loaded": artifact is not None,
        "artifact_files": files,
        "mode": "artifact" if artifact is not None else "mock",
    }


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    df = pd.read_csv(path)
    return df.replace({np.nan: None}).to_dict(orient="records")


def _list_figures(task: str) -> list[dict[str, str]]:
    fig_dir = OUTPUTS_DIR / task / "figures"
    if not fig_dir.is_dir():
        return []
    return [
        {"name": p.stem.replace("_", " ").title(), "url": f"/outputs/{task}/figures/{p.name}"}
        for p in sorted(fig_dir.glob("*.png"))
    ]


@lru_cache(maxsize=1)
def get_dataset_overview() -> dict[str, Any]:
    """Return summary metadata and basic statistics for the H2 City Hotel dataset."""
    raw_path = DATA_DIR / "precleaned" / "H2.csv"
    cleaned2_path = DATA_DIR / "cleaned" / "H2_cleaned2.csv"
    cleaned3_path = DATA_DIR / "cleaned" / "H2_cleaned3.csv"

    target_path = cleaned2_path if cleaned2_path.is_file() else raw_path
    stats: dict[str, Any] = {
        "source_name": "Hotel Booking Demand — City Hotel (H2)",
        "raw_rows": 79330,
        "raw_columns": 31,
        "datasets": [
            {"file": "data/precleaned/H2.csv", "exists": raw_path.is_file(), "rows": 79330, "note": "Original H2 source"},
            {"file": "data/cleaned/H2_cleaned2.csv", "exists": cleaned2_path.is_file(), "rows": 79162, "note": "Cleaned, duplicates retained (Classification)"},
            {"file": "data/cleaned/H2_cleaned3.csv", "exists": cleaned3_path.is_file(), "rows": 53273, "note": "Cleaned, exact duplicates removed"},
        ],
    }

    if target_path.is_file():
        df = pd.read_csv(target_path, skipinitialspace=True)
        stats["active_dataset"] = target_path.name
        stats["active_rows"] = int(len(df))
        stats["active_columns"] = int(df.shape[1])
        stats["cancellation_rate_pct"] = round(float(df["IsCanceled"].mean() * 100), 2)
        stats["adr_mean"] = round(float(df["ADR"].mean()), 2)
        stats["adr_median"] = round(float(df["ADR"].median()), 2)
        stats["lead_time_median"] = round(float(df["LeadTime"].median()), 1)
        stats["top_segments"] = (
            df["MarketSegment"].astype(str).str.strip().value_counts().head(5).to_dict()
        )
    return stats


def get_task_summary(task: str) -> dict[str, Any]:
    """Return comparison tables, tuning info, figures, and artifact status for a task."""
    artifact_info = reload_artifact(task) if task not in _ARTIFACT_CACHE else {
        "task": task,
        "artifact_loaded": _ARTIFACT_CACHE[task] is not None,
        "artifact_files": [p.name for p in sorted((ARTIFACTS_DIR / task).glob("*.joblib"))]
        if (ARTIFACTS_DIR / task).is_dir() else [],
        "mode": "artifact",
    }

    if task == "classification":
        baseline = _read_csv_records(OUTPUTS_DIR / "classification" / "tables" / "grouped_holdout_baseline_comparison.csv")
        dim_red = _read_csv_records(OUTPUTS_DIR / "classification" / "tables" / "dim_reduction_cv_comparison.csv")
        tuning = _read_csv_records(OUTPUTS_DIR / "classification" / "tables" / "tuning_comparison.csv")
        return {
            **artifact_info,
            "title": "Task B — Classification (IsCanceled)",
            "target": "IsCanceled (1 = Canceled, 0 = Not Canceled)",
            "prediction_point": "Booking creation (12 booking-time features, grouped 5-fold CV on H2_cleaned2.csv)",
            "selected_model": {
                "name": "HistGradientBoostingClassifier (Baseline Reference)",
                "criterion": "Highest grouped-CV ROC-AUC (0.8276) & PR-AUC (0.8168) before tuning",
                "status": "Development CV complete + PCA/LDA complete; tuning & final test pending",
            },
            "baseline_comparison": baseline,
            "dim_reduction_comparison": dim_red,
            "tuning_comparison": tuning,
            "figures": _list_figures("classification"),
        }

    if task == "regression":
        return {
            **artifact_info,
            "title": "Task A — Regression (ADR)",
            "target": "ADR (Average Daily Rate in EUR)",
            "prediction_point": "Booking creation (excluding post-booking & checkout fields)",
            "selected_model": {
                "name": "Regression Pipeline (Mock Stub — Connect Regression Branch)",
                "criterion": "Lowest validation MAE / RMSE and highest R²",
                "status": "Awaiting merged regression artifacts & comparison tables",
            },
            "baseline_comparison": [
                {"model": "LinearRegression (Milestone 1 ref)", "mae": 15.19, "rmse": 22.91, "r2": 0.7070, "status": "Mock/Reference"}
            ],
            "dim_reduction_comparison": [],
            "tuning_comparison": [],
            "figures": _list_figures("regression"),
        }

    if task == "clustering":
        return {
            **artifact_info,
            "title": "Task C — Unsupervised Clustering",
            "target": "Natural booking segments (11 booking-time attributes, no IsCanceled)",
            "prediction_point": "Unsupervised segmentation at booking time",
            "selected_model": {
                "name": "K-Means K=8 (Mock Stub — Connect Clustering Branch)",
                "criterion": "Silhouette Score (0.1800), Davies-Bouldin (1.4102), and cluster balance",
                "status": "Awaiting merged clustering artifacts, DBSCAN/GMM & 2D PCA plots",
            },
            "baseline_comparison": [
                {"model": "K-Means (K=3 baseline)", "silhouette": 0.1534, "davies_bouldin": 1.9447, "smallest_pct": 9.20},
                {"model": "K-Means (K=8 candidate)", "silhouette": 0.1800, "davies_bouldin": 1.4102, "smallest_pct": 0.69},
            ],
            "dim_reduction_comparison": [],
            "tuning_comparison": [],
            "figures": _list_figures("clustering"),
        }

    raise ValueError(f"Unsupported task: {task}")


def _prepare_row_df(booking: BookingInput) -> pd.DataFrame:
    row = booking.model_dump()
    row["TotalGuests"] = row["Adults"] + row["Children"] + row["Babies"]
    row["TotalNights"] = row["StaysInWeekendNights"] + row["StaysInWeekNights"]
    return pd.DataFrame([row])


def _mock_predict_df(task: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    """Deterministic heuristic mock predictions used only until real artifacts are saved."""
    results = []
    for _, r in df.iterrows():
        lead = float(r.get("LeadTime", 30) or 0)
        nights = float(r.get("StaysInWeekendNights", 1) or 0) + float(r.get("StaysInWeekNights", 2) or 0)
        guests = float(r.get("Adults", 2) or 0) + float(r.get("Children", 0) or 0) + float(r.get("Babies", 0) or 0)
        seg = str(r.get("MarketSegment", "Online TA"))
        room = str(r.get("ReservedRoomType", "A"))

        if task == "classification":
            score = 0.22 + min(lead / 365.0, 0.45) + (0.18 if seg == "Groups" else 0.0) - (0.12 if seg == "Direct" else 0.0)
            prob = float(np.clip(score, 0.05, 0.95))
            label = int(prob >= 0.5)
            results.append({
                "predicted_is_canceled": label,
                "label_text": "Canceled" if label == 1 else "Not Canceled",
                "cancellation_probability": round(prob, 4),
            })
        elif task == "regression":
            base = 92.0 + 10.0 * guests + (18.0 if room in {"D", "E", "F", "G"} else 0.0) + min(lead * 0.05, 20.0)
            results.append({"predicted_adr": round(float(base), 2), "stay_nights": int(nights)})
        else:
            if float(r.get("Children", 0) or 0) > 0:
                cluster_id, segment = 4, "Family Bookings"
            elif lead >= 120:
                cluster_id, segment = 1, "Advance Planners"
            elif nights <= 2 and guests <= 1:
                cluster_id, segment = 0, "Short-Stay Solo"
            else:
                cluster_id, segment = 2, "Standard Leisure / Couples"
            results.append({"cluster_id": cluster_id, "segment_label": segment})
    return results


def predict_single(task: str, booking: BookingInput) -> dict[str, Any]:
    """Run single-entry prediction using saved artifact if available, else mock fallback."""
    df = _prepare_row_df(booking)
    artifact = _load_artifact(task)

    if artifact is not None and hasattr(artifact, "predict"):
        pred = artifact.predict(df)[0]
        details: dict[str, Any] = {}
        if task == "classification" and hasattr(artifact, "predict_proba"):
            prob = float(artifact.predict_proba(df)[0][1])
            details = {"cancellation_probability": round(prob, 4), "label_text": "Canceled" if int(pred) == 1 else "Not Canceled"}
        return {"task": task, "mode": "artifact", "prediction": pred.item() if hasattr(pred, "item") else pred, "details": details}

    mock = _mock_predict_df(task, df)[0]
    primary_key = {
        "classification": "predicted_is_canceled",
        "regression": "predicted_adr",
        "clustering": "cluster_id",
    }[task]
    return {
        "task": task,
        "mode": "mock",
        "prediction": mock[primary_key],
        "details": {**mock, "note": "Mock preview — connect saved joblib artifact to switch to live model inference."},
    }


def predict_csv(task: str, raw_bytes: bytes) -> dict[str, Any]:
    """Run batch prediction on an uploaded CSV file."""
    df = pd.read_csv(BytesIO(raw_bytes), skipinitialspace=True)
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    if "TotalGuests" not in df.columns and {"Adults", "Children", "Babies"}.issubset(df.columns):
        df["TotalGuests"] = df["Adults"].fillna(0) + df["Children"].fillna(0) + df["Babies"].fillna(0)
    if "TotalNights" not in df.columns and {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(df.columns):
        df["TotalNights"] = df["StaysInWeekendNights"].fillna(0) + df["StaysInWeekNights"].fillna(0)

    artifact = _load_artifact(task)
    mode = "artifact" if (artifact is not None and hasattr(artifact, "predict")) else "mock"

    if mode == "artifact":
        preds = artifact.predict(df)
        out_df = df.copy()
        if task == "classification":
            out_df["predicted_is_canceled"] = preds
            if hasattr(artifact, "predict_proba"):
                out_df["cancellation_probability"] = np.round(artifact.predict_proba(df)[:, 1], 4)
        elif task == "regression":
            out_df["predicted_adr"] = np.round(preds, 2)
        else:
            out_df["cluster_id"] = preds
    else:
        mock_rows = pd.DataFrame(_mock_predict_df(task, df))
        out_df = pd.concat([df.reset_index(drop=True), mock_rows], axis=1)

    if task == "classification":
        summary = {
            "predicted_canceled_count": int((out_df["predicted_is_canceled"] == 1).sum()),
            "predicted_canceled_pct": round(float((out_df["predicted_is_canceled"] == 1).mean() * 100), 2),
        }
    elif task == "regression":
        summary = {
            "mean_predicted_adr": round(float(out_df["predicted_adr"].mean()), 2),
            "min_predicted_adr": round(float(out_df["predicted_adr"].min()), 2),
            "max_predicted_adr": round(float(out_df["predicted_adr"].max()), 2),
        }
    else:
        summary = {"cluster_counts": out_df["cluster_id"].value_counts().sort_index().to_dict()}

    preview_cols = [c for c in ["LeadTime", "ArrivalDateMonth", "MarketSegment", "ReservedRoomType", "TotalGuests", "TotalNights"] if c in out_df.columns]
    pred_cols = [c for c in ["predicted_is_canceled", "label_text", "cancellation_probability", "predicted_adr", "cluster_id", "segment_label"] if c in out_df.columns]
    preview = out_df[preview_cols + pred_cols].head(25).replace({np.nan: None}).to_dict(orient="records")

    return {
        "task": task,
        "mode": mode,
        "total_rows": int(len(out_df)),
        "summary": summary,
        "preview": preview,
    }
