"""Service layer connecting the 3D UI to saved outputs, artifacts, or mock stubs."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.schemas import BookingInput

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
ARTIFACTS_DIR = ROOT / "artifacts"
CLASSIFICATION_FINAL = OUTPUTS_DIR / "classification" / "final_evaluation_extended"
CLASSIFICATION_THRESHOLD = 0.5
CLASSIFICATION_MODELS = CLASSIFICATION_FINAL / "models"

_ARTIFACT_CACHE: dict[str, Any] = {}

CLASSIFICATION_DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Histogram Gradient Boosting",
    "mlp": "Small MLP",
    "catboost": "CatBoost",
    "svm_rbf": "RBF SVM",
}

TOTAL_COMPONENTS = {
    "TotalGuests": ["Adults", "Children", "Babies"],
    "TotalNights": ["StaysInWeekendNights", "StaysInWeekNights"],
}


def _required_booking_inputs(features: list[str]) -> list[str]:
    """Expand engineered totals into raw single-booking fields, without duplicates."""
    return list(dict.fromkeys(field for name in features
                              for field in TOTAL_COMPONENTS.get(name, [name])))


def _classification_evaluation():
    """Read a completed frozen evaluation; never fall back to obsolete results."""
    metadata_path = CLASSIFICATION_FINAL / "evaluation_metadata.json"
    configs_path = CLASSIFICATION_FINAL / "frozen_configs.json"
    comparison_path = CLASSIFICATION_FINAL / "final_test_comparison.csv"
    if not all(path.is_file() for path in (metadata_path, configs_path, comparison_path)):
        raise FileNotFoundError("Complete final_evaluation before loading the classification model.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    configs = json.loads(configs_path.read_text(encoding="utf-8"))
    rows = _read_csv_records(comparison_path)
    name = metadata.get("preferred_model")
    if (name not in configs or name not in CLASSIFICATION_DISPLAY_NAMES
            or not configs or {r.get("model") for r in rows} != set(configs)
            or len(rows) != len(configs)
            or metadata.get("decision_threshold") != CLASSIFICATION_THRESHOLD
            or any(r.get("threshold") != CLASSIFICATION_THRESHOLD for r in rows)
            or any(c.get("threshold") != CLASSIFICATION_THRESHOLD for c in configs.values())):
        raise ValueError("Incomplete or inconsistent frozen classification evaluation.")
    return metadata, configs, rows



def _load_artifact(task: str) -> Any | None:
    """Load and cache the selected classifier, or the other task’s existing artifact."""
    if task in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[task]

    if task == "classification":
        try:
            metadata, configs, _ = _classification_evaluation()
            name = metadata["preferred_model"]
            config = configs[name]
            if metadata["sklearn_version"] != sklearn.__version__:
                raise ValueError(f"Use scikit-learn {metadata['sklearn_version']} (artifact version); installed: {sklearn.__version__}.")
            if name == "catboost":
                expected_version = metadata.get("catboost_version")
                if expected_version is None or expected_version != version("catboost"):
                    raise ValueError(f"Use CatBoost {expected_version} (artifact version).")
            path = CLASSIFICATION_MODELS / f"{name}.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Missing frozen model: {path.relative_to(ROOT)}")
            artifact = joblib.load(path)
            if not isinstance(artifact, dict) or artifact.get("model_name") != name:
                raise ValueError("Unexpected classification artifact format or model.")
            for key in ("features", "encoding", "threshold", "best_params"):
                if artifact.get(key) != config[key]:
                    raise ValueError(f"Artifact does not match frozen configuration: {key}.")
            if artifact.get("sklearn_version") != sklearn.__version__ or artifact.get("positive_class") != 1:
                raise ValueError("Unexpected artifact version or positive class.")
            if name == "catboost" and artifact.get("catboost_version") != expected_version:
                raise ValueError("CatBoost artifact version differs from evaluation metadata.")
            from classification.features import ALL_CANDIDATE_FEATURES
            features = artifact["features"]
            pipeline = artifact["pipeline"]
            if (not features or len(set(features)) != len(features)
                    or not set(features).issubset(ALL_CANDIDATE_FEATURES)
                    or not hasattr(pipeline, "predict_proba")
                    or list(pipeline.feature_names_in_) != features
                    or 1 not in pipeline.classes_):
                raise ValueError("Invalid fitted pipeline or feature order.")
        except Exception as exc:
            raise RuntimeError(f"Cannot load classification artifact: {exc}") from exc
        _ARTIFACT_CACHE[task] = artifact
        return artifact

    task_dir = ARTIFACTS_DIR / task
    if not task_dir.is_dir():
        return None
    candidates = sorted(task_dir.glob("*.joblib"))
    if not candidates:
        return None
    artifact = joblib.load(candidates[0])
    _ARTIFACT_CACHE[task] = artifact
    return artifact


def _artifact_status(task: str) -> dict[str, Any]:
    task_dir = CLASSIFICATION_MODELS if task == "classification" else ARTIFACTS_DIR / task
    error = None
    try:
        artifact = _load_artifact(task)
    except RuntimeError as exc:
        if task != "classification":
            raise
        artifact = None
        error = str(exc)
    files = [p.name for p in sorted(task_dir.glob("*.joblib"))] if task_dir.is_dir() else []
    return {
        "task": task,
        "artifact_loaded": artifact is not None,
        "artifact_files": files,
        "artifact_directory": task_dir.relative_to(ROOT).as_posix(),
        "mode": "artifact" if artifact is not None else ("unavailable" if task == "classification" else "mock"),
        "artifact_error": error,
        **({
            "model_name": artifact["model_name"] if artifact is not None else None,
            "features": artifact["features"] if artifact is not None else [],
            "required_inputs": _required_booking_inputs(artifact["features"]) if artifact is not None else [],
            "threshold": CLASSIFICATION_THRESHOLD,
        } if task == "classification" else {}),
    }


def reload_artifact(task: str) -> dict[str, Any]:
    """Clear cache and reload the saved artifact for a task."""
    _ARTIFACT_CACHE.pop(task, None)
    return _artifact_status(task)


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
    artifact_info = _artifact_status(task)

    if task == "classification":
        tables = OUTPUTS_DIR / "classification" / "tables"
        selection = tables / "feature_selection"
        tuning = _read_csv_records(selection / "tuning" / "retuning_comparison.csv")
        nested = _read_csv_records(selection / "nested_selection_summary.csv")
        # Read current per-model feature-selection records, not old threshold experiments.
        feature_sets = []
        for path in sorted(selection.glob("*/selected_config.json")):
            config = json.loads(path.read_text(encoding="utf-8"))
            feature_sets.append({
                "model": config["model"], "n_features": len(config["features"]),
                "features": ", ".join(config["features"]), "encoding": config["encoding"],
            })
        figures = [
            {"name": "Feature Importance — " + p.stem.replace("_", " ").title(),
             "url": "/outputs/" + p.relative_to(OUTPUTS_DIR).as_posix()}
            for p in sorted((OUTPUTS_DIR / "classification" / "figures" / "feature_selection").glob("*.png"))
        ]
        final = []
        overlap = []
        selected_model = {"name": "No completed frozen evaluation",
                          "criterion": "Highest eligible development CV ROC-AUC",
                          "status": "Final evaluation not available"}
        try:
            metadata, configs, final = _classification_evaluation()
            name = metadata["preferred_model"]
            config = configs[name]
            selected_model = {
                "name": CLASSIFICATION_DISPLAY_NAMES[name],
                "criterion": f"Selected before testing: validation ROC-AUC {config['cv_mean_validation_roc_auc']:.4f}; mean CV gap ≤ 0.02; threshold 0.50",
                "status": "Final comparison complete" if artifact_info["artifact_loaded"] else "Evaluation complete; inference artifact unavailable",
                "features": config["features"],
                "encoding": config["encoding"],
            }
            feature_sets = [
                {"model": model, "n_features": len(cfg["features"]),
                 "features": ", ".join(cfg["features"]), "encoding": cfg["encoding"]}
                for model, cfg in configs.items()
            ]
            overlap = [
                {"model": model, "matching_test_rows": entry["matching_test_rows"],
                 "test_pattern_overlap_fraction": entry["fraction"]}
                for model, entry in metadata.get("selected_predictor_pattern_overlap", {}).items()
                if model in configs
            ]
            figures.extend({
                "name": "Final Test — " + p.stem.replace("_", " ").title(),
                "url": "/outputs/" + p.relative_to(OUTPUTS_DIR).as_posix(),
            } for p in sorted((CLASSIFICATION_FINAL / "figures").glob("*.png")))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            selected_model["status"] = str(exc)
        return {
            **artifact_info,
            "title": "Task B — Classification (IsCanceled)",
            "target": "IsCanceled (1 = Canceled, 0 = Not Canceled)",
            "prediction_point": "Pre-check-in and before the cancellation outcome is known (course assumption)",
            "selected_model": selected_model,
            "baseline_comparison": nested,
            "feature_comparison": feature_sets,
            "dim_reduction_comparison": _read_csv_records(tables / "dim_reduction_cv_comparison.csv"),
            "tuning_comparison": tuning,
            "final_test_comparison": final,
            "predictor_pattern_overlap": overlap,
            "figures": figures,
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


def _classification_predictions(df: pd.DataFrame, artifact: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Prepare H2 inputs for the already-fitted pipeline; never fit at inference."""
    from classification.features import (
        NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES,
        EXTRA_NUMERIC_FEATURES, EXTRA_CATEGORICAL_FEATURES,
        ADDITIONAL_NUMERIC_CANDIDATES,
    )

    work = df.copy()
    features = artifact["features"]
    numeric = set(NUMERIC_FEATURES + EXTRA_NUMERIC_FEATURES + BINARY_FEATURES + ADDITIONAL_NUMERIC_CANDIDATES)
    categorical = set(CATEGORICAL_FEATURES + EXTRA_CATEGORICAL_FEATURES)

    def counts(column):
        values = pd.to_numeric(work[column], errors="raise")
        if (values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all()
                or (values < 0).any() or (values % 1 != 0).any()):
            raise ValueError(f"{column} must contain nonnegative whole numbers with no missing values.")
        return values

    for total, components in TOTAL_COMPONENTS.items():
        if total not in features:
            continue
        if all(c in work.columns for c in components):
            work[total] = sum(counts(c) for c in components)
        elif total not in work.columns:
            raise ValueError(f"Supply {total} or all of {', '.join(components)}.")

    missing = [c for c in features if c not in work.columns]
    if missing:
        raise ValueError(f"Missing classification inputs: {', '.join(missing)}")
    for column in features:
        if column in numeric:
            work[column] = counts(column)
        elif column in categorical:
            values = work[column].astype("string").str.strip()
            if column in {"Agent", "Company"}:
                # CSV readers may turn numeric identifiers into 9.0, 14.0, etc.
                values = values.str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
            if column == "Country":
                values = values.str.upper().replace("UNKNOWN", "Unknown")
            work[column] = values.replace("", "Unknown").fillna("Unknown").astype(object)
        else:
            raise ValueError(f"Unexpected model feature: {column}")

    if "TotalGuests" in features and (work["TotalGuests"] <= 0).any():
        raise ValueError("A booking must contain at least one guest.")
    limits = {
        "IsRepeatedGuest": (0, 1), "TotalOfSpecialRequests": (0, 5),
        "ArrivalDateYear": (1900, 2100), "ArrivalDateWeekNumber": (1, 53),
        "ArrivalDateDayOfMonth": (1, 31),
    }
    for column, (low, high) in limits.items():
        if column in features and not work[column].between(low, high).all():
            raise ValueError(f"{column} must be between {low} and {high}.")

    pipeline = artifact["pipeline"]
    positive_index = list(pipeline.classes_).index(artifact["positive_class"])
    probabilities = pipeline.predict_proba(work[features])[:, positive_index]
    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced invalid scores.")
    labels = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
    return work, probabilities, labels


def _require_classification_artifact():
    artifact = _load_artifact("classification")
    if artifact is None:
        raise FileNotFoundError(
            "No completed frozen classifier loaded from final_evaluation_extended/models. "
            "Restore the evaluation and its saved model before predicting."
        )
    return artifact


def _mock_predict_df(task: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    """Deterministic heuristic mock predictions used only until real artifacts are saved."""
    results = []
    for _, r in df.iterrows():
        lead = float(r.get("LeadTime", 30) or 0)
        nights = float(r.get("StaysInWeekendNights", 1) or 0) + float(r.get("StaysInWeekNights", 2) or 0)
        guests = float(r.get("Adults", 2) or 0) + float(r.get("Children", 0) or 0) + float(r.get("Babies", 0) or 0)
        seg = str(r.get("MarketSegment", "Online TA"))
        room = str(r.get("ReservedRoomType", "A"))

        if task == "regression":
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
    if task == "classification":
        artifact = _require_classification_artifact()
        required = _required_booking_inputs(artifact["features"])
        values = booking.model_dump()
        missing = [name for name in required if name not in booking.model_fields_set
                   or values.get(name) is None
                   or (isinstance(values[name], str) and not values[name].strip())]
        if missing:
            raise ValueError("Enter required booking fields: " + ", ".join(missing)
                             + ". Use Unknown for an unknown category.")
        _, probabilities, labels = _classification_predictions(df, artifact)
        label = int(labels[0])
        return {
            "task": task, "mode": "artifact", "prediction": label,
            "details": {
                "predicted_is_canceled": label,
                "label_text": "Canceled" if label else "Not Canceled",
                "cancellation_probability": float(probabilities[0]),
                "threshold": CLASSIFICATION_THRESHOLD,
                "model": artifact["model_name"],
                "note": "Computed using the frozen trained pipeline. The cancellation score is not independently calibrated.",
            },
        }
    # Preserve the original input columns for the other two tasks.
    df = df.drop(columns=["Country", "TotalOfSpecialRequests", "Company", "DepositType",
                          "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"], errors="ignore")
    artifact = _load_artifact(task)

    if artifact is not None and hasattr(artifact, "predict"):
        pred = artifact.predict(df)[0]
        details: dict[str, Any] = {}
        return {"task": task, "mode": "artifact", "prediction": pred.item() if hasattr(pred, "item") else pred, "details": details}

    mock = _mock_predict_df(task, df)[0]
    primary_key = {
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

    if task != "classification" and "TotalGuests" not in df.columns and {"Adults", "Children", "Babies"}.issubset(df.columns):
        df["TotalGuests"] = df["Adults"].fillna(0) + df["Children"].fillna(0) + df["Babies"].fillna(0)
    if task != "classification" and "TotalNights" not in df.columns and {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(df.columns):
        df["TotalNights"] = df["StaysInWeekendNights"].fillna(0) + df["StaysInWeekNights"].fillna(0)

    if task == "classification":
        artifact = _require_classification_artifact()
        out_df, probabilities, preds = _classification_predictions(df, artifact)
        mode = "artifact"
        out_df["predicted_is_canceled"] = preds
        out_df["label_text"] = np.where(preds == 1, "Canceled", "Not Canceled")
        out_df["cancellation_probability"] = probabilities
    else:
        artifact = _load_artifact(task)
        mode = "artifact" if (artifact is not None and hasattr(artifact, "predict")) else "mock"

    if task != "classification" and mode == "artifact":
        preds = artifact.predict(df)
        out_df = df.copy()
        if task == "regression":
            out_df["predicted_adr"] = np.round(preds, 2)
        else:
            out_df["cluster_id"] = preds
    elif task != "classification":
        mock_rows = pd.DataFrame(_mock_predict_df(task, df))
        out_df = pd.concat([df.reset_index(drop=True), mock_rows], axis=1)

    if task == "classification":
        summary = {
            "model": artifact["model_name"],
            "threshold": CLASSIFICATION_THRESHOLD,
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

    preview_cols = (artifact["features"] if task == "classification" else
                    [c for c in ["LeadTime", "ArrivalDateMonth", "MarketSegment", "ReservedRoomType", "TotalGuests", "TotalNights"] if c in out_df.columns])
    pred_cols = [c for c in ["predicted_is_canceled", "label_text", "cancellation_probability", "predicted_adr", "cluster_id", "segment_label"] if c in out_df.columns]
    preview = out_df[preview_cols + pred_cols].head(25).replace({np.nan: None}).to_dict(orient="records")

    return {
        "task": task,
        "mode": mode,
        "total_rows": int(len(out_df)),
        "summary": summary,
        "preview": preview,
    }
