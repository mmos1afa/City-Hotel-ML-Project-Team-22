"""Service layer connecting the 3D UI to saved model artifacts and outputs.

Model registry design (agreed with Mohamed):
- The selector defaults to "all"; the single-entry form then shows the UNION
  of required raw inputs. Selecting one model shrinks the form to only that
  model's required raw inputs (engineered features expanded to components).
- Run All is only enabled when "all" is selected (enforced in the UI; the
  API also accepts model="all" explicitly).
- No silent mock predictions: missing artifacts produce a clear unavailable
  error instead of fabricated numbers.
"""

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
CLASSIFICATION_ARTIFACTS = ARTIFACTS_DIR / "classification"
CLASSIFICATION_THRESHOLD = 0.5


def _classification_metadata_dir() -> Path:
    """evaluation_metadata/frozen_configs/final_test_comparison lookup.

    Canonical: artifacts/classification/. These are evaluation outputs, so
    outputs/classification/final_evaluation_extended/ is also accepted.
    Model joblibs themselves live flat in artifacts/classification/ only.
    """
    for candidate in (CLASSIFICATION_ARTIFACTS,
                      CLASSIFICATION_ARTIFACTS / "final_evaluation_extended",
                      OUTPUTS_DIR / "classification" / "final_evaluation_extended"):
        if (candidate / "frozen_configs.json").is_file():
            return candidate
    return CLASSIFICATION_ARTIFACTS


def _classification_model_path(name: str) -> Path:
    """Canonical flat layout: artifacts/classification/<model>.joblib."""
    flat = CLASSIFICATION_ARTIFACTS / f"{name}.joblib"
    nested = CLASSIFICATION_ARTIFACTS / "models" / f"{name}.joblib"
    return nested if not flat.is_file() and nested.is_file() else flat


_CACHE: dict[str, Any] = {}

CLASSIFICATION_DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "mlp": "MLP",
    "catboost": "CatBoost",
}
CLASSIFICATION_ORDER = ["catboost", "random_forest", "hist_gradient_boosting", "mlp", "logreg"]
ENSEMBLE_MEMBERS = ["catboost", "random_forest", "mlp"]

TOTAL_COMPONENTS = {
    "TotalGuests": ["Adults", "Children", "Babies"],
    "TotalNights": ["StaysInWeekendNights", "StaysInWeekNights"],
}

# Raw inputs for the saved regression artifacts (20 model features per
# artifacts/regression/tuned/features_used.json; Country, parking spaces and
# special requests were removed from that feature set, and DaysSinceDay0 /
# DayofBooking / ArrivalMonth / ArrivalSeason / ArrivalDayOfWeek are derived
# from the arrival date + LeadTime).
REGRESSION_INPUTS = [
    "LeadTime", "ArrivalDate", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "Meal", "MarketSegment",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "Agent", "Company", "CustomerType",
]
REGRESSION_NUMERIC = [
    "LeadTime", "DaysSinceDay0", "DayofBooking", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ArrivalMonth",
]
REGRESSION_CATEGORICAL = [
    "Meal", "MarketSegment", "ReservedRoomType", "Agent", "Company",
    "CustomerType", "ArrivalSeason", "ArrivalDayOfWeek",
]

# id -> (label, group, [artifact paths relative to artifacts/regression])
REGRESSION_MODELS: dict[str, tuple[str, str, list[str]]] = {
    "residual_hybrid_baseline": ("Residual Hybrid Baseline (Best)", "Residual",
        ["residual_learning/residual_xgb_model.joblib", "residual_learning/residual_rf_baseline.joblib"]),
    "residual_hybrid_tuned": ("Residual Hybrid Tuned", "Residual",
        ["residual_learning/residual_xgb_model.joblib", "residual_learning/residual_rf_tuned.joblib"]),
    "three_model_blend": ("Three-model Blend — Tuned", "Tuned", ["tuned/voting_regressor.joblib"]),
    "linear_regression_baseline": ("Linear Regression — Baseline", "Baseline", ["baseline/linear_regression.joblib"]),
    "random_forest_baseline": ("Random Forest — Baseline", "Baseline", ["baseline/random_forest.joblib"]),
    "gradient_boosting_baseline": ("Gradient Boosting — Baseline", "Baseline", ["baseline/gradient_boosting.joblib"]),
    "xgboost_baseline": ("XGBoost — Baseline", "Baseline", ["baseline/xgboost.joblib"]),
    "mlp_baseline": ("MLP — Baseline", "Baseline", ["baseline/mlp_regressor.joblib"]),
    "linear_regression_tuned": ("Linear Regression — Tuned", "Tuned", ["tuned/linear_regression.joblib"]),
    "random_forest_tuned": ("Random Forest — Tuned", "Tuned", ["tuned/random_forest.joblib"]),
    "gradient_boosting_tuned": ("Gradient Boosting — Tuned", "Tuned", ["tuned/gradient_boosting.joblib"]),
    "xgboost_tuned": ("XGBoost — Tuned", "Tuned", ["tuned/xgboost.joblib"]),
}

CLUSTERING_MODELS: dict[str, dict[str, Any]] = {
    "gmm": {
        "label": "GMM Booking Profile — Tuned", "group": "Tuned",
        "required_inputs": ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
                            "Adults", "Children", "Babies", "Country"],
        "files": ["tuned_gmm.joblib"], "kind": "booking",
    },
    "kmeans": {
        "label": "K-Means K=7 Persona — Tuned", "group": "Tuned",
        "required_inputs": ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
                            "Adults", "Children", "Babies", "TotalOfSpecialRequests"],
        "files": ["models_bundle.joblib"], "kind": "booking",
    },
    "dbscan": {
        "label": "DBSCAN Anomaly Screen — Tuned", "group": "Tuned",
        "required_inputs": ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
                            "Adults", "Children", "Babies", "BookingChanges",
                            "DaysInWaitingList", "PreviousCancellations"],
        "files": ["models_bundle.joblib"], "kind": "booking",
    },
    "ward": {
        "label": "Ward Weekly Forecast — Tuned", "group": "Tuned",
        "required_inputs": ["week", "active_90", "active_60", "active_30"],
        "optional_inputs": ["active_14", "target"],
        "files": ["tuned_ward.joblib"], "kind": "weekly",
    },
}


def _clean(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars to JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return value


def _required_booking_inputs(features: list[str]) -> list[str]:
    return list(dict.fromkeys(field for name in features
                              for field in TOTAL_COMPONENTS.get(name, [name])))


def _read_csv_records(path: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    df = pd.read_csv(path)
    if columns:
        df = df[[c for c in columns if c in df.columns]]
    return _clean(df.replace({np.nan: None}).to_dict(orient="records"))


def _classification_evaluation():
    base = _classification_metadata_dir()
    metadata_path = base / "evaluation_metadata.json"
    configs_path = base / "frozen_configs.json"
    comparison_path = base / "final_test_comparison.csv"
    if not all(p.is_file() for p in (metadata_path, configs_path, comparison_path)):
        raise FileNotFoundError(
            "Missing evaluation_metadata.json / frozen_configs.json / "
            "final_test_comparison.csv in artifacts/classification/ or "
            "outputs/classification/final_evaluation_extended/.")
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


def model_registry(task: str) -> list[dict[str, Any]]:
    """Registry metadata served to the UI: id, label, group, required raw
    inputs, and artifact availability for every selectable model."""
    models: list[dict[str, Any]] = []
    if task == "classification":
        try:
            metadata, configs, _ = _classification_evaluation()
            preferred = metadata["preferred_model"]
            error = None
        except (FileNotFoundError, ValueError) as exc:
            configs, preferred, error = {}, None, str(exc)
        for name in CLASSIFICATION_ORDER:
            if name not in configs:
                continue
            config = configs[name]
            path = _classification_model_path(name)
            label = CLASSIFICATION_DISPLAY_NAMES[name] + " — Tuned"
            models.append({
                "id": name, "label": label, "group": "Tuned", "kind": "booking",
                "features": config["features"],
                "required_inputs": _required_booking_inputs(config["features"]),
                "available": path.is_file(),
                "unavailable_reason": None if path.is_file() else f"Missing {path.relative_to(ROOT).as_posix()}",
            })
        if models:
            ensemble_features = list(dict.fromkeys(
                feature for name in ENSEMBLE_MEMBERS
                for feature in configs.get(name, {}).get("features", [])))
            manifest = CLASSIFICATION_ARTIFACTS / "ensemble.joblib"
            missing = [manifest] if not manifest.is_file() else []
            missing += [_classification_model_path(name) for name in ENSEMBLE_MEMBERS
                        if not _classification_model_path(name).is_file()]
            models.insert(0, {
                "id": "ensemble", "label": "Ensemble (Best) — Tuned", "group": "Tuned",
                "kind": "booking", "features": ensemble_features,
                "required_inputs": _required_booking_inputs(ensemble_features),
                "available": not missing,
                "unavailable_reason": ("Missing " + ", ".join(
                    path.relative_to(ROOT).as_posix() for path in missing)) if missing else None,
            })
        if not models:
            models.append({"id": "ensemble", "label": "Ensemble (Best) — Tuned", "group": "Tuned",
                           "kind": "booking", "features": [], "required_inputs": [],
                           "available": False, "unavailable_reason": error})
        return models
    if task == "regression":
        for model_id, (label, group, files) in REGRESSION_MODELS.items():
            paths = [ARTIFACTS_DIR / "regression" / f for f in files]
            missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.is_file()]
            models.append({
                "id": model_id, "label": label, "group": group, "kind": "booking",
                "required_inputs": list(REGRESSION_INPUTS),
                "available": not missing,
                "unavailable_reason": ("Missing " + ", ".join(missing)) if missing else None,
            })
        return models
    if task == "clustering":
        for model_id, spec in CLUSTERING_MODELS.items():
            paths = [ARTIFACTS_DIR / "clustering" / f for f in spec["files"]]
            missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.is_file()]
            models.append({
                "id": model_id, "label": spec["label"], "group": spec["group"],
                "kind": spec["kind"], "required_inputs": list(spec["required_inputs"]),
                "optional_inputs": list(spec.get("optional_inputs", [])),
                "available": not missing,
                "unavailable_reason": ("Missing " + ", ".join(missing)) if missing else None,
            })
        return models
    raise ValueError(f"Unsupported task: {task}")


def _union_inputs(models: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(
        field for m in models if m["kind"] == "booking" for field in m["required_inputs"]))


def _artifact_status(task: str) -> dict[str, Any]:
    models = model_registry(task)
    available = [m for m in models if m["available"]]
    if task == "classification":
        directory = CLASSIFICATION_ARTIFACTS
        files = sorted(p.name for p in directory.glob("*.joblib")) if directory.is_dir() else []
    else:
        directory = ARTIFACTS_DIR / task
        files = sorted(p.relative_to(directory).as_posix()
                       for p in directory.rglob("*.joblib")) if directory.is_dir() else []
    error = None
    if not available:
        reasons = sorted({m["unavailable_reason"] for m in models if m["unavailable_reason"]})
        error = "; ".join(reasons) or "No model artifacts found."
    return {
        "task": task,
        "models": models,
        "union_inputs": _union_inputs(models),
        "required_inputs": _union_inputs(models),
        "artifact_loaded": bool(available),
        "artifact_files": files,
        "artifact_directory": directory.relative_to(ROOT).as_posix(),
        "mode": "artifact" if available else "unavailable",
        "artifact_error": error,
    }


def reload_artifact(task: str) -> dict[str, Any]:
    for key in [k for k in _CACHE if k.startswith(task + ":")]:
        _CACHE.pop(key, None)
    return _artifact_status(task)


def _list_figures(task: str) -> list[dict[str, str]]:
    """Every PNG under outputs/<task>/ (any subfolder), plus regression reports."""
    from urllib.parse import quote
    figures, seen = [], set()
    roots = [(OUTPUTS_DIR / task, "/outputs/" + task)]
    if task == "regression":
        roots.append((ROOT / "reports" / "regression", "/reports/regression"))
    for root, prefix in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.png")):
            relative = path.relative_to(root).as_posix()
            url = prefix + "/" + quote(relative)
            if url in seen:
                continue
            seen.add(url)
            figures.append({"name": path.stem.replace("_", " ").title(), "url": url})
    return figures

@lru_cache(maxsize=1)
def get_dataset_overview() -> dict[str, Any]:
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
        stats["top_segments"] = df["MarketSegment"].astype(str).str.strip().value_counts().head(5).to_dict()
    return stats


def get_task_summary(task: str) -> dict[str, Any]:
    artifact_info = _artifact_status(task)

    if task == "classification":
        tables = OUTPUTS_DIR / "classification" / "tables"
        selection = tables / "feature_selection"
        tuning = _read_csv_records(selection / "tuning" / "retuning_comparison.csv")
        nested = _read_csv_records(selection / "nested_selection_summary.csv")
        feature_sets = []
        for path in sorted(selection.glob("*/selected_config.json")):
            config = json.loads(path.read_text(encoding="utf-8"))
            feature_sets.append({"model": config["model"], "n_features": len(config["features"]),
                                 "features": ", ".join(config["features"]), "encoding": config["encoding"]})
        figures = _list_figures("classification")
        final, overlap = [], []
        selected_model = {"name": "No completed frozen evaluation",
                          "criterion": "Highest eligible development CV ROC-AUC",
                          "status": "Final evaluation not available"}
        try:
            metadata, configs, final = _classification_evaluation()
            name = metadata["preferred_model"]
            config = configs[name]
            selected_model = {
                "name": CLASSIFICATION_DISPLAY_NAMES[name] + " (Best) — Tuned",
                "criterion": f"Selected before testing: validation ROC-AUC {config['cv_mean_validation_roc_auc']:.4f}; threshold 0.50",
                "status": "Final comparison complete" if artifact_info["artifact_loaded"]
                          else "Evaluation complete; inference artifacts unavailable on this machine",
                "features": config["features"], "encoding": config["encoding"],
            }
            feature_sets = [{"model": model, "n_features": len(cfg["features"]),
                             "features": ", ".join(cfg["features"]), "encoding": cfg["encoding"]}
                            for model, cfg in configs.items()]
            overlap = [{"model": model, "matching_test_rows": entry["matching_test_rows"],
                        "test_pattern_overlap_fraction": entry["fraction"]}
                       for model, entry in metadata.get("selected_predictor_pattern_overlap", {}).items()
                       if model in configs]
        except (FileNotFoundError, ValueError, KeyError) as exc:
            selected_model["status"] = str(exc)
        baseline_rows = _read_csv_records(
            selection / "baseline" / "baseline_comparison.csv",
            ["model", "n_features", "accuracy", "precision", "recall", "f1",
             "validation_roc_auc", "average_precision", "cv_overfitting_gap"])
        baseline_vs_tuned = []
        try:
            _, tuned_configs, _ = _classification_evaluation()
        except (FileNotFoundError, ValueError):
            tuned_configs = {}
        for row in baseline_rows:
            name = row.get("model")
            tuned_auc = (tuned_configs.get(name) or {}).get("cv_mean_validation_roc_auc")
            baseline_auc = row.get("validation_roc_auc")
            baseline_vs_tuned.append({
                "model": CLASSIFICATION_DISPLAY_NAMES.get(name, name),
                "n_features": row.get("n_features"),
                "baseline_validation_roc_auc": baseline_auc,
                "tuned_validation_roc_auc": tuned_auc,
                "roc_auc_change": (round(tuned_auc - baseline_auc, 4)
                                   if tuned_auc is not None and baseline_auc is not None else None),
                "baseline_accuracy": row.get("accuracy"),
                "baseline_f1": row.get("f1"),
                "baseline_average_precision": row.get("average_precision"),
            })
        baseline_vs_tuned.sort(key=lambda r: CLASSIFICATION_ORDER.index(
            next((k for k, v in CLASSIFICATION_DISPLAY_NAMES.items() if v == r["model"]), "logreg")))
        return {
            **artifact_info,
            "title": "Task B — Classification (IsCanceled)",
            "target": "IsCanceled (1 = Canceled, 0 = Not Canceled)",
            "prediction_point": "Pre-check-in and before the cancellation outcome is known (course assumption)",
            "selected_model": {
                "name": "Ensemble (Best) — Tuned",
                "criterion": "Weighted soft voting (CatBoost 0.5, Random Forest 0.3, MLP 0.2); "
                             "OOF ROC-AUC 0.9260 vs CatBoost 0.9248 on common grouped folds; "
                             "test ROC-AUC 0.9327. Threshold 0.50.",
                "status": "Artifacts loaded" if artifact_info["artifact_loaded"] else "Artifacts unavailable",
                "features": list(dict.fromkeys(
                    feature for name in ENSEMBLE_MEMBERS
                    for feature in tuned_configs.get(name, {}).get("features", []))),
                "encoding": "member-specific (categorical / one-hot)",
            },
            "ensemble_comparison": _read_csv_records(
                tables / "ensemble" / "ensemble_comparison.csv",
                ["model", "roc_auc", "average_precision", "accuracy", "f1", "log_loss", "brier"]),
            "ensemble_test_comparison": _read_csv_records(
                tables / "ensemble" / "ensemble_test_comparison.csv",
                ["model", "roc_auc", "average_precision", "accuracy", "f1", "log_loss", "brier"]),
            "baseline_comparison": nested,
            "baseline_vs_tuned": baseline_vs_tuned,
            "feature_comparison": feature_sets,
            "dim_reduction_comparison": _read_csv_records(tables / "dim_reduction_cv_comparison.csv"),
            "dim_reduction_folds": _read_csv_records(tables / "dim_reduction_cv_folds.csv"),
            "pca_lda_note": ("Dimensionality-reduction baseline representation study: 3 baseline models "
                             "(LogReg, Random Forest, HistGradientBoosting) × original / PCA (95% variance, "
                             "20 components) / LDA (1 component), development CV only. The 5 tuned final "
                             "models are compared on the Models & Tuning tab."),
            "tuning_comparison": tuning,
            "final_test_comparison": final,
            "predictor_pattern_overlap": overlap,
            "figures": figures,
        }

    if task == "regression":
        out = OUTPUTS_DIR / "regression"
        reports = ROOT / "reports" / "regression"
        return {
            **artifact_info,
            "title": "Task A — Regression (ADR)",
            "target": "ADR (Average Daily Rate in EUR)",
            "prediction_point": "Booking creation (excluding post-booking & checkout fields)",
            "selected_model": {
                "name": "Residual Hybrid Baseline (Best)",
                "criterion": "Tuned XGBoost prediction + baseline Random Forest residual correction; "
                             "see all-models table for validation/test MAE of every variant",
                "status": "Artifacts loaded" if artifact_info["artifact_loaded"] else "Artifacts unavailable",
            },
            "baseline_comparison": _read_csv_records(out / "all_models_train_validation_test.csv"),
            "baseline_test": _read_csv_records(out / "baseline_test_results.csv"),
            "tuning_comparison": _read_csv_records(out / "tuned_test_results.csv"),
            "residual_comparison": _read_csv_records(out / "residual_test_results.csv"),
            "training_time": _read_csv_records(out / "all_models_training_time.csv"),
            "dim_reduction_comparison": _read_csv_records(
                reports / "pca_comparison.csv",
                ["model", "representation", "components_per_fold",
                 "cv_MAE_mean", "cv_RMSE_mean", "cv_R2_mean"]),
            "pca_explained_variance": _read_csv_records(reports / "pca_explained_variance.csv"),
            "pca_lda_note": ("LDA is a supervised classification method and is not "
                             "applicable to ADR regression, so only PCA is shown here."),
            "figures": _list_figures("regression"),
        }

    if task == "clustering":
        out = OUTPUTS_DIR / "clustering"
        gmm_ward: dict[str, Any] = {}
        gmm_ward_path = out / "gmm_ward_app_results.json"
        if gmm_ward_path.exists():
            try:
                gmm_ward = json.loads(gmm_ward_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                gmm_ward = {}
        baseline_rows = _read_csv_records(out / "temporal_all_models_scores.csv")
        tuning_rows = _read_csv_records(out / "manual_vs_optuna_best_runs.csv")
        # GMM/Ward handoff rows use the same columns; append so all four
        # clustering workflows appear in the comparison tables.
        baseline_rows = baseline_rows + list(gmm_ward.get("temporal_validation", []))
        tuning_rows = tuning_rows + list(gmm_ward.get("manual_vs_optuna", []))
        dim_rows = _read_csv_records(
            out / "temporal_all_models_scores.csv",
            ["model", "stage", "train_sil", "test_sil", "train_db", "test_db",
             "train_clusters", "test_clusters", "test_noise_pct"])
        dim_keys = ["model", "stage", "train_sil", "test_sil", "train_db", "test_db",
                    "train_clusters", "test_clusters", "test_noise_pct"]
        dim_rows = dim_rows + [
            {k: row.get(k) for k in dim_keys}
            for row in gmm_ward.get("temporal_validation", [])]
        return {
            **artifact_info,
            "title": "Task C — Unsupervised Clustering",
            "target": "Booking segments, anomaly screening, and weekly booking pace",
            "prediction_point": "Booking time (GMM / K-Means / DBSCAN); arrival-week pace (Ward)",
            "selected_model": {
                "name": "GMM + K-Means/DBSCAN + Ward (all Tuned)",
                "criterion": "GMM booking profiles; K-Means K=7 personas (PCA=3) with DBSCAN anomaly "
                             "screen; Ward weekly pace groups",
                "status": "Artifacts loaded" if artifact_info["artifact_loaded"] else "Artifacts unavailable",
            },
            "baseline_comparison": baseline_rows,
            "tuning_comparison": tuning_rows,
            "cluster_profiles": _read_csv_records(out / "cluster_profiles_mean_median.csv"),
            "dbscan_anomaly": _read_csv_records(out / "dbscan_anomaly_normal_vs_outlier.csv"),
            "dbscan_reasons": _read_csv_records(out / "dbscan_anomaly_reason_breakdown.csv"),
"dim_reduction_comparison": dim_rows,
            "pca_lda_note": ("K-Means uses clip + Yeo-Johnson + PCA=3 before clustering (see PCA figures). "
                             "LDA needs class labels, so it is not applicable to unsupervised clustering."),
                        "gmm_group_profiles": gmm_ward.get("gmm_group_profiles", []),
            "gmm_original_vs_tuned": gmm_ward.get("gmm_original_vs_tuned", []),
            "ward_forecast_scores": gmm_ward.get("ward_forecast_scores", []),
            "ward_cluster_metrics": gmm_ward.get("ward_cluster_metrics", []),
            "ward_groups": gmm_ward.get("ward_groups_and_subgroups", []),
            "gmm_ward_pca_scores": gmm_ward.get("booking_baseline_scores", []),
            "gmm_ward_pca_variance": gmm_ward.get("baseline_pca_explained_variance", []),
            "figures": _list_figures("clustering"),
        }

    raise ValueError(f"Unsupported task: {task}")


# --------------------------------------------------------------------------
# Artifact loaders (cached; cleared by reload_artifact)
# --------------------------------------------------------------------------

def _load_classification_model(name: str) -> dict:
    key = f"classification:{name}"
    if key in _CACHE:
        return _CACHE[key]
    try:
        metadata, configs, _ = _classification_evaluation()
        if name not in configs:
            raise ValueError(f"Unknown classification model: {name}")
        config = configs[name]
        if metadata["sklearn_version"] != sklearn.__version__:
            raise ValueError(f"Use scikit-learn {metadata['sklearn_version']} (artifact version); "
                             f"installed: {sklearn.__version__}.")
        expected_catboost = metadata.get("catboost_version")
        if name == "catboost" and (expected_catboost is None
                                   or expected_catboost != version("catboost")):
            raise ValueError(f"Use CatBoost {expected_catboost} (artifact version).")
        path = _classification_model_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen model: {path.relative_to(ROOT).as_posix()}")
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("model_name") != name:
            raise ValueError("Unexpected classification artifact format or model.")
        for field in ("features", "encoding", "threshold", "best_params"):
            if artifact.get(field) != config[field]:
                raise ValueError(f"Artifact does not match frozen configuration: {field}.")
        if artifact.get("sklearn_version") != sklearn.__version__ or artifact.get("positive_class") != 1:
            raise ValueError("Unexpected artifact version or positive class.")
        if name == "catboost" and artifact.get("catboost_version") != expected_catboost:
            raise ValueError("CatBoost artifact version differs from evaluation metadata.")
        from classification.features import ALL_CANDIDATE_FEATURES
        features, pipeline = artifact["features"], artifact["pipeline"]
        if (not features or len(set(features)) != len(features)
                or not set(features).issubset(ALL_CANDIDATE_FEATURES)
                or not hasattr(pipeline, "predict_proba")
                or list(pipeline.feature_names_in_) != features
                or 1 not in pipeline.classes_):
            raise ValueError("Invalid fitted pipeline or feature order.")
    except Exception as exc:
        raise RuntimeError(f"Cannot load classification model {name}: {exc}") from exc
    _CACHE[key] = artifact
    return artifact


def _load_joblib(task: str, path: Path) -> Any:
    key = f"{task}:{path}"
    if key not in _CACHE:
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path.relative_to(ROOT).as_posix()}")
        _CACHE[key] = joblib.load(path)
    return _CACHE[key]


def _classification_predictions(df: pd.DataFrame, artifact: dict):
    """Prepare H2 inputs for the already-fitted pipeline; never fit at inference."""
    from classification.features import (
        NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES,
        EXTRA_NUMERIC_FEATURES, EXTRA_CATEGORICAL_FEATURES,
        ADDITIONAL_NUMERIC_CANDIDATES,
    )
    work = df.copy()
    features = artifact["features"]
    numeric = set(NUMERIC_FEATURES + EXTRA_NUMERIC_FEATURES + BINARY_FEATURES
                  + ADDITIONAL_NUMERIC_CANDIDATES)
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
                values = values.str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
            if column == "Country":
                values = values.str.upper().replace("UNKNOWN", "Unknown")
            work[column] = values.replace("", "Unknown").fillna("Unknown").astype(object)
        else:
            raise ValueError(f"Unexpected model feature: {column}")

    if "TotalGuests" in features and (work["TotalGuests"] <= 0).any():
        raise ValueError("A booking must contain at least one guest.")
    limits = {"IsRepeatedGuest": (0, 1), "TotalOfSpecialRequests": (0, 5),
              "ArrivalDateYear": (1900, 2100), "ArrivalDateWeekNumber": (1, 53),
              "ArrivalDateDayOfMonth": (1, 31)}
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


def _ensemble_predictions(df: pd.DataFrame):
    """Weighted soft voting from artifacts/classification/ensemble.joblib."""
    manifest_path = CLASSIFICATION_ARTIFACTS / "ensemble.joblib"
    if not manifest_path.is_file():
        raise FileNotFoundError("Missing artifacts/classification/ensemble.joblib")
    manifest = joblib.load(manifest_path)
    members, weights = manifest.get("members", []), manifest.get("weights", {})
    if members != ENSEMBLE_MEMBERS or set(weights) != set(members):
        raise ValueError("Ensemble manifest members/weights do not match the GUI registry.")
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("Ensemble weights must sum to 1.")
    probabilities = None
    for name in members:
        artifact = _load_classification_model(name)
        _, member_probabilities, _ = _classification_predictions(df, artifact)
        weighted = member_probabilities * float(weights[name])
        probabilities = weighted if probabilities is None else probabilities + weighted
    labels = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
    return probabilities, labels, manifest


def _classification_model_predictions(model_id: str, df: pd.DataFrame):
    if model_id == "ensemble":
        probabilities, labels, manifest = _ensemble_predictions(df)
        return probabilities, labels, manifest
    artifact = _load_classification_model(model_id)
    _, probabilities, labels = _classification_predictions(df, artifact)
    return probabilities, labels, artifact

def _regression_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the 20 saved-artifact inputs from raw booking rows.

    Note: predict_regression.py in the repo still describes the older
    22-feature set (with Country/parking/special requests); the delivered
    artifacts use the 20-feature set in features_used.json, so the adapter
    follows the artifacts and derives date features from the arrival date.
    """
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    day_zero = pd.Timestamp("2015-07-01")
    if "DaysSinceDay0" not in work.columns or work["DaysSinceDay0"].isna().any():
        if "ArrivalDate" in work.columns and work["ArrivalDate"].notna().any():
            dates = pd.to_datetime(work["ArrivalDate"], errors="coerce")
        elif {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"}.issubset(work.columns):
            months = {name: i + 1 for i, name in enumerate(
                ["January", "February", "March", "April", "May", "June", "July",
                 "August", "September", "October", "November", "December"])}
            month_values = work["ArrivalDateMonth"].map(
                lambda v: months.get(str(v).strip(), v))
            dates = pd.to_datetime(pd.DataFrame({
                "year": pd.to_numeric(work["ArrivalDateYear"], errors="coerce"),
                "month": pd.to_numeric(month_values, errors="coerce"),
                "day": pd.to_numeric(work["ArrivalDateDayOfMonth"], errors="coerce"),
            }), errors="coerce")
        else:
            raise ValueError("Regression needs ArrivalDate (or ArrivalDateYear/"
                             "ArrivalDateMonth/ArrivalDateDayOfMonth, or DaysSinceDay0).")
        if dates.isna().any():
            raise ValueError("Arrival date must be valid (YYYY-MM-DD).")
        work["DaysSinceDay0"] = (dates - day_zero).dt.days
    work["DaysSinceDay0"] = pd.to_numeric(work["DaysSinceDay0"], errors="coerce")
    if work["DaysSinceDay0"].isna().any():
        raise ValueError("DaysSinceDay0 has empty or non-numeric values.")
    arrival = day_zero + pd.to_timedelta(work["DaysSinceDay0"], unit="D")
    work["LeadTime"] = pd.to_numeric(work.get("LeadTime"), errors="coerce")
    work["DayofBooking"] = work["DaysSinceDay0"] - work["LeadTime"]
    work["ArrivalMonth"] = arrival.dt.month
    work["ArrivalSeason"] = work["ArrivalMonth"].map(
        {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
         5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn",
         10: "Autumn", 11: "Autumn"})
    work["ArrivalDayOfWeek"] = arrival.dt.day_name().str[:3]

    features = REGRESSION_NUMERIC + REGRESSION_CATEGORICAL
    missing = [c for c in features if c not in work.columns]
    if missing:
        raise ValueError("Missing regression inputs: " + ", ".join(missing))
    for column in REGRESSION_NUMERIC:
        work[column] = pd.to_numeric(work[column], errors="coerce").astype(float)
    if work[REGRESSION_NUMERIC].isna().any().any():
        bad = [c for c in REGRESSION_NUMERIC if work[c].isna().any()]
        raise ValueError("Non-numeric or missing values in: " + ", ".join(bad))

    # Match exact training spellings using the baseline linear pipeline.
    if "regression:categories" not in _CACHE:
        pipeline = _load_joblib(
            "regression", ARTIFACTS_DIR / "regression" / "baseline" / "linear_regression.joblib")
        categories = {}
        for name, transformer, columns in pipeline.named_steps["preprocessor"].transformers_:
            if name == "cat":
                values = transformer.named_steps["encoder"].categories_
                categories = {column: {str(v).strip().upper(): v for v in column_values}
                              for column, column_values in zip(columns, values)}
        _CACHE["regression:categories"] = categories
    categories = _CACHE["regression:categories"]
    for column in REGRESSION_CATEGORICAL:
        text = work[column].astype("string").fillna("").str.strip()
        text = text.str.replace(r"\.0$", "", regex=True)
        text = text.mask(text.str.upper().isin(["", "NULL", "NAN"]), "Unknown")
        if column in categories:
            text = text.str.upper().map(categories[column]).fillna(text)
        work[column] = text.astype(object)
    # Preserve the artifact's exact feature order when available.
    pipeline = _load_joblib(
        "regression", ARTIFACTS_DIR / "regression" / "baseline" / "linear_regression.joblib")
    order = list(getattr(pipeline, "feature_names_in_", features))
    return work[order].reset_index(drop=True)


def _regression_predict(model_id: str, features: pd.DataFrame) -> np.ndarray:
    _, _, files = REGRESSION_MODELS[model_id]
    total = np.zeros(len(features), dtype=float)
    for relative in files:
        artifact = _load_joblib("regression", ARTIFACTS_DIR / "regression" / relative)
        total = total + np.asarray(artifact.predict(features), dtype=float)
    if not np.isfinite(total).all():
        raise ValueError("Regression model produced invalid predictions.")
    return total


def _gmm_predict(df: pd.DataFrame) -> list[dict[str, Any]]:
    from clustering.preprocessing import transform_saved_gmm_inputs

    snapshot = _load_joblib("clustering", ARTIFACTS_DIR / "clustering" / "tuned_gmm.joblib")
    work = df.copy()
    if "TotalNights" not in work.columns:
        work["TotalNights"] = (pd.to_numeric(work["StaysInWeekendNights"], errors="raise")
                               + pd.to_numeric(work["StaysInWeekNights"], errors="raise"))
    if "TotalGuests" not in work.columns:
        work["TotalGuests"] = sum(pd.to_numeric(work[c], errors="raise")
                                  for c in ("Adults", "Children", "Babies"))
    for column in ("LeadTime", "TotalNights", "TotalGuests"):
        work[column] = pd.to_numeric(work[column], errors="raise")
        if work[column].isna().any() or (work[column] < 0).any():
            raise ValueError(f"{column} must be nonnegative with no missing values.")
    if (work["TotalGuests"] < 1).any():
        raise ValueError("A booking must contain at least one guest.")
    work["Country"] = (work["Country"].astype("string").str.strip().str.upper()
                       .replace("", "Unknown").fillna("Unknown").astype(object))
    matrix = transform_saved_gmm_inputs(work, snapshot["preprocessing"])
    probabilities = snapshot["estimator"].predict_proba(matrix)
    names = snapshot["names"]
    results = []
    for row in probabilities:
        ranked = np.argsort(-row, kind="stable")
        best, runner = int(ranked[0]), int(ranked[1])
        results.append({
            "cluster": best, "group": names.get(best, f"Group {best}"),
            "membership": float(row[best]),
            "runner_up": names.get(runner, f"Group {runner}"),
            "runner_up_membership": float(row[runner]),
            "borderline": bool(row[best] - row[runner] <= 0.20),
        })
    # Explanation tree for the single-booking case (approximate readable rule).
    if len(work) == 1 and "explanation_tree" in snapshot:
        try:
            from clustering.models import explain_tree_row
            tree = explain_tree_row(work, snapshot["explanation_tree"],
                                    snapshot["tree_country_encoder"])
            results[0]["tree_group"] = names.get(tree["cluster"], f"Group {tree['cluster']}")
            results[0]["tree_matches"] = tree["cluster"] == results[0]["cluster"]
            results[0]["tree_conditions"] = tree["conditions"]
            results[0]["tree_leaf_purity"] = tree["leaf_purity"]
        except Exception:
            pass
    return results


def _mostafa_predict(booking: dict[str, Any]) -> dict[str, Any]:
    from clustering.Mostafa.predict import predict_booking

    bundle = _load_joblib("clustering", ARTIFACTS_DIR / "clustering" / "models_bundle.joblib")
    return predict_booking(booking, bundle=bundle)


def _ward_predict(booking: BookingInput) -> dict[str, Any]:
    from clustering.features import WeekInput, parse_week_date
    from clustering.models.ward import GROUPS, predict_week

    if not booking.week or booking.active_90 is None or booking.active_60 is None \
            or booking.active_30 is None:
        raise ValueError("Ward needs week (arrival Monday), active_90, active_60 and active_30.")
    snapshot = _load_joblib("clustering", ARTIFACTS_DIR / "clustering" / "tuned_ward.joblib")
    week = WeekInput(parse_week_date(booking.week), booking.active_90, booking.active_60,
                     booking.active_30, booking.active_14)
    details = predict_week(week, snapshot["history"], target=booking.target, explain=False,
                           clusters=snapshot.get("clusters", 3),
                           season_weight=snapshot.get("season_weight", 0.95))
    group = int(details["group"])
    return _clean({
        "group": group,
        "group_name": snapshot.get("group_names", GROUPS).get(group, f"Group {group}"),
        "forecast_30d": details["forecast"],
        "history_weeks": details["history_weeks"],
        "distances": {str(k): v for k, v in details["distances"].items()},
        "group_profile": details["group_profile"],
        "subgroup": details["subgroup"],
        "followup": details["followup"],
    })


def _selected_models(task: str, model: str) -> list[dict[str, Any]]:
    registry = model_registry(task)
    if model in (None, "", "all"):
        return [m for m in registry if m["kind"] == "booking"]
    chosen = [m for m in registry if m["id"] == model]
    if not chosen:
        raise ValueError(f"Unknown {task} model: {model}. "
                         f"Choose 'all' or one of: {', '.join(m['id'] for m in registry)}")
    return chosen


def _check_available(models: list[dict[str, Any]]) -> None:
    missing = [f"{m['label']}: {m['unavailable_reason']}" for m in models if not m["available"]]
    if missing:
        raise RuntimeError("Model unavailable — " + "; ".join(missing))


def _validate_single_inputs(booking: BookingInput, models: list[dict[str, Any]]) -> None:
    values = booking.model_dump()
    required = list(dict.fromkeys(f for m in models for f in m["required_inputs"]))
    missing = [name for name in required
               if name not in booking.model_fields_set or values.get(name) is None
               or (isinstance(values[name], str) and not values[name].strip())]
    if missing:
        raise ValueError("Enter required fields: " + ", ".join(missing)
                         + ". Use Unknown for an unknown category.")


def predict_single(task: str, booking: BookingInput) -> dict[str, Any]:
    models = _selected_models(task, booking.model)
    _check_available(models)
    _validate_single_inputs(booking, models)
    values = booking.model_dump()
    results: list[dict[str, Any]] = []

    if task == "classification":
        df = pd.DataFrame([values])
        for m in models:
            probabilities, labels, artifact = _classification_model_predictions(m["id"], df)
            label = int(labels[0])
            results.append({
                "model": m["id"], "label": m["label"], "group": m["group"],
                "prediction": label,
                "headline": f"{'Canceled' if label else 'Not Canceled'} "
                            f"({probabilities[0]:.1%} cancellation score)",
                "details": {"predicted_is_canceled": label,
                            "label_text": "Canceled" if label else "Not Canceled",
                            "cancellation_probability": float(probabilities[0]),
                            "threshold": CLASSIFICATION_THRESHOLD,
                            "n_features": len(artifact["features"]),
                            **({"weights": artifact["weights"]} if m["id"] == "ensemble" else {}),
                            "note": "Frozen trained pipeline; score is not independently calibrated."},
            })
    elif task == "regression":
        features = _regression_features(pd.DataFrame([values]))
        for m in models:
            adr = float(_regression_predict(m["id"], features)[0])
            results.append({
                "model": m["id"], "label": m["label"], "group": m["group"],
                "prediction": round(adr, 2), "headline": f"€{adr:,.2f} predicted ADR",
                "details": {"predicted_adr": round(adr, 2)},
            })
    elif task == "clustering":
        mostafa = None
        for m in models:
            if m["id"] == "gmm":
                detail = _gmm_predict(pd.DataFrame([values]))[0]
                results.append({"model": "gmm", "label": m["label"], "group": m["group"],
                                "prediction": detail["group"],
                                "headline": f"{detail['group']} ({detail['membership']:.1%} membership)",
                                "details": _clean(detail)})
            elif m["id"] in ("kmeans", "dbscan"):
                if mostafa is None:
                    booking_dict = {k: v for k, v in values.items()
                                    if k in booking.model_fields_set and v is not None}
                    mostafa = _mostafa_predict(booking_dict)
                if m["id"] == "kmeans":
                    detail = mostafa["models"]["tuned_kmeans"]
                    results.append({"model": "kmeans", "label": m["label"], "group": m["group"],
                                    "prediction": int(detail["direct_cluster"]),
                                    "headline": f"Cluster {detail['direct_cluster']} — {detail['persona_name']}",
                                    "details": _clean(detail)})
                else:
                    detail = mostafa["models"]["tuned_dbscan_outliers"]
                    results.append({"model": "dbscan", "label": m["label"], "group": m["group"],
                                    "prediction": detail["direct_status"],
                                    "headline": detail["direct_status"],
                                    "details": _clean(detail)})
            elif m["id"] == "ward":
                detail = _ward_predict(booking)
                results.append({"model": "ward", "label": m["label"], "group": m["group"],
                                "prediction": detail["group_name"],
                                "headline": f"{detail['group_name']} — forecast "
                                            f"{detail['forecast_30d']:.0f} bookings by arrival week",
                                "details": detail})
    else:
        raise ValueError(f"Unsupported task: {task}")

    first = results[0]
    return {"task": task, "mode": "artifact", "model": booking.model or "all",
            "prediction": first["prediction"], "details": first["details"],
            "results": _clean(results)}


def predict_csv(task: str, raw_bytes: bytes, model: str = "all") -> dict[str, Any]:
    models = _selected_models(task, model)
    _check_available(models)
    df = pd.read_csv(BytesIO(raw_bytes), skipinitialspace=True)
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")
    df.columns = [str(c).strip() for c in df.columns]
    out = df.copy()
    results: list[dict[str, Any]] = []

    if task == "classification":
        for m in models:
            probabilities, labels, artifact = _classification_model_predictions(m["id"], df)
            out[f"{m['id']}_predicted_is_canceled"] = labels
            out[f"{m['id']}_cancellation_probability"] = np.round(probabilities, 4)
            results.append({"model": m["id"], "label": m["label"], "group": m["group"],
                            "summary": {"predicted_canceled_count": int((labels == 1).sum()),
                                        "predicted_canceled_pct": round(float((labels == 1).mean() * 100), 2),
                                        "mean_cancellation_probability": round(float(probabilities.mean()), 4)}})
    elif task == "regression":
        features = _regression_features(df)
        for m in models:
            preds = _regression_predict(m["id"], features)
            out[f"{m['id']}_predicted_adr"] = np.round(preds, 2)
            results.append({"model": m["id"], "label": m["label"], "group": m["group"],
                            "summary": {"mean_predicted_adr": round(float(preds.mean()), 2),
                                        "min_predicted_adr": round(float(preds.min()), 2),
                                        "max_predicted_adr": round(float(preds.max()), 2)}})
    elif task == "clustering" and models[0]["id"] == "ward":
        from clustering.features import WeekInput, parse_week_date
        from clustering.models.ward import GROUPS, predict_week
        missing = [c for c in ("week", "active_90", "active_60", "active_30") if c not in df.columns]
        if missing:
            raise ValueError("Ward CSV needs columns: week, active_90, active_60, active_30 "
                             f"(optional active_14). Missing: {', '.join(missing)}")
        snapshot = _load_joblib("clustering", ARTIFACTS_DIR / "clustering" / "tuned_ward.joblib")
        groups, forecasts = [], []
        for _, row in df.iterrows():
            active_14 = row.get("active_14")
            week = WeekInput(parse_week_date(str(row["week"])), int(row["active_90"]),
                             int(row["active_60"]), int(row["active_30"]),
                             None if pd.isna(active_14) else int(active_14))
            detail = predict_week(week, snapshot["history"], explain=False,
                                  clusters=snapshot.get("clusters", 3),
                                  season_weight=snapshot.get("season_weight", 0.95))
            groups.append(snapshot.get("group_names", GROUPS).get(int(detail["group"]),
                                                                  f"Group {detail['group']}"))
            forecasts.append(round(float(detail["forecast"]), 1))
        out["ward_group"] = groups
        out["ward_forecast_30d"] = forecasts
        results.append({"model": "ward", "label": models[0]["label"], "group": "Tuned",
                        "summary": {"group_counts": pd.Series(groups).value_counts().to_dict(),
                                    "mean_forecast_30d": round(float(np.mean(forecasts)), 1)}})
    elif task == "clustering":
        for m in models:
            if m["id"] == "gmm":
                details = _gmm_predict(df)
                out["gmm_group"] = [d["group"] for d in details]
                out["gmm_membership"] = [round(d["membership"], 4) for d in details]
                results.append({"model": "gmm", "label": m["label"], "group": m["group"],
                                "summary": {"group_counts": pd.Series(out["gmm_group"]).value_counts().to_dict(),
                                            "borderline_count": int(sum(d["borderline"] for d in details))}})
            elif m["id"] in ("kmeans", "dbscan"):
                personas, clusters, statuses = [], [], []
                for _, row in df.iterrows():
                    booking_dict = {k: v for k, v in row.to_dict().items() if pd.notna(v)}
                    prediction = _mostafa_predict(booking_dict)
                    km = prediction["models"]["tuned_kmeans"]
                    db = prediction["models"]["tuned_dbscan_outliers"]
                    personas.append(km["persona_name"])
                    clusters.append(int(km["direct_cluster"]))
                    statuses.append(db["direct_status"])
                if m["id"] == "kmeans":
                    out["kmeans_cluster"] = clusters
                    out["kmeans_persona"] = personas
                    results.append({"model": "kmeans", "label": m["label"], "group": m["group"],
                                    "summary": {"persona_counts": pd.Series(personas).value_counts().to_dict()}})
                else:
                    out["dbscan_status"] = statuses
                    anomalies = int(sum(s.startswith("FLAGGED") for s in statuses))
                    results.append({"model": "dbscan", "label": m["label"], "group": m["group"],
                                    "summary": {"anomaly_count": anomalies,
                                                "anomaly_pct": round(anomalies / len(statuses) * 100, 2)}})
    else:
        raise ValueError(f"Unsupported task: {task}")

    pred_cols = [c for c in out.columns if c not in df.columns]
    input_cols = [c for c in ["LeadTime", "ArrivalDate", "ArrivalDateMonth", "MarketSegment",
                              "ReservedRoomType", "Country", "week", "active_90", "active_60",
                              "active_30", "active_14"] if c in out.columns]
    preview = _clean(out[input_cols + pred_cols].head(25)
                     .replace({np.nan: None}).to_dict(orient="records"))
    return {"task": task, "mode": "artifact", "model": model or "all",
            "total_rows": int(len(out)),
            "summary": {r["label"]: r["summary"] for r in results},
            "preview": preview, "results": _clean(results),
            "download_csv": out.to_csv(index=False),
            "download_filename": f"{task}_{model or 'all'}_predictions.csv"}
