"""Tune model-specific classifiers with Optuna on the saved development folds."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from classification.features import ALL_CANDIDATE_FEATURES
from classification.split import (
    SEED, get_feature_groups, load_development, make_grouped_folds,
    current_data_fingerprints, fold_fingerprint,
)
from classification.train_baseline import build_model, TABLES, MODELS_TO_RUN, MODEL_ENCODINGS

MODELS = MODELS_TO_RUN
DECISION_THRESHOLD = 0.5

def evaluate_threshold(y_true, probabilities, threshold=DECISION_THRESHOLD):
    if threshold != DECISION_THRESHOLD:
        raise ValueError("Classification threshold must be 0.50")
    predictions = (
        probabilities >= threshold
    ).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


SELECTED_DIR = TABLES / "feature_selection"
SELECTED_TUNING_DIR = SELECTED_DIR / "tuning"
SELECTED_CONFIG_PATH = SELECTED_TUNING_DIR / "retuned_best_configs.json"
SELECTED_TRIALS = {
    "logreg": 15, "random_forest": 10, "hist_gradient_boosting": 30,
    "mlp": 15, "svm_rbf": 8, "catboost": 15,
}
GAP_WARNING = 0.01
MAX_OVERFITTING_GAP = 0.02  # Hard limit for selecting tuned hyperparameters.

# Explicit reference trial (trial 0) from the pre-selection tuning experiment.
# Reevaluate on current features; no dependency on historical output files.
REFERENCE_TRIAL = {'logreg': {'C': 0.1, 'class_weight': 'balanced'},
 'random_forest': {'n_estimators': 200,
                   'min_samples_split': 18,
                   'min_samples_leaf': 1,
                   'max_features': 0.2,
                   'max_depth': 30,
                   'class_weight': None,
                   'max_samples': 0.85},
 'hist_gradient_boosting': {'min_samples_leaf': 15,
                            'max_leaf_nodes': 127,
                            'max_iter': 300,
                            'learning_rate': 0.07637477352001103,
                            'l2_regularization': 20,
                            'class_weight': None,
                            'max_features': 0.5}}

REFERENCE_TRIAL.update({
    "mlp": {"alpha": 0.0001, "learning_rate_init": 0.001, "batch_size": "auto"},
    "svm_rbf": {"C": 1.0, "gamma": 0.01, "class_weight": None},
    "catboost": {"depth": 6, "learning_rate": 0.05, "iterations": 500,
                 "l2_leaf_reg": 3.0, "random_strength": 1.0},
})


def load_selected_config(model_name):
    # Per-model config is written last, so even if an all-model selection
    # run is interrupted, completed models can still be tuned.
    path = SELECTED_DIR / model_name / "selected_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Feature selection is not complete: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    features = config["features"]
    expected_encoding = MODEL_ENCODINGS[model_name]
    if (config["model"] != model_name or not isinstance(features, list)
            or not features or len(set(features)) != len(features)
            or not set(features).issubset(ALL_CANDIDATE_FEATURES)
            or config["encoding"] != expected_encoding
            or config["threshold"] != DECISION_THRESHOLD
            or config.get("selection_grouping") != "all_candidates"
            or not config.get("selection_folds_sha256")):
        raise ValueError(f"Invalid or outdated feature-selection configuration: {model_name}. Rerun feature selection.")
    return config


def selected_cv(model_name, config, X, y, folds, params):
    """Fit a fresh pipeline in each model-specific grouped development fold."""
    rows = []
    features = config["features"]
    X = X[features]
    groups = get_feature_groups(X)
    for number, (train, val) in enumerate(folds, 1):
        if np.intersect1d(groups[train], groups[val]).size:
            raise ValueError("Selected predictor-pattern overlap in tuning fold")
        model = build_model(
            model_name, selected_features=features,
            encoding=config["encoding"], params=params, early_stopping=False,
        )
        model.fit(X.iloc[train], y.iloc[train])
        positive = np.flatnonzero(model.classes_ == 1).item()
        train_prob = model.predict_proba(X.iloc[train])[:, positive]
        val_prob = model.predict_proba(X.iloc[val])[:, positive]
        train_auc = roc_auc_score(y.iloc[train], train_prob)
        validation_auc = roc_auc_score(y.iloc[val], val_prob)
        metrics = evaluate_threshold(y.iloc[val], val_prob)
        rows.append({
            "fold": number,
            "train_rows": len(train),
            "validation_rows": len(val),
            "validation_cancellation_rate": y.iloc[val].mean(),
            **metrics,
            "train_roc_auc": train_auc,
            "validation_roc_auc": validation_auc,
            "cv_overfitting_gap": train_auc - validation_auc,
            "average_precision": average_precision_score(y.iloc[val], val_prob),
            "selected_pattern_overlap_fraction": float(
                np.isin(groups[val], groups[train]).mean()
            ),
        })
    table = pd.DataFrame(rows)
    mean = table.drop(columns=["fold", "tn", "fp", "fn", "tp", "train_rows",
                               "validation_rows", "validation_cancellation_rate"]).mean().to_dict()
    mean["cv_overfitting_warning"] = bool(mean["cv_overfitting_gap"] > GAP_WARNING)
    return table, mean


def suggest_parameters(trial, model_name):
    if model_name == "logreg":
        params = {
            "C": trial.suggest_float(
                "C", 0.001, 100.0, log=True
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }
    elif model_name == "random_forest":
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 300, step=50
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 8, 32, step=2
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 12
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "max_features": trial.suggest_categorical(
                "max_features",
                ["sqrt", 0.2, 0.35, 0.5, 0.7]
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight",
                [None, "balanced", "balanced_subsample"]
            ),
            "max_samples": trial.suggest_categorical(
                "max_samples", [None, 0.7, 0.85]
            ),
        }
    elif model_name == "hist_gradient_boosting":
        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.2, log=True
            ),
            "max_iter": trial.suggest_int(
                "max_iter", 100, 400, step=50
            ),
            "max_leaf_nodes": trial.suggest_categorical(
                "max_leaf_nodes",
                [15, 31, 47, 63, 95, 127]
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 5, 60, step=5
            ),
            "l2_regularization": trial.suggest_categorical(
                "l2_regularization",
                [0, 0.01, 0.1, 1, 3, 10, 20, 30]
            ),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            "max_features": trial.suggest_float(
                "max_features", 0.5, 1.0, step=0.1
            ),
        }
    elif model_name == "mlp":
        params = {
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", ["auto", 64, 128, 256]),
        }
    elif model_name == "svm_rbf":
        params = {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    elif model_name == "catboost":
        params = {
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "iterations": trial.suggest_int("iterations", 200, 800, step=100),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return {
        f"classifier__{name}": value
        for name, value in params.items()
    }



def choose_best_feasible_trial(trials):
    """Maximize validation ROC-AUC among trials with a mean CV gap <= 0.02."""
    eligible = trials.loc[
        np.isfinite(trials["validation_roc_auc"])
        & np.isfinite(trials["cv_overfitting_gap"])
        & trials["cv_overfitting_gap"].le(MAX_OVERFITTING_GAP)
    ]
    if eligible.empty:
        raise ValueError(
            "No trial satisfies the 2% CV overfitting limit. "
            "Trial and fold results are saved. Search more regularized configurations."
        )
    return eligible.sort_values(
        ["validation_roc_auc", "cv_overfitting_gap", "trial"],
        ascending=[False, True, True],
    ).iloc[0]


def tune_selected_model(model_name, config, X, y, folds, n_trials, fingerprints):
    import optuna

    output = SELECTED_TUNING_DIR / model_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    trial_rows = []
    fold_tables = {}
    summaries = {}

    def objective(trial):
        params = suggest_parameters(trial, model_name)
        fold_table, mean = selected_cv(model_name, config, X, y, folds, params)
        fold_tables[trial.number] = fold_table
        summaries[trial.number] = mean
        trial_rows.append({
            "trial": trial.number, **params, **mean,
            "meets_overfitting_limit": bool(mean["cv_overfitting_gap"] <= MAX_OVERFITTING_GAP),
        })
        print(f"{model_name} trial {trial.number + 1}/{n_trials}: "
              f"validation AUC={mean['validation_roc_auc']:.5f}, "
              f"train-validation gap={mean['cv_overfitting_gap']:.5f}, "
              f"eligible={mean['cv_overfitting_gap'] <= MAX_OVERFITTING_GAP}", flush=True)
        return mean["validation_roc_auc"]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.enqueue_trial(REFERENCE_TRIAL[model_name])
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    # Preserve all trial/fold scores, even when no trial meets the limit.
    output.mkdir(parents=True, exist_ok=False)
    trial_table = pd.DataFrame(trial_rows)
    trial_table.to_csv(output / "optuna_trials.csv", index=False)
    pd.concat([table.assign(trial=number) for number, table in fold_tables.items()],
              ignore_index=True).to_csv(output / "optuna_folds.csv", index=False)

    # Optuna searches for high AUC; never select an infeasible trial.
    best_row = choose_best_feasible_trial(trial_table)
    best_number = int(best_row["trial"])
    best = next(trial for trial in study.trials if trial.number == best_number)
    mean = summaries[best.number]
    print(f"Eligible trials: {int(trial_table['meets_overfitting_limit'].sum())}/{len(trial_table)}; "
          f"selected trial {best.number}")
    import sklearn
    from importlib.metadata import version

    result = {
        **config,
        **fingerprints,
        "tuning_grouping": "selected_features",
        "tuning_folds_sha256": fold_fingerprint(X, folds),
        "best_params": {f"classifier__{name}": value for name, value in best.params.items()},
        "roc_auc": mean["validation_roc_auc"],
        "cv_mean_train_roc_auc": mean["train_roc_auc"],
        "cv_mean_validation_roc_auc": mean["validation_roc_auc"],
        "cv_overfitting_gap": mean["cv_overfitting_gap"],
        "cv_overfitting_warning": mean["cv_overfitting_warning"],
        "cv_selected_pattern_overlap_fraction": mean["selected_pattern_overlap_fraction"],
        "cv_metrics": mean,
        "optimization": "optuna_tpe",
        "optimization_metric": "mean_validation_roc_auc",
        "selection_constraint": "mean_train_minus_validation_roc_auc <= 0.02",
        "max_cv_overfitting_gap": MAX_OVERFITTING_GAP,
        "best_trial": best.number,
        "n_trials": n_trials,
        "random_seed": SEED,
        "sklearn_version": sklearn.__version__,
        "optuna_version": version("optuna"),
        **({"catboost_version": version("catboost")} if model_name == "catboost" else {}),
        "threshold": DECISION_THRESHOLD,
        "cv_limitation": "Feature list was chosen on development; tuning CV is selection-dependent.",
    }
    fold_tables[best.number].to_csv(output / "best_folds.csv", index=False)
    (output / "best_config.json").write_text(json.dumps(result, indent=4) + "\n", encoding="utf-8")
    return result


def consolidate_selected_tuning():
    configs = {}
    for name in MODELS:
        path = SELECTED_TUNING_DIR / name / "best_config.json"
        if path.exists():
            config = json.loads(path.read_text(encoding="utf-8"))
            if (config.get("max_cv_overfitting_gap") != MAX_OVERFITTING_GAP
                    or config["cv_overfitting_gap"] > MAX_OVERFITTING_GAP
                    or config.get("tuning_grouping") != "selected_features"
                    or not config.get("tuning_folds_sha256")
                    or config.get("cv_selected_pattern_overlap_fraction") != 0):
                raise ValueError(f"Outdated or infeasible configuration: {name}. Rerun constrained tuning.")
            configs[name] = config
    SELECTED_TUNING_DIR.mkdir(parents=True, exist_ok=True)
    SELECTED_CONFIG_PATH.write_text(json.dumps(configs, indent=4) + "\n", encoding="utf-8")
    records = [{"model": name, "n_features": len(config["features"]), **config["cv_metrics"]}
               for name, config in configs.items()]
    pd.DataFrame(records).to_csv(SELECTED_TUNING_DIR / "retuning_comparison.csv", index=False)
    print(pd.DataFrame(records).round(4).to_string(index=False))


def run_selected_tuning(model_name, trials=None):
    names = MODELS if model_name == "all" else [model_name]
    X, y, initial_folds = load_development()
    fingerprints = current_data_fingerprints()
    initial_hash = fold_fingerprint(X, initial_folds)

    for name in names:
        config = load_selected_config(name)
        if (any(config.get(key) != value for key, value in fingerprints.items())
                or config["selection_folds_sha256"] != initial_hash):
            raise ValueError(f"Feature selection is stale for {name}; rerun it.")

        # Stage 2: group only by the predictors selected for this model.
        folds = make_grouped_folds(X, y, config["features"])
        fold_hash = fold_fingerprint(X, folds)
        print(f"\n{name}: {config['features']}", flush=True)
        print("Five model-specific folds; zero selected-predictor pattern overlap.", flush=True)
        for number, (train, val) in enumerate(folds, 1):
            print(f"  Fold {number}: train={len(train):,}, validation={len(val):,}, "
                  f"cancellation rate={y.iloc[val].mean():.4%}", flush=True)

        path = SELECTED_TUNING_DIR / name / "best_config.json"
        if path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if (any(previous.get(key) != value for key, value in config.items())
                    or previous.get("tuning_grouping") != "selected_features"
                    or previous.get("tuning_folds_sha256") != fold_hash
                    or previous.get("cv_selected_pattern_overlap_fraction") != 0
                    or previous.get("max_cv_overfitting_gap") != MAX_OVERFITTING_GAP
                    or previous["cv_overfitting_gap"] > MAX_OVERFITTING_GAP):
                raise ValueError(f"Stale tuning result for {name}; archive previous outputs before rerunning.")
            print(f"Already tuned: {name}; retaining completed constrained output.")
        else:
            tune_selected_model(name, config, X, y, folds,
                                trials or SELECTED_TRIALS[name], fingerprints)
        consolidate_selected_tuning()

    print("Development only. Final test was not evaluated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all"] + MODELS, default="all")
    parser.add_argument("--trials", type=int, default=None,
                        help="Override the default Optuna trial budget.")
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be positive")
    run_selected_tuning(args.model, args.trials)


if __name__ == "__main__":
    main()
