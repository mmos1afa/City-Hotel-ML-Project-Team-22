"""Print the regression results table: train, validation and test scores for every model.

It only reads the saved table. Nothing is trained or tested.
Run: python -m regression.show_results
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_ROOT / "reports" / "regression" / "all_models_comparison.csv"

SPLITS = ("Train", "Validation", "Test")
GROUPS = (
    ("Baseline", lambda name: name.endswith("Baseline") and not name.startswith("Residual")),
    ("Tuned", lambda name: name.endswith("Tuned") and not name.startswith("Residual")),
    ("Blend", lambda name: name == "Three-model Blend"),
    ("Residual hybrid", lambda name: name.startswith("Residual")),
)


def model_group(model_name):
    """Find the display group for a model in the comparison report."""
    return next(group for group, belongs in GROUPS if belongs(model_name))


def split_table(results, split):
    """One split: MAE, RMSE and R2 for every model, with a group label."""
    table = results[["Model", f"{split} MAE", f"{split} RMSE", f"{split} R2"]].copy()
    table.columns = ["Model", "MAE", "RMSE", "R2"]
    table.insert(0, "Group", [model_group(name) for name in table["Model"]])
    return table.round({"MAE": 2, "RMSE": 2, "R2": 3})


def main():
    if not RESULTS_FILE.is_file():
        sys.exit(f"Missing {RESULTS_FILE}")
    results = pd.read_csv(RESULTS_FILE)

    for split in SPLITS:
        print(f"\n===== {split} scores =====")
        table = split_table(results, split)
        if split == "Train" and "Training Time (s)" in results:
            table["Training Time (s)"] = results["Training Time (s)"].round(1)
        print(table.to_string(index=False))

    best = results.loc[results["Validation MAE"].idxmin(), "Model"]
    print(f"\nLowest validation MAE (model-selection criterion): {best}")
    print(f"Read from {RESULTS_FILE}")


if __name__ == "__main__":
    main()
