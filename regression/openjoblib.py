"""Inspect trusted saved pipelines and blend weights without fitting new models."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from joblib import load
from sklearn.ensemble import VotingRegressor

from regression.blending import FittedPredictionBlend
from regression.workflow import ARTIFACT_DIR


def display_saved_model_details(path):
    """Print the saved pipeline steps, settings and feature names or blend weights."""
    print(f"\n========== {path} ==========")
    try:
        pipeline = load(path)
    except (AttributeError, ModuleNotFoundError, ValueError) as error:
        print(f"Could not load model: {error}")
        if "hybrid_model" in str(error):
            # Old combined hybrid files need the deleted regression.hybrid_model module.
            print("This is an old combined hybrid file. Recreate it with: "
                  "python -m regression.test_residual")
        return

    if isinstance(pipeline, FittedPredictionBlend):
        print("Blend weights", dict(zip((name for name, _ in pipeline.estimators), pipeline.weights)))
        return
    if isinstance(pipeline, VotingRegressor):
        print(f"VotingRegressor components {list(pipeline.named_estimators_)}")
        print(f"Weights {pipeline.weights}")
        return

    for step_name, step in pipeline.named_steps.items():
        print(f"\n[{step_name}] {type(step).__name__}")

    model = pipeline.named_steps["model"]
    print("\nModel hyperparameters:")
    for key, value in sorted(model.get_params().items()):
        print(f"  {key:<28} {value}")

    try:
        names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        print(f"\nFeatures after preprocessing: {len(names)}")
        print("First 15:", list(names[:15]))
    except Exception as error:
        print(f"\n(could not read feature names: {error})")


describe = display_saved_model_details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect saved regression pipelines and voting weights.")
    parser.add_argument("paths", nargs="*", type=Path)
    joblib_paths = parser.parse_args().paths or sorted(ARTIFACT_DIR.rglob("*.joblib"))
    if not joblib_paths:
        raise FileNotFoundError(f"No .joblib model files found under: {ARTIFACT_DIR}")

    for path in joblib_paths:
        display_saved_model_details(path)
