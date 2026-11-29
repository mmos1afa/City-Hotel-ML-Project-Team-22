import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from joblib import load

ARTIFACT_DIR = CURRENT_DIR.parent / "artifacts" / "regression"


def describe(path):
    print(f"\n========== {path.relative_to(ARTIFACT_DIR)} ==========")
    try:
        pipeline = load(path)
    except (ModuleNotFoundError, ValueError) as error:
        print(f"Could not load model: {error}")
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


if __name__ == "__main__":
    joblib_paths = sorted(ARTIFACT_DIR.rglob("*.joblib"))
    if not joblib_paths:
        raise FileNotFoundError(f"No .joblib model files found under: {ARTIFACT_DIR}")

    for path in joblib_paths:
        describe(path)