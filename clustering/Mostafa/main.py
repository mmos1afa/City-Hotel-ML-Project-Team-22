"""Self-contained entry point for Mostafa's clustering pipeline (Baseline -> Tuned K-Means -> Tuned DBSCAN -> Bundle)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Allow direct execution via `python clustering/Mostafa/main.py` from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Limit loky worker threads before importing clustering modules so Windows stays quiet.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from clustering.Mostafa.baseline import run_baseline
from clustering.Mostafa.dbscan_tuned import run_tuned_dbscan, tune_dbscan_with_optuna
from clustering.Mostafa.kmeans_tuned import run_tuned_kmeans, tune_kmeans_with_optuna
from clustering.Mostafa.predict import fit_and_save_bundle
from clustering.Mostafa.utils import BUNDLE_PATH, DATA_PATH, OUTPUT_DIR, load_bookings


def main() -> None:
    """Run Step 1 Baseline, Step 2A Tuned K-Means, Step 2B Tuned DBSCAN, and export the Tuned-only bundle."""
    parser = argparse.ArgumentParser(description="City Hotel Clustering Pipeline (Baseline + Tuned K-Means + Tuned DBSCAN).")
    parser.add_argument("--tune", action="store_true", help="Also run Constrained Optuna searches for K-Means and DBSCAN.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Load the cleaned dataset once so every step shares the same rows.
    bookings = load_bookings(DATA_PATH)

    # Optionally re-run both Constrained Optuna searches live before printing locked winning runs.
    if args.tune:
        km_opt = tune_kmeans_with_optuna(bookings)
        print("\n=== CONSTRAINED OPTUNA K-MEANS (5 <= K <= 8, 5%-40% size, PCA var >= 70%) ===")
        print(km_opt["all_configs_df"].to_string(index=False))
        print("\n--- K-Means Optuna Top-3 Held-Out Profiling ---")
        print(km_opt["top3_profile_df"].to_string(index=False))

        db_opt = tune_dbscan_with_optuna(bookings)
        print("\n=== CONSTRAINED OPTUNA DBSCAN (1% <= noise% <= 6%, clusters <= 25, largest >= 40%) ===")
        print(db_opt["top3_profile_df"].to_string(index=False))

    # Step 1: Shared 25D Mixed-Type Baseline (K-Means + DBSCAN, No-PCA vs PCA-5)
    run_baseline(bookings)

    # Step 2A: Tuned K-Means (5 behavioral inputs -> clip_yeo_johnson -> PCA=3 -> K=7)
    kmeans_res = run_tuned_kmeans(bookings)

    # Step 2B: Tuned DBSCAN Outlier Screening (7 unclipped risk inputs -> StandardScaler -> eps=1.5393, min=98)
    dbscan_res = run_tuned_dbscan(bookings)

    # Export ONE bundle for the 2 Tuned models + their D6 surrogate trees (nothing trained twice).
    bundle = fit_and_save_bundle(
        DATA_PATH,
        BUNDLE_PATH,
        bookings=bookings,
        tuned_km=kmeans_res,
        tuned_db=dbscan_res,
    )
    bundle_size_mb = BUNDLE_PATH.stat().st_size / (1024.0 * 1024.0)
    print(f"\nExported Tuned-only models bundle -> {BUNDLE_PATH} ({bundle_size_mb:.2f} MB)")
    print(f"Holdout D6 Surrogate Tree Fidelities (%): {bundle['metadata']['tree_holdout_fidelity_pct']}")
    print(
        "Next commands: `python -m clustering.Mostafa.predict --demo-all` | "
        "`python -m clustering.Mostafa.kmeans_tuned --tune --validate` | `python -m clustering.Mostafa.visuals`"
    )


if __name__ == "__main__":
    main()
