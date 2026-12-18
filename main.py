"""Short commands for comparing the project models and demonstrating them live."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from clustering.evaluation import (
    compare_ward_models, evaluate_tuned_gmm, render_project_results, run_baselines,
    ward_historical_profiles,
)
from clustering.features import BASELINE_COLUMNS, parse_week, read_booking_row
from clustering.models.gmm import explain_booking_prediction, parse_booking, predict_booking_csv
from clustering.models.ward import predict_week_csv, run_week_prediction
from clustering.preprocessing import PROJECT_ROOT, TEST_START
from clustering.tuning import FINAL_WARD_SEASON_WEIGHT, WEEKLY_WARD_CLUSTERS

OUTPUTS = PROJECT_ROOT / "outputs" / "clustering" / "project_comparison"
PREDICTIONS = OUTPUTS / "predictions"
ARTIFACTS = PROJECT_ROOT / "artifacts" / "clustering" / "project_models"
WORKFLOW_FILES = (
    "main.py", "clustering/features.py", "clustering/preprocessing.py", "clustering/tuning.py",
    "clustering/models/__init__.py", "clustering/models/gmm.py", "clustering/models/ward.py",
    "clustering/evaluation/__init__.py",
)


def show_baselines():
    report = run_baselines()
    save_tables({f"booking_{name}": table for name, table in report.items()})
    print("Booking baselines | train before 2017, test on 2017 arrivals")
    print(report["scores"].round(4).to_string(index=False))
    print(f"Results saved to {OUTPUTS}")


def save_tables(tables):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUTPUTS / f"{name}.csv", index=False)


def run_evaluation(command):
    ward_scores, ward_forecasts = compare_ward_models(include_tree=command != "compare")
    tables = {}
    if command in ("compare", "report"):
        baselines = run_baselines()
        tables.update({f"booking_{name}": table for name, table in baselines.items()})
        tables.update(ward_scores=ward_scores, ward_forecasts=ward_forecasts)
        print("Booking baselines | train before 2017, test on 2017 arrivals")
        print(baselines["scores"].round(4).to_string(index=False))
        print("\nWeekly Ward comparison | 30-day and 14-day forecasts on 2017 arrivals")
        print(ward_scores.round(4).to_string(index=False))
    if command in ("evaluate", "report"):
        gmm_scores, gmm_profiles = evaluate_tuned_gmm()
        tuned_scores = ward_scores.loc[ward_scores.season_weight.eq(FINAL_WARD_SEASON_WEIGHT)]
        tuned_forecasts = ward_forecasts.loc[ward_forecasts.season_weight.eq(FINAL_WARD_SEASON_WEIGHT)]
        tables.update(tuned_gmm_scores=gmm_scores, tuned_gmm_profiles=gmm_profiles,
                      tuned_ward_scores=tuned_scores, tuned_ward_forecasts=tuned_forecasts)
        if command == "report":
            tables["tuned_ward_history_profiles"] = ward_historical_profiles()
        print("\nTuned GMM | booking groups on 2017 arrivals")
        print(gmm_scores.round(4).to_string(index=False))
        if command == "evaluate":
            print("\nTuned Ward | 30-day and 14-day forecasts on 2017 arrivals")
            print(tuned_scores.round(4).to_string(index=False))
    save_tables(tables)
    print(f"Results saved to {OUTPUTS}")
    if command == "report":
        save_report(tables)


def save_report(tables):
    from clustering.visualization import (
        PROJECT_PLOT_NAMES, TEST_PLOT_NAMES, plot_baseline_comparison, plot_booking_test_results,
        plot_project_models, plot_ward_forecasts, plot_ward_test_results,
    )

    plots = OUTPUTS.parent / "project_visualizations"
    plot_project_models(plots)
    booking_results, ward_results, ward_forecasts, baseline_comparison = (plots / name for name in TEST_PLOT_NAMES)
    plot_booking_test_results(
        tables["booking_scores"], tables["tuned_gmm_scores"], tables["tuned_gmm_profiles"], booking_results,
    )
    plot_ward_test_results(tables["ward_scores"], tables["ward_forecasts"], ward_results)
    plot_ward_forecasts(tables["tuned_ward_forecasts"], ward_forecasts)
    plot_baseline_comparison(tables["booking_scores"], baseline_comparison)
    model_files = save_project_models()
    results_path = OUTPUTS / "RESULTS.md"
    results_path.write_text(render_project_results(tables), encoding="utf-8")
    output_path = OUTPUTS / "project_results.zip"
    submission_path = OUTPUTS / "final_workflow_files.zip"
    with TemporaryDirectory(dir=OUTPUTS) as directory:
        temporary_path = Path(directory) / output_path.name
        with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(results_path, results_path.name)
            for name in tables:
                archive.write(OUTPUTS / f"{name}.csv", f"tables/{name}.csv")
            for name in (*PROJECT_PLOT_NAMES, *TEST_PLOT_NAMES):
                archive.write(plots / name, f"plots/{name}")
            for path in model_files:
                archive.write(path, f"models/{path.name}")
            for name in (
                "README.md", "clustering/GMM_WARD_README.md",
                "clustering/TESTING_NOTES.md", "clustering/WORKFLOW_GUIDE.md",
            ):
                if (PROJECT_ROOT / name).is_file():
                    archive.write(PROJECT_ROOT / name, name)
        temporary_path.replace(output_path)
        temporary_submission = Path(directory) / submission_path.name
        with ZipFile(temporary_submission, "w", compression=ZIP_DEFLATED) as archive:
            for name in (*WORKFLOW_FILES, "clustering/visualization.py"):
                archive.write(PROJECT_ROOT / name, name)
            archive.write(results_path, results_path.name)
        temporary_submission.replace(submission_path)
    print(f"Saved the tables, figures, notes, and fitted models to {output_path}")
    print(f"Saved the eight workflow files, visualization code, and results to {submission_path}")


def save_project_models():
    """Save the fitted tuned models and the inputs needed to reuse them locally."""
    from sklearn import __version__ as sklearn_version

    from clustering.features import build_weeks
    from clustering.models.gmm import fit_tuned_gmm
    from clustering.models.ward import GROUPS, fit_ward_groups
    from clustering.preprocessing import (
        GMM_DATA_PATH, pre_2017_weeks, save_clustering_artifacts, seasonal_ward_matrices,
    )

    gmm = fit_tuned_gmm()["artifact"]
    weeks, _ = build_weeks(GMM_DATA_PATH)
    history = pre_2017_weeks(weeks)
    features, _, _ = seasonal_ward_matrices(
        history, history.iloc[:1], season_weight=FINAL_WARD_SEASON_WEIGHT,
    )
    ward, groups = fit_ward_groups(features, history, WEEKLY_WARD_CLUSTERS)
    models = {
        "tuned_gmm": {**gmm, "sklearn_version": sklearn_version},
        "tuned_ward": {
            "estimator": ward, "history": history, "group_names": GROUPS, "group_positions": groups,
            "clusters": WEEKLY_WARD_CLUSTERS, "season_weight": FINAL_WARD_SEASON_WEIGHT,
            "sklearn_version": sklearn_version,
        },
    }
    save_clustering_artifacts(models, ARTIFACTS)
    return [ARTIFACTS / f"{name}.joblib" for name in models]


def show_gmm_booking(row):
    result = explain_booking_prediction(parse_booking(row))
    print(f"Pre-2017 training rows  {result['training_bookings']:,}")
    print(f"GMM group            {result['group']} ({result['membership']:.2%})")
    print(f"Runner-up group      {result['runner_up']} ({result['runner_up_membership']:.2%})")
    print(f"Decision tree group  {result['tree_group']}")
    print(f"Groups agree         {'Yes' if result['tree_matches'] else 'No'}")
    print(f"Borderline           {'Yes' if result['borderline'] else 'No'}")
    for condition in result["tree_conditions"]:
        print(f"  - {condition}")


def input_csv(path):
    rows = pd.read_csv(path)
    if "ArrivalDateYear" in rows:
        rows = rows.loc[pd.to_numeric(rows.ArrivalDateYear).ge(TEST_START.year)]
    if rows.empty:
        raise ValueError("The CSV has no test rows. Arrivals with dates must be from 2017 onward.")
    return rows


def save_predictions(results, command, source=None, output=None):
    if source is not None or output is not None:
        path = output or PREDICTIONS / f"{command}.csv"
        if source is not None and path.resolve() == source.resolve():
            raise ValueError("Choose an output path different from the input CSV.")
        path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(path, index=False)
        print(f"Saved {len(results)} prediction rows to {path}")
    print(results.head(10).to_string(index=False, float_format=lambda value: f"{value:.4g}"))


def add_input_options(parser, help_text):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("row", nargs="?", help=help_text)
    choice.add_argument("--csv", type=Path, help="Test a CSV without fitting on its rows.")
    parser.add_argument("--output", type=Path, help="Save predictions to this CSV.")


def run_project(arguments):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("compare", help="Evaluate the four booking baselines and the weekly Ward forecasts.")
    commands.add_parser("evaluate", help="Evaluate tuned GMM and tuned weekly Ward on 2017 arrivals.")
    commands.add_parser("report", help="Save the comparison, tuned results, plots, and notes in one ZIP.")
    baselines = commands.add_parser("baselines", help="Run spherical GMM and Ward with and without PCA.")
    add_input_options(baselines, "Comma-separated booking: " + ", ".join(BASELINE_COLUMNS))
    gmm = commands.add_parser("gmm", help="Assign one reservation with the selected GMM.")
    add_input_options(gmm, "Lead time,nights,guests,country.")
    ward = commands.add_parser("ward", help="Forecast an arrival week with tuned Ward.")
    add_input_options(ward, "Single week: Monday,90-day count,60-day count,30-day count,14-day count.")
    ward.add_argument("--target", type=int, help="Optional hotel booking target.")
    ward.add_argument("--groups", type=int, choices=(2, 3), default=WEEKLY_WARD_CLUSTERS,
                      help="Number of main groups in the historical Ward tree (default: %(default)s).")

    args = parser.parse_args(arguments)
    try:
        if args.command is None:
            parser.print_help()
            return
        if args.command in ("compare", "evaluate", "report"):
            run_evaluation(args.command)
            return
        rows = input_csv(args.csv) if args.csv else None
        if args.command == "baselines":
            if rows is None and args.row is None:
                if args.output:
                    parser.error("Provide a booking row or --csv when using --output.")
                show_baselines()
                return
            if rows is None:
                rows = pd.DataFrame([read_booking_row(args.row, BASELINE_COLUMNS)], columns=BASELINE_COLUMNS)
            results = run_baselines(rows)["predictions"]
        elif args.command == "gmm":
            row = args.row or "210,3,2,DEU"
            if rows is None and args.output is None:
                show_gmm_booking(row)
                return
            if rows is None:
                rows = pd.DataFrame([parse_booking(row)])
            results = predict_booking_csv(rows)
        else:
            if rows is None and args.output is None:
                run_week_prediction(
                    row=args.row, replay=None if args.row else "2017-04-17",
                    target=args.target, clusters=args.groups, require_followup=True,
                )
                return
            if rows is None:
                rows = pd.DataFrame([vars(parse_week(
                    args.row or "2017-04-17,182,267,306,307", require_followup=True,
                ))])
            results = predict_week_csv(rows, target=args.target, clusters=args.groups)
        save_predictions(results, args.command, args.csv, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def __getattr__(name):
    if name not in {
        "run_clustering_baseline", "run_clustering_comparison", "run_gmm_baseline", "run_gmm_experiment",
    }:
        raise AttributeError(name)
    from clustering import experiment_cli

    return getattr(experiment_cli, name)


def main():
    arguments = sys.argv[1:]
    if arguments and arguments[0].startswith("--") and arguments[0] != "--help":
        from clustering.experiment_cli import main as run_experiment

        run_experiment()
    else:
        run_project(arguments)


if __name__ == "__main__":
    main()
