"""Inspect ADR, booking lead times and guest counts with summaries and plots."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.workflow import ARTIFACT_DIR, load_regression_data


# Charts for price patterns and unusual bookings
def plot_adr_distribution(df, dataset_name, output_path):
    adr = df["ADR"].dropna()
    if adr.empty:
        raise ValueError(f"No ADR values found for {dataset_name}")

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.hist(adr, bins=50, edgecolor="white")
    axis.axvline(
        adr.median(),
        color="red",
        linestyle="--",
        label=f"Median: {adr.median():.2f}",
    )
    axis.set_title(f"ADR Distribution - {dataset_name}")
    axis.set_xlabel("ADR")
    axis.set_ylabel("Number of bookings")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    print(f"\nSaved ADR distribution graph to: {output_path}")
    plt.show()
    plt.close(figure)


def plot_lead_time_histogram(df, output_path):
    """Histogram of LeadTime (days between booking and arrival)."""
    lead_time = df["LeadTime"].dropna()
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.hist(lead_time, bins=50, edgecolor="white")
    axis.axvline(
        lead_time.median(),
        color="red",
        linestyle="--",
        label=f"Median: {lead_time.median():.0f} days",
    )
    axis.set_title("LeadTime Distribution")
    axis.set_xlabel("LeadTime (days)")
    axis.set_ylabel("Number of bookings")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    print(f"\nSaved LeadTime histogram to: {output_path}")
    plt.show()
    plt.close(figure)


SCATTER_FEATURES = [
    "LeadTime",
    "Adults",
    "DayofBooking",
    "StaysInWeekNights",
    "StaysInWeekendNights",
    "Children",
]


def plot_feature_vs_adr(df, output_dir, features=SCATTER_FEATURES):
    """One scatter plot of ADR against each feature."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for feature in features:
        figure, axis = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=df, x=feature, y="ADR", alpha=0.3, ax=axis)
        axis.set_title(f"{feature} vs ADR")
        figure.tight_layout()
        output_path = output_dir / f"{feature}_vs_adr.png"
        figure.savefig(output_path, dpi=150)
        print(f"Saved {feature} vs ADR graph to: {output_path}")
        plt.show()
        plt.close(figure)


def plot_adr_by_children(df, output_path):
    """Box plot of ADR for each number of children."""
    data = df.dropna(subset=["Children"]).assign(Children=lambda d: d["Children"].astype(int))
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=data, x="Children", y="ADR", ax=axis)
    axis.set_title("ADR by Number of Children")
    axis.grid(axis="y", alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    print(f"\nSaved ADR by children box plot to: {output_path}")
    plt.show()
    plt.close(figure)


def plot_adr_correlation(df, output_path):
    """Horizontal bar chart of each numeric feature's correlation with ADR."""
    correlation = df.corr(numeric_only=True)["ADR"]
    correlation = correlation.drop("ADR")
    correlation = correlation.sort_values()

    figure, axis = plt.subplots(figsize=(10, 8))
    correlation.plot(kind="barh", ax=axis)
    axis.set_title("Feature Correlation with ADR")
    axis.set_xlabel("Correlation Coefficient")
    axis.grid(axis="x")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    print(f"\nSaved ADR correlation graph to: {output_path}")
    plt.show()
    plt.close(figure)


RESULTS_PATH = PROJECT_ROOT / "reports" / "regression" / "all_models_comparison.csv"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "reports" / "regression" / "model_comparison.png"
OVERFITTING_PATH = PROJECT_ROOT / "reports" / "regression" / "overfitting_gap.png"

# One colour per kind of model, in the fixed order of the reference palette.
MODEL_GROUPS = (
    ("Baseline", "#257de0", lambda name: name.endswith("Baseline") and not name.startswith("Residual")),
    ("Tuned", "#f47230", lambda name: name.endswith("Tuned") and not name.startswith("Residual")),
    ("Blend", "#00b894", lambda name: name == "Three-model Blend"),
    ("Residual hybrid", "#f2a600", lambda name: name.startswith("Residual")),
)


INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def model_colours(model_names):
    """The colour of each model's group."""
    return [next(colour for _, colour, belongs in MODEL_GROUPS if belongs(name)) for name in model_names]


def add_group_legend(figure):
    handles = [Patch(color=colour, label=label) for label, colour, _ in MODEL_GROUPS]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor=MUTED)


def plot_model_results(results_path, output_path):
    """Bar charts of validation MAE and test MAE for every model (lower is better)."""
    results = pd.read_csv(results_path).sort_values("Validation MAE", ascending=False)
    ink, muted, grid = INK, MUTED, GRID

    figure, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
    for axis, split in zip(axes, ("Validation", "Test")):
        values = results[f"{split} MAE"]
        colours = model_colours(results["Model"])
        axis.barh(results["Model"], values, color=colours, height=0.7)
        for position, value in enumerate(values):
            axis.text(value + 0.25, position, f"{value:.2f}", va="center", fontsize=9, color=ink)
        axis.set_title(f"{split} MAE", loc="left", fontsize=12, color=ink)
        axis.set_xlim(0, values.max() * 1.15)
        axis.xaxis.grid(True, color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c2c2c2")

    best = results.loc[results["Validation MAE"].idxmin(), "Model"]
    figure.suptitle(f"{best} has the lowest validation MAE", x=0.01, ha="left", fontsize=15, color=ink)
    figure.text(0.01, 0.915, "Mean absolute error of the ADR prediction, lower is better. Models are sorted by validation MAE.",
                ha="left", fontsize=10, color=muted)
    add_group_legend(figure)
    figure.tight_layout(rect=(0, 0.06, 1, 0.9))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    print(f"\nSaved model comparison graph to: {output_path}")
    plt.show()
    plt.close(figure)


def plot_overfitting_gap(results_path, output_path):
    """Bar chart of validation MAE minus train MAE: how much worse each model is on unseen data."""
    results = pd.read_csv(results_path)
    results["Gap"] = results["Validation MAE"] - results["Train MAE"]
    results = results.sort_values("Gap")

    figure, axis = plt.subplots(figsize=(11, 6.5))
    axis.barh(results["Model"], results["Gap"], color=model_colours(results["Model"]), height=0.7)
    for position, (gap, train, validation) in enumerate(
        zip(results["Gap"], results["Train MAE"], results["Validation MAE"])
    ):
        axis.text(gap + 0.04, position, f"{gap:.2f}   (train {train:.2f}, validation {validation:.2f})",
                  va="center", fontsize=9, color=INK)
    axis.set_xlim(0, results["Gap"].max() * 1.6)
    axis.set_xlabel("Validation MAE minus train MAE", color=MUTED)
    axis.xaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#c2c2c2")

    worst = results.iloc[-1]
    figure.suptitle(f"{worst['Model']} overfits the most: its validation error is {worst['Gap']:.2f} higher than its train error",
                    x=0.01, ha="left", fontsize=14, color=INK)
    figure.text(0.01, 0.915, "A bigger gap means more overfitting. A small gap with a high error (Linear Regression, "
                "Random Forest Baseline) means underfitting, not a good model.", ha="left", fontsize=9.5, color=MUTED)
    add_group_legend(figure)
    figure.tight_layout(rect=(0, 0.06, 1, 0.9))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    print(f"\nSaved overfitting graph to: {output_path}")
    plt.show()
    plt.close(figure)


# Printed summaries
def profile_long_lead_bookings(df, min_lead_time=500):
    """Print a summary of the bookings made more than min_lead_time days ahead."""
    long_lead = df[df["LeadTime"] > min_lead_time]
    print(f"\n========== Bookings with LeadTime > {min_lead_time}: {len(long_lead)} ==========")

    print("\nADR values:")
    print(long_lead["ADR"].value_counts())
    print("\nMarketSegment:")
    print(long_lead["MarketSegment"].value_counts())
    print("\nReservedRoomType:")
    print(long_lead["ReservedRoomType"].value_counts())
    print("\nCustomerType:")
    print(long_lead["CustomerType"].value_counts())

    print("\nSummary statistics:")
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(long_lead.describe())


def profile_adr(df, dataset_name):

    print(f"\n========== {dataset_name} ==========")

    # 1. Basic information
    print("\nTotal bookings:", len(df))

    print("\nADR Statistics:")
    print(df["ADR"].describe())

    # 2. Zero ADR bookings
    print("\nBookings with ADR = 0:",
          (df["ADR"] == 0).sum())

    # 3. ADR by room type
    print("\nAverage ADR by ReservedRoomType:")
    print(
        df.groupby("ReservedRoomType")["ADR"]
        .mean()
        .sort_values(ascending=False)
    )

    # 4. ADR by arrival month (only in datasets that still have the month column)
    if "ArrivalDateMonth" in df.columns:
        print("\nAverage ADR by ArrivalDateMonth:")
        print(
            df.groupby("ArrivalDateMonth")["ADR"]
            .mean()
        )

    # 5. Total stay duration
    total_nights = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    print("\nZero-night bookings:", (total_nights == 0).sum())


if __name__ == "__main__":
    df = load_regression_data()
    name = "H2 regression without duplicates"

    profile_adr(df, name)
    profile_long_lead_bookings(df)
    plot_adr_distribution(df, name, ARTIFACT_DIR / "adr_distribution.png")
    plot_lead_time_histogram(df, ARTIFACT_DIR / "leadtime_histogram.png")
    plot_feature_vs_adr(df, ARTIFACT_DIR / "feature_vs_adr")
    plot_adr_by_children(df, ARTIFACT_DIR / "adr_by_children_boxplot.png")
    plot_adr_correlation(df, ARTIFACT_DIR / "adr_correlation.png")
    if RESULTS_PATH.is_file():
        plot_model_results(RESULTS_PATH, MODEL_COMPARISON_PATH)
        plot_overfitting_gap(RESULTS_PATH, OVERFITTING_PATH)
