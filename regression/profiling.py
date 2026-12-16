
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path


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

    project_dir = Path(__file__).resolve().parent.parent

    datasets = [
        ("H2 regression without duplicates", "H2_regression_without_duplicates.csv")
    ]

    for name, filename in datasets:

        path = project_dir / "data" / "cleaned" / filename

        df = pd.read_csv(path)

        profile_adr(df, name)
        profile_long_lead_bookings(df)
        plot_adr_distribution(
            df,
            name,
            project_dir / "artifacts" / "regression" / "adr_distribution.png",
        )
        plot_lead_time_histogram(df, project_dir / "artifacts" / "regression" / "leadtime_histogram.png")
        plot_feature_vs_adr(df, project_dir / "artifacts" / "regression" / "feature_vs_adr")
        plot_adr_by_children(df, project_dir / "artifacts" / "regression" / "adr_by_children_boxplot.png")
        plot_adr_correlation(df, project_dir / "artifacts" / "regression" / "adr_correlation.png")
