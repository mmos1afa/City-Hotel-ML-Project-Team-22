
import matplotlib.pyplot as plt
import pandas as pd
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

    # 4. ADR by arrival month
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
        plot_adr_distribution(
            df,
            name,
            project_dir / "artifacts" / "regression" / "adr_distribution.png",
        )
