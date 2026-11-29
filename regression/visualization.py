import matplotlib.pyplot as plt
import pandas as pd

from regression.workflow import ARTIFACT_DIR, DATASET_PATH


def plot_adr_outliers():
    adr = pd.read_csv(DATASET_PATH, usecols=["ADR"])["ADR"].dropna()
    if adr.empty:
        raise ValueError(f"No ADR values found in dataset: {DATASET_PATH}")

    q1 = adr.quantile(0.25)
    q3 = adr.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_count = ((adr < lower_bound) | (adr > upper_bound)).sum()

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.boxplot(
        adr,
        flierprops={
            "marker": "o",
            "markerfacecolor": "red",
            "markeredgecolor": "red",
            "markersize": 4,
            "alpha": 0.5,
        },
    )
    axis.set_title("ADR Outliers (1.5 x IQR Rule)")
    axis.set_ylabel("ADR")
    axis.set_xticks([])
    axis.grid(axis="y", alpha=0.3)

    output_path = ARTIFACT_DIR / "adr_outliers.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)

    print(f"ADR outlier range: below {lower_bound:.2f} or above {upper_bound:.2f}")
    print(f"Outlier count: {outlier_count:,} of {len(adr):,}")
    print(f"Saved graph to: {output_path}")
    plt.show()


if __name__ == "__main__":
    plot_adr_outliers()
