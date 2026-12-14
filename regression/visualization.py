from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import pandas as pd

from regression.workflow import ARTIFACT_DIR, DATASET_PATH


def plot_mae_comparison(results, output_path, test_rows):
    """Horizontal bar chart of test MAE, one bar per model, coloured by group."""
    colors = {"baseline": "#00b894", "tuned": "#6a4ce2", "blend": "#257de0", "hybrid": "#f47230"}
    figure = Figure(figsize=(9, 1.8 + 0.5 * len(results)), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    bars = axis.barh(results["Model"], results["MAE"], height=0.6, color=results["Group"].map(colors))
    axis.bar_label(bars, fmt="%.3f", padding=4, color="#191919")
    axis.invert_yaxis()
    figure.suptitle(f"Test MAE on {test_rows:,} bookings (lower is better)", color="#191919")
    axis.set_xlabel("Mean absolute error of ADR", color="#666666")
    axis.set_xlim(0, results["MAE"].max() * 1.15)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors="#666666")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    figure.savefig(output_path, dpi=150)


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
