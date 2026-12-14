from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regression.blend_model import RF_XGBOOST_NAME
from regression.workflow import ARTIFACT_DIR, DATASET_PATH


def plot_regression_comparison(results, monthly_errors, output_dir, prefix):
    """Save test metrics and booking-month prediction bias for all models."""
    names = results["Model"]
    colors = ["#007f73" if name.startswith(RF_XGBOOST_NAME) else "#526b85" for name in names]
    position = np.arange(len(names))
    figure = Figure(figsize=(11, max(5, 0.4 * len(names))), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 4, sharey=True)
    for axis, metric, label in zip(
        axes, ("MAE", "RMSE", "R2", "Mean Error"), ("MAE", "RMSE", "R²", "Mean error")
    ):
        axis.barh(position, results[metric], color=colors)
        axis.set_xlabel(label)
        axis.axvline(0, color="#222222", linewidth=0.8)
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(position, names)
    axes[0].invert_yaxis()
    figure.suptitle(f"{prefix.split('_')[0].title()} holdout performance")
    figure.savefig(output_dir / f"{prefix}_comparison.png", dpi=150)

    if monthly_errors.empty:
        return
    figure = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    months = monthly_errors.index.to_timestamp()
    for name in monthly_errors:
        highlight = name.startswith(RF_XGBOOST_NAME)
        axis.plot(months, monthly_errors[name], label=name,
                  linewidth=2.5 if highlight else 1, alpha=1 if highlight else 0.65)
    axis.axhline(0, color="#222222", linewidth=0.8)
    axis.set(xlabel="Booking month", ylabel="Mean predicted ADR − actual ADR")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    axis.tick_params(axis="x", labelrotation=30)
    figure.savefig(output_dir / f"{prefix}_monthly_mean_error.png", dpi=150)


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
