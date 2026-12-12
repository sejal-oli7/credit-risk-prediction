"""
Visualize intersectional calibration bootstrap seed stability.

Outputs:
1. Calibration confidence interval width across random seeds.
2. Confidence interval endpoint variability.
3. Intersectional calibration gap interval stability.

This analysis measures bootstrap random-seed sensitivity
conditional on the saved validation predictions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "reports"
    / "neural_network_intersectional_calibration_seed_stability_summary.csv"
)

OUTPUT_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    data = pd.read_csv(INPUT_FILE)

    required = {
        "Intersectional_Group",
        "Applicant_Count",
        "Metric",
        "Point_Estimate",
        "Mean_CI_Width",
        "CI_Width_Range",
        "Std_CI_Lower",
        "Std_CI_Upper",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if len(data) != 60:
        raise ValueError(
            f"Expected 60 rows, found {len(data)}"
        )

    if data[list(required)].isnull().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    if data["Intersectional_Group"].nunique() != 12:
        raise ValueError(
            "Expected 12 unique populations."
        )

    if data["Metric"].nunique() != 5:
        raise ValueError(
            "Expected 5 unique metrics."
        )

    if not (data["Mean_CI_Width"] >= 0).all():
        raise ValueError("Negative confidence interval width found.")

    if not (data["CI_Width_Range"] >= 0).all():
        raise ValueError("Negative confidence interval range found.")

    print(f"Loaded records: {len(data)}")
    print(
        "Populations:",
        data["Intersectional_Group"].nunique(),
    )
    print("Metrics:", sorted(data["Metric"].unique()))

    return data


def plot_ci_width_across_populations(data):
    metric = "Calibration_Gap"

    subset = data[data["Metric"] == metric].copy()

    subset = subset.sort_values("Mean_CI_Width")

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        subset["Intersectional_Group"],
        subset["Mean_CI_Width"],
    )

    ax.set_title(
        "Mean Calibration Gap Confidence Interval Width Across Seeds",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Mean 95% Confidence Interval Width")
    ax.set_ylabel("Intersectional Population")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_calibration_mean_ci_width.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def plot_endpoint_variability(data):
    metric = "Calibration_Gap"

    subset = data[data["Metric"] == metric].copy()

    subset = subset.sort_values("Std_CI_Lower")

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.plot(
        subset["Std_CI_Lower"],
        subset["Intersectional_Group"],
        marker="o",
        linewidth=2,
        markersize=7,
        label="Lower endpoint",
    )

    ax.plot(
        subset["Std_CI_Upper"],
        subset["Intersectional_Group"],
        marker="s",
        linewidth=2,
        markersize=7,
        label="Upper endpoint",
    )

    ax.set_title(
        "Calibration Gap Confidence Interval Endpoint Variability",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Standard Deviation Across Random Seeds")
    ax.set_ylabel("Intersectional Population")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_calibration_endpoint_variability.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def plot_ci_width_range(data):
    metric = "Calibration_Gap"

    subset = data[data["Metric"] == metric].copy()

    subset = subset.sort_values("CI_Width_Range")

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        subset["Intersectional_Group"],
        subset["CI_Width_Range"],
    )

    ax.set_title(
        "Calibration Gap Confidence Interval Width Variation Across Seeds",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Maximum CI Width - Minimum CI Width"
    )

    ax.set_ylabel("Intersectional Population")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_calibration_ci_width_range.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def main():
    print("=" * 70)
    print(
        "INTERSECTIONAL CALIBRATION BOOTSTRAP SEED STABILITY VISUALIZATION"
    )
    print("=" * 70)

    data = load_data()

    plot_ci_width_across_populations(data)
    plot_endpoint_variability(data)
    plot_ci_width_range(data)

    print("\nAll three visualizations generated successfully.")


if __name__ == "__main__":
    main()
