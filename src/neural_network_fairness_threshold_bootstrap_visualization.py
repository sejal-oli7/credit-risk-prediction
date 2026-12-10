
"""
Visualize threshold-wise neural network fairness bootstrap confidence intervals.

Input:
    reports/neural_network_fairness_threshold_bootstrap_ci.csv

Outputs:
    reports/figures/neural_network_gender_threshold_fairness_bootstrap_ci.png
    reports/figures/neural_network_age_threshold_fairness_bootstrap_ci.png

The analysis uses validation data only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "reports/neural_network_fairness_threshold_bootstrap_ci.csv"
)

OUTPUT_DIRECTORY = Path("reports/figures")

EXPECTED_GROUPS = ["Gender", "Age"]

METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]

METRIC_LABELS = {
    "Demographic_Parity_Difference": "Demographic Parity Difference",
    "Equal_Opportunity_Difference": "Equal Opportunity Difference",
    "False_Positive_Rate_Difference": "False Positive Rate Difference",
    "Equalized_Odds_Difference": "Equalized Odds Difference",
}

GROUP_LABELS = {
    "Gender": "Gender",
    "Age": "Age",
}

EXPECTED_THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.654183,
    0.70,
    0.80,
]


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    """Load and validate bootstrap confidence interval results."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Group_Type",
        "Threshold",
        "Metric",
        "Point_Estimate",
        "Confidence_Level",
        "CI_Lower",
        "CI_Upper",
        "Bootstrap_Iterations",
        "Valid_Bootstrap_Samples",
        "Random_State",
    ]

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if data[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected in required columns."
        )

    if len(data) != 56:
        raise ValueError(
            f"Expected 56 records, found {len(data)}."
        )

    if set(data["Group_Type"]) != set(EXPECTED_GROUPS):
        raise ValueError("Unexpected demographic group types.")

    if set(data["Metric"]) != set(METRICS):
        raise ValueError("Unexpected fairness metrics.")

    actual_thresholds = sorted(data["Threshold"].unique())

    if not np.allclose(
        actual_thresholds,
        EXPECTED_THRESHOLDS,
        atol=1e-6,
    ):
        raise ValueError("Unexpected classification thresholds.")

    if not (data["CI_Lower"] <= data["Point_Estimate"]).all():
        raise ValueError("Some lower confidence bounds exceed estimates.")

    if not (data["Point_Estimate"] <= data["CI_Upper"]).all():
        raise ValueError("Some estimates exceed upper confidence bounds.")

    if not (data["Valid_Bootstrap_Samples"] == 1000).all():
        raise ValueError("Some bootstrap analyses have invalid sample counts.")

    if not (data["Confidence_Level"] == 0.95).all():
        raise ValueError("Unexpected confidence level.")

    print("=" * 75)
    print("THRESHOLD-WISE FAIRNESS BOOTSTRAP VISUALIZATION")
    print("=" * 75)

    print(f"Records loaded: {len(data):,}")
    print(f"Demographic analyses: {data['Group_Type'].nunique()}")
    print(f"Fairness metrics: {data['Metric'].nunique()}")
    print(f"Classification thresholds: {len(actual_thresholds)}")
    print("Bootstrap iterations: 1,000")
    print("Confidence level: 95%")
    print("Data source: Validation predictions only")

    return data


# ============================================================
# VISUALIZATION
# ============================================================

def create_group_visualization(data, group_type):
    """Create four-panel fairness confidence interval visualization."""

    group_data = data[
        data["Group_Type"] == group_type
    ].copy()

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(15, 10),
    )

    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):

        metric_data = group_data[
            group_data["Metric"] == metric
        ].sort_values("Threshold")

        thresholds = metric_data["Threshold"].to_numpy()

        estimates = metric_data["Point_Estimate"].to_numpy()

        lower_bounds = metric_data["CI_Lower"].to_numpy()

        upper_bounds = metric_data["CI_Upper"].to_numpy()

        lower_errors = estimates - lower_bounds
        upper_errors = upper_bounds - estimates

        ax.errorbar(
            thresholds,
            estimates,
            yerr=np.vstack([
                lower_errors,
                upper_errors,
            ]),
            fmt="o-",
            capsize=5,
            linewidth=1.8,
            markersize=6,
            elinewidth=1.5,
        )

        ax.axvline(
            x=0.654183,
            linestyle="--",
            linewidth=1.2,
            label="Selected threshold (0.654183)",
        )

        ax.set_title(
            METRIC_LABELS[metric],
            fontsize=11,
            fontweight="bold",
        )

        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Fairness Gap")

        ax.set_xticks(thresholds)
        ax.set_xticklabels(
            [f"{value:.2f}" if value != 0.654183 else "0.654183"
             for value in thresholds],
            rotation=25,
        )

        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

        ax.legend(fontsize=8)

    fig.suptitle(
        f"Neural Network {GROUP_LABELS[group_type]} "
        "Fairness Across Classification Thresholds\n"
        "Point Estimates with 95% Bootstrap Confidence Intervals",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIRECTORY
        / f"neural_network_{group_type.lower()}_threshold_fairness_bootstrap_ci.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nSaved: {output_file}")


# ============================================================
# MAIN
# ============================================================

def main():

    data = load_data()

    for group_type in EXPECTED_GROUPS:

        print(f"\nGenerating {group_type} fairness visualization...")

        create_group_visualization(
            data=data,
            group_type=group_type,
        )

    print("\n" + "=" * 75)
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
