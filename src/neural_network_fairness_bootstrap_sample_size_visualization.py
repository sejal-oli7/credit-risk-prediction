
"""
Visualizes neural network fairness bootstrap sample-size analysis.

Generates separate gender and age figures containing four fairness
metrics with 95% percentile confidence intervals.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "reports"
    / "neural_network_fairness_bootstrap_sample_size.csv"
)

FIGURES_DIR = ROOT / "reports" / "figures"

METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]

METRIC_LABELS = {
    "Demographic_Parity_Difference": (
        "Demographic Parity Difference"
    ),
    "Equal_Opportunity_Difference": (
        "Equal Opportunity Difference"
    ),
    "False_Positive_Rate_Difference": (
        "False Positive Rate Difference"
    ),
    "Equalized_Odds_Difference": (
        "Equalized Odds Difference"
    ),
}

GROUPS = ["Gender", "Age"]

SAMPLE_LABELS = ["25%", "50%", "75%", "100%"]


def load_results():
    """Load and validate bootstrap sample-size results."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    data = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Group_Type",
        "Sample_Fraction",
        "Metric",
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "CI_Width",
        "Bootstrap_Iterations",
        "Valid_Bootstrap_Samples",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if len(data) != 32:
        raise ValueError(
            f"Expected 32 records, found {len(data)}."
        )

    if not (
        data["Valid_Bootstrap_Samples"]
        == data["Bootstrap_Iterations"]
    ).all():
        raise ValueError(
            "Invalid bootstrap sample counts detected."
        )

    return data


def create_group_visualization(data, group_type):
    """Create a four-panel confidence interval figure."""

    group_data = data[
        data["Group_Type"] == group_type
    ].copy()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
    )

    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):

        metric_data = group_data[
            group_data["Metric"] == metric
        ].sort_values("Sample_Fraction")

        x = metric_data["Sample_Fraction"].to_numpy()

        lower = metric_data["CI_Lower"].to_numpy()
        upper = metric_data["CI_Upper"].to_numpy()

        point = metric_data["Point_Estimate"].iloc[0]

        midpoint = (lower + upper) / 2

        y_error = np.vstack([
            midpoint - lower,
            upper - midpoint,
        ])

        ax.errorbar(
            x,
            midpoint,
            yerr=y_error,
            fmt="o-",
            capsize=6,
            linewidth=2,
            markersize=7,
            label="95% Bootstrap CI",
        )

        ax.axhline(
            point,
            linestyle="--",
            linewidth=1.5,
            label=f"Original estimate: {point:.4f}",
        )

        ax.set_title(
            METRIC_LABELS[metric],
            fontsize=11,
            fontweight="bold",
        )

        ax.set_xlabel("Bootstrap Sample Fraction")
        ax.set_ylabel("Fairness Difference")

        ax.set_xticks(
            [0.25, 0.50, 0.75, 1.00],
            SAMPLE_LABELS,
        )

        ax.grid(
            True,
            linestyle=":",
            alpha=0.6,
        )

        ax.legend(fontsize=8)

    fig.suptitle(
        f"{group_type} Fairness: Bootstrap Sample-Size Analysis",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIR
        / f"neural_network_{group_type.lower()}_bootstrap_sample_size.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main():

    print("=" * 75)
    print("FAIRNESS BOOTSTRAP SAMPLE-SIZE VISUALIZATION")
    print("=" * 75)

    data = load_results()

    print(f"Loaded records: {len(data)}")

    for group_type in GROUPS:

        create_group_visualization(
            data,
            group_type,
        )

    print("\nVisualization completed successfully.")


if __name__ == "__main__":
    main()
