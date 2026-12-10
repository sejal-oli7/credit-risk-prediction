
"""
Visualize neural network fairness bootstrap confidence intervals.

Creates separate 95% confidence interval plots for gender and age
fairness metrics using validation-set bootstrap results.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

INPUT_PATH = Path(
    "reports/neural_network_fairness_bootstrap_ci.csv"
)

OUTPUT_DIR = Path("reports/figures")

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

GROUP_TYPES = ["Gender", "Age"]


# ---------------------------------------------------------------------
# Load and validate bootstrap results
# ---------------------------------------------------------------------

def load_results() -> pd.DataFrame:
    """Load and validate bootstrap confidence interval results."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Bootstrap results not found: {INPUT_PATH}"
        )

    data = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Group_Type",
        "Metric",
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "Confidence_Level",
    }

    missing = required_columns.difference(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Bootstrap results are empty.")

    if data.duplicated(["Group_Type", "Metric"]).any():
        raise ValueError("Duplicate group-metric records found.")

    numeric_columns = [
        "Point_Estimate",
        "CI_Lower",
        "CI_Upper",
        "Confidence_Level",
    ]

    if data[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing values found in numerical columns."
        )

    if not (
        (data["CI_Lower"] <= data["Point_Estimate"])
        & (data["Point_Estimate"] <= data["CI_Upper"])
    ).all():
        raise ValueError(
            "Invalid confidence interval boundaries."
        )

    if not data["Confidence_Level"].eq(0.95).all():
        raise ValueError(
            "Expected 95% confidence intervals."
        )

    for group_type in GROUP_TYPES:
        group_data = data[
            data["Group_Type"] == group_type
        ]

        if len(group_data) != 4:
            raise ValueError(
                f"Expected four metrics for {group_type}."
            )

        if set(group_data["Metric"]) != set(METRIC_LABELS):
            raise ValueError(
                f"Unexpected fairness metrics for {group_type}."
            )

    print(f"Loaded {len(data)} bootstrap records.")
    print("All confidence interval checks passed.")

    return data


# ---------------------------------------------------------------------
# Create confidence interval visualization
# ---------------------------------------------------------------------

def create_group_plot(
    data: pd.DataFrame,
    group_type: str,
) -> None:
    """Create a horizontal confidence interval plot."""

    group_data = (
        data[data["Group_Type"] == group_type]
        .copy()
        .set_index("Metric")
        .loc[list(METRIC_LABELS)]
        .reset_index()
    )

    labels = [
        METRIC_LABELS[metric]
        for metric in group_data["Metric"]
    ]

    estimates = group_data["Point_Estimate"].to_numpy()

    lower_errors = (
        estimates - group_data["CI_Lower"].to_numpy()
    )

    upper_errors = (
        group_data["CI_Upper"].to_numpy() - estimates
    )

    positions = list(range(len(group_data)))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        estimates,
        positions,
        xerr=[lower_errors, upper_errors],
        fmt="o",
        capsize=5,
        markersize=7,
        elinewidth=2,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Fairness Metric Difference")
    ax.set_ylabel("Fairness Metric")

    ax.set_title(
        f"Neural Network {group_type} Fairness\n"
        "95% Bootstrap Confidence Intervals"
    )

    ax.axvline(
        x=0,
        linestyle="--",
        linewidth=1,
        label="Zero Difference",
    )

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.6,
    )

    ax.legend()
    ax.invert_yaxis()

    fig.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"neural_network_{group_type.lower()}_fairness_bootstrap_ci.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP VISUALIZATION")
    print("=" * 75)

    data = load_results()

    for group_type in GROUP_TYPES:
        print(f"\nGenerating {group_type} visualization...")
        create_group_plot(data, group_type)

    print("\n" + "=" * 75)
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
