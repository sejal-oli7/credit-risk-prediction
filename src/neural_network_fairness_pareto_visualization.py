
"""Visualize 2D projections of demographic fairness Pareto results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_fairness_pareto_frontier.csv"
)

FIGURE_DIR = Path("reports/figures")

GROUP_TYPES = ["Gender", "Age"]

SELECTED_THRESHOLD = 0.654183


def load_data():
    """Load and validate Pareto frontier results."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Group_Type",
        "Threshold",
        "F1_Score",
        "Recall",
        "Demographic_Parity_Difference",
        "Is_Pareto_Optimal",
        "Selected_Threshold",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Missing values found.")

    for group_type in GROUP_TYPES:
        group = df[df["Group_Type"] == group_type]

        if len(group) != 7:
            raise ValueError(
                f"Expected 7 records for {group_type}, "
                f"found {len(group)}."
            )

    return df


def create_group_plot(df, group_type):
    """Create a 2D fairness-performance projection."""

    group = (
        df[df["Group_Type"] == group_type]
        .sort_values("Threshold")
        .copy()
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    regular = group[
        ~group["Selected_Threshold"]
    ]

    selected = group[
        group["Selected_Threshold"]
    ]

    # Plot non-selected thresholds.
    ax.scatter(
        regular["Demographic_Parity_Difference"],
        regular["F1_Score"],
        s=100,
        marker="o",
        label="Other thresholds",
        zorder=3,
    )

    # Highlight the selected operating threshold.
    ax.scatter(
        selected["Demographic_Parity_Difference"],
        selected["F1_Score"],
        s=180,
        marker="*",
        label="Selected threshold (0.654183)",
        zorder=4,
    )

    # Annotate each point with threshold and recall.
    for _, row in group.iterrows():
        label = (
            f"T={row['Threshold']:.3f}\n"
            f"Recall={row['Recall']:.3f}"
        )

        ax.annotate(
            label,
            (
                row["Demographic_Parity_Difference"],
                row["F1_Score"],
            ),
            xytext=(7, 8),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_title(
        f"{group_type}: Fairness–Performance Pareto Projection"
    )

    ax.set_xlabel(
        "Demographic Parity Difference (lower is better)"
    )

    ax.set_ylabel(
        "F1-score (higher is better)"
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    ax.legend()
    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / f"neural_network_{group_type.lower()}_fairness_pareto.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    print("=" * 80)
    print("FAIRNESS-PERFORMANCE PARETO VISUALIZATION")
    print("=" * 80)

    df = load_data()

    print(f"Input records: {len(df)}")
    print("Input validation passed.")

    for group_type in GROUP_TYPES:
        create_group_plot(df, group_type)

    print("\nVisualization completed.")
    print("Independent test set: Not used")


if __name__ == "__main__":
    main()
