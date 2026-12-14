"""Visualize pairwise intersectional subgroup ranking margin distributions.

Uses bootstrap-based composite ranks generated from validation data only.
The independent test set is never accessed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

INPUT_PATH = Path(
    "reports/neural_network_intersectional_calibration_pairwise_margin.csv"
)

OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------

TOP_N = 15

plt.rcParams.update(
    {
        "figure.figsize": (12, 7),
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 120,
    }
)


# ---------------------------------------------------------------------
# LOAD AND VALIDATE DATA
# ---------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """Load and validate pairwise ranking margin results."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    data = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Group_A",
        "Group_B",
        "Mean_Margin_A_minus_B",
        "Median_Margin_A_minus_B",
        "Standard_Deviation",
        "Minimum_Margin",
        "Maximum_Margin",
        "Q25_Margin",
        "Q75_Margin",
        "Positive_Margin_Probability",
        "Negative_Margin_Probability",
        "Tie_Probability",
        "Mean_Absolute_Margin",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if data[list(required_columns)].isna().any().any():
        raise ValueError(
            "Missing values detected in required columns."
        )

    if len(data) != 55:
        raise ValueError(
            f"Expected 55 subgroup pairs, found {len(data)}."
        )

    if data.duplicated(["Group_A", "Group_B"]).any():
        raise ValueError("Duplicate subgroup pairs detected.")

    return data


# ---------------------------------------------------------------------
# VISUALIZATION 1: MEAN PAIRWISE MARGIN
# ---------------------------------------------------------------------

def plot_mean_margin(data: pd.DataFrame) -> None:
    """Visualize average pairwise ranking margins."""

    plot_data = data.sort_values(
        "Mean_Margin_A_minus_B",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(13, 10))

    labels = (
        plot_data["Group_A"]
        + " vs "
        + plot_data["Group_B"]
    )

    ax.barh(
        labels,
        plot_data["Mean_Margin_A_minus_B"],
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        "Mean Pairwise Intersectional Ranking Margins"
    )
    ax.set_xlabel(
        "Mean Rank Margin (Rank B - Rank A)"
    )
    ax.set_ylabel("Intersectional Subgroup Pair")

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.5,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "pairwise_ranking_margin_mean.png",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------
# VISUALIZATION 2: MARGIN DISTRIBUTION
# ---------------------------------------------------------------------

def plot_margin_distribution(data: pd.DataFrame) -> None:
    """Visualize mean and interquartile ranking margins."""

    plot_data = data.sort_values(
        "Mean_Margin_A_minus_B",
        ascending=True,
    )

    labels = (
        plot_data["Group_A"]
        + " vs "
        + plot_data["Group_B"]
    )

    y_positions = np.arange(len(plot_data))

    fig, ax = plt.subplots(figsize=(13, 12))

    ax.hlines(
        y_positions,
        plot_data["Q25_Margin"],
        plot_data["Q75_Margin"],
        linewidth=2,
    )

    ax.scatter(
        plot_data["Mean_Margin_A_minus_B"],
        y_positions,
        marker="o",
        s=35,
        label="Mean margin",
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
        label="Equal ranking",
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)

    ax.set_title(
        "Pairwise Ranking Margin Distribution (IQR)"
    )
    ax.set_xlabel(
        "Rank Margin (Rank B - Rank A)"
    )
    ax.set_ylabel("Intersectional Subgroup Pair")

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.5,
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "pairwise_ranking_margin_distribution.png",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------
# VISUALIZATION 3: PAIRWISE OUTCOME PROBABILITIES
# ---------------------------------------------------------------------

def plot_outcome_probabilities(data: pd.DataFrame) -> None:
    """Compare pairwise ranking outcome probabilities."""

    plot_data = data.sort_values(
        "Positive_Margin_Probability",
        ascending=True,
    )

    labels = (
        plot_data["Group_A"]
        + " vs "
        + plot_data["Group_B"]
    )

    y_positions = np.arange(len(plot_data))

    fig, ax = plt.subplots(figsize=(13, 12))

    ax.barh(
        y_positions,
        plot_data["Positive_Margin_Probability"],
        label="Group A ranks better",
    )

    ax.barh(
        y_positions,
        plot_data["Tie_Probability"],
        left=plot_data["Positive_Margin_Probability"],
        label="Tie",
    )

    ax.barh(
        y_positions,
        plot_data["Negative_Margin_Probability"],
        left=(
            plot_data["Positive_Margin_Probability"]
            + plot_data["Tie_Probability"]
        ),
        label="Group B ranks better",
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)

    ax.set_xlim(0, 1)

    ax.set_title(
        "Pairwise Intersectional Ranking Outcome Probabilities"
    )
    ax.set_xlabel("Bootstrap Probability")
    ax.set_ylabel("Intersectional Subgroup Pair")

    ax.legend(loc="lower right")

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.5,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "pairwise_ranking_margin_outcome_probabilities.png",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------
# VISUALIZATION 4: TOP PAIRS BY ABSOLUTE MARGIN
# ---------------------------------------------------------------------

def plot_largest_margin_pairs(data: pd.DataFrame) -> None:
    """Visualize pairs with the largest mean absolute margins."""

    plot_data = data.nlargest(
        TOP_N,
        "Mean_Absolute_Margin",
    ).sort_values(
        "Mean_Absolute_Margin",
        ascending=True,
    )

    labels = (
        plot_data["Group_A"]
        + " vs "
        + plot_data["Group_B"]
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(
        labels,
        plot_data["Mean_Absolute_Margin"],
    )

    ax.set_title(
        f"Top {TOP_N} Pairs by Mean Absolute Ranking Margin"
    )

    ax.set_xlabel("Mean Absolute Rank Margin")
    ax.set_ylabel("Intersectional Subgroup Pair")

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.5,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "pairwise_ranking_margin_largest_differences.png",
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    """Run all pairwise ranking margin visualizations."""

    data = load_data()

    print("=" * 70)
    print("PAIRWISE INTERSECTIONAL RANKING MARGIN VISUALIZATION")
    print("=" * 70)

    print(f"Input shape: {data.shape}")
    print(f"Number of subgroup pairs: {len(data)}")

    plot_mean_margin(data)
    print("[PASS] Mean margin visualization")

    plot_margin_distribution(data)
    print("[PASS] Margin distribution visualization")

    plot_outcome_probabilities(data)
    print("[PASS] Outcome probability visualization")

    plot_largest_margin_pairs(data)
    print("[PASS] Largest margin pairs visualization")

    print("\nGenerated figures:")

    for path in sorted(
        OUTPUT_DIR.glob("pairwise_ranking_margin_*.png")
    ):
        print(f" - {path}")

    print("\nAll visualizations completed successfully.")


if __name__ == "__main__":
    main()