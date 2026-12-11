
"""
Visualize Pareto frontier robustness across objective combinations.

Input:
    reports/neural_network_fairness_pareto_robustness.csv
    reports/neural_network_fairness_pareto_robustness_summary.csv

Output:
    reports/figures/neural_network_fairness_pareto_robustness_frequency.png
    reports/figures/neural_network_fairness_pareto_robustness_objective_sensitivity.png

All analyses use validation data only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DETAIL_PATH = Path(
    "reports/neural_network_fairness_pareto_robustness.csv"
)

SUMMARY_PATH = Path(
    "reports/neural_network_fairness_pareto_robustness_summary.csv"
)

OUTPUT_DIR = Path("reports/figures")

SELECTED_THRESHOLD = 0.654183

FREQUENCY_OUTPUT = OUTPUT_DIR / (
    "neural_network_fairness_pareto_robustness_frequency.png"
)

SENSITIVITY_OUTPUT = OUTPUT_DIR / (
    "neural_network_fairness_pareto_robustness_objective_sensitivity.png"
)


def validate_inputs(detail, summary):
    """Validate required columns and input data."""

    detail_columns = {
        "Group_Type",
        "Threshold",
        "Frontier_Frequency",
        "Frontier_Frequency_Rate",
        "Is_Selected_Threshold",
    }

    summary_columns = {
        "Group_Type",
        "Objective_Count",
        "Pareto_Optimal_Count",
    }

    if not detail_columns.issubset(detail.columns):
        raise ValueError("Missing required columns in detail report.")

    if not summary_columns.issubset(summary.columns):
        raise ValueError("Missing required columns in summary report.")

    if detail.isna().any().any():
        raise ValueError("Detail report contains missing values.")

    if summary.isna().any().any():
        raise ValueError("Summary report contains missing values.")

    if not set(detail["Group_Type"]).issubset({"Gender", "Age"}):
        raise ValueError("Unexpected demographic group in detail report.")

    if not set(summary["Group_Type"]).issubset({"Gender", "Age"}):
        raise ValueError("Unexpected demographic group in summary report.")

    print("Input validation passed.")


def plot_threshold_frequency(detail):
    """Compare threshold Pareto frequencies across demographic groups."""

    frequency = (
        detail[
            [
                "Group_Type",
                "Threshold",
                "Frontier_Frequency",
                "Frontier_Frequency_Rate",
            ]
        ]
        .drop_duplicates()
        .sort_values(["Group_Type", "Threshold"])
    )

    if frequency.duplicated(["Group_Type", "Threshold"]).any():
        raise ValueError("Duplicate group-threshold frequency records.")

    pivot = frequency.pivot(
        index="Threshold",
        columns="Group_Type",
        values="Frontier_Frequency",
    )

    pivot = pivot.sort_index()

    thresholds = pivot.index.to_numpy()
    x = np.arange(len(thresholds))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 7))

    for index, group in enumerate(["Gender", "Age"]):
        if group not in pivot.columns:
            continue

        positions = x + (index - 0.5) * width

        bars = ax.bar(
            positions,
            pivot[group].to_numpy(),
            width=width,
            label=group,
            edgecolor="black",
            linewidth=0.7,
        )

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.35,
                f"{int(bar.get_height())}/31",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    selected_index = int(
        np.argmin(np.abs(thresholds - SELECTED_THRESHOLD))
    )

    if not np.isclose(
        thresholds[selected_index],
        SELECTED_THRESHOLD,
        atol=1e-6,
    ):
        raise ValueError("Selected threshold not found.")

    ax.axvline(
        x=selected_index,
        linestyle="--",
        linewidth=1.5,
        label=f"Selected threshold ({SELECTED_THRESHOLD:.6f})",
    )

    ax.set_title(
        "Pareto Frontier Frequency Across Decision Thresholds",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Pareto Frontier Frequency (out of 31)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{value:.4f}" for value in thresholds])

    ax.set_ylim(0, 34)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        FREQUENCY_OUTPUT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {FREQUENCY_OUTPUT}")


def plot_objective_sensitivity(summary):
    """Show frontier size as the number of objectives increases."""

    grouped = (
        summary.groupby(
            ["Objective_Count", "Group_Type"]
        )["Pareto_Optimal_Count"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )

    pivot = grouped.pivot(
        index="Objective_Count",
        columns="Group_Type",
        values="mean",
    ).sort_index()

    counts = pivot.index.to_numpy()
    x = np.arange(len(counts))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 7))

    for index, group in enumerate(["Gender", "Age"]):
        if group not in pivot.columns:
            continue

        positions = x + (index - 0.5) * width
        values = pivot[group].to_numpy()

        bars = ax.bar(
            positions,
            values,
            width=width,
            label=group,
            edgecolor="black",
            linewidth=0.7,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(
        "Pareto Frontier Sensitivity to Objective Count",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Number of Objectives")
    ax.set_ylabel("Average Pareto-Optimal Threshold Count")
    ax.set_xticks(x)
    ax.set_xticklabels(counts)

    ax.set_ylim(0, 8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        SENSITIVITY_OUTPUT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {SENSITIVITY_OUTPUT}")

    print("\nObjective sensitivity summary:")
    print(
        grouped.to_string(index=False)
    )


def main():
    print("=" * 85)
    print("PARETO FRONTIER ROBUSTNESS VISUALIZATION")
    print("=" * 85)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detail = pd.read_csv(DETAIL_PATH)
    summary = pd.read_csv(SUMMARY_PATH)

    validate_inputs(detail, summary)

    print("\nGenerating threshold frequency visualization...")
    plot_threshold_frequency(detail)

    print("\nGenerating objective sensitivity visualization...")
    plot_objective_sensitivity(summary)

    print("\n" + "=" * 85)
    print("VISUALIZATION COMPLETED")
    print("=" * 85)

    print("\nIndependent test set: Not used.")


if __name__ == "__main__":
    main()
