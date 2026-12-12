
"""Visualize intersectional neural-network calibration subgroup rankings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RANKING_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking.csv"
)

COMPARISON_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_comparison.csv"
)

FIGURES_DIR = Path("reports/figures")

COMPOSITE_FIGURE_PATH = (
    FIGURES_DIR
    / "neural_network_intersectional_calibration_composite_ranking.png"
)

METRIC_RANKING_FIGURE_PATH = (
    FIGURES_DIR
    / "neural_network_intersectional_calibration_metric_rankings.png"
)

OVERALL_COMPARISON_FIGURE_PATH = (
    FIGURES_DIR
    / "neural_network_intersectional_calibration_overall_comparison.png"
)


def load_ranking_data():
    """Load and validate ranking and comparison reports."""

    if not RANKING_PATH.exists():
        raise FileNotFoundError(
            f"Ranking report not found: {RANKING_PATH}"
        )

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            f"Comparison report not found: {COMPARISON_PATH}"
        )

    ranking = pd.read_csv(RANKING_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)

    required_ranking_columns = [
        "Intersectional_Group",
        "Overall_Subgroup_Rank",
        "Composite_Rank",
        "Mean_Rank",
        "Brier_Rank",
        "ECE_Rank",
        "MCE_Rank",
        "Calibration_Gap_Rank",
        "Brier_Score",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Absolute_Calibration_Gap",
        "Applicant_Count",
    ]

    required_comparison_columns = [
        "Intersectional_Group",
        "Brier_Score",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Absolute_Calibration_Gap",
        "Overall_Brier_Score",
        "Overall_Expected_Calibration_Error",
        "Overall_Maximum_Calibration_Error",
        "Overall_Absolute_Calibration_Gap",
    ]

    missing_ranking = [
        column
        for column in required_ranking_columns
        if column not in ranking.columns
    ]

    missing_comparison = [
        column
        for column in required_comparison_columns
        if column not in comparison.columns
    ]

    if missing_ranking:
        raise ValueError(
            f"Missing ranking columns: {missing_ranking}"
        )

    if missing_comparison:
        raise ValueError(
            f"Missing comparison columns: {missing_comparison}"
        )

    if len(ranking) != 11:
        raise ValueError(
            f"Expected 11 subgroups, found {len(ranking)}."
        )

    if len(comparison) != 11:
        raise ValueError(
            f"Expected 11 comparison records, found {len(comparison)}."
        )

    if ranking["Intersectional_Group"].duplicated().any():
        raise ValueError(
            "Duplicate groups in ranking report."
        )

    if comparison["Intersectional_Group"].duplicated().any():
        raise ValueError(
            "Duplicate groups in comparison report."
        )

    ranking = ranking.sort_values(
        "Overall_Subgroup_Rank"
    ).reset_index(drop=True)

    comparison = comparison.sort_values(
        "Intersectional_Group"
    ).reset_index(drop=True)

    return ranking, comparison


def create_composite_ranking_plot(ranking):
    """Plot composite calibration subgroup ranking."""

    data = ranking.sort_values(
        "Composite_Rank",
        ascending=True,
    ).copy()

    labels = data["Intersectional_Group"].tolist()
    ranks = data["Mean_Rank"].to_numpy()
    applicant_counts = data["Applicant_Count"].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.barh(
        labels,
        ranks,
        height=0.68,
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Mean of Four Metric Ranks",
        fontsize=11,
    )

    ax.set_ylabel(
        "Gender × Age Subgroup",
        fontsize=11,
    )

    ax.set_title(
        "Intersectional Calibration Composite Ranking",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )

    ax.set_xlim(
        0,
        max(ranks) + 2,
    )

    for bar, rank, count in zip(
        bars,
        ranks,
        applicant_counts,
    ):
        ax.text(
            rank + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"Mean rank: {rank:.2f} | n={count:,}",
            va="center",
            fontsize=9,
        )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.35,
    )

    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.015,
        "Lower mean rank indicates better relative performance. "
        "Descriptive composite, not a definitive fairness score.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 1]
    )

    fig.savefig(
        COMPOSITE_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {COMPOSITE_FIGURE_PATH}"
    )


def create_metric_rankings_plot(ranking):
    """Compare subgroup ranks across four calibration metrics."""

    data = ranking.sort_values(
        "Overall_Subgroup_Rank"
    ).copy()

    metric_columns = [
        "Brier_Rank",
        "ECE_Rank",
        "MCE_Rank",
        "Calibration_Gap_Rank",
    ]

    metric_labels = [
        "Brier Score",
        "Expected Calibration Error",
        "Maximum Calibration Error",
        "Absolute Calibration Gap",
    ]

    matrix = data[metric_columns].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 8))

    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_xticks(
        np.arange(len(metric_labels))
    )

    ax.set_xticklabels(
        metric_labels,
        rotation=20,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(data))
    )

    ax.set_yticklabels(
        data["Intersectional_Group"]
    )

    ax.set_title(
        "Metric-wise Intersectional Calibration Rankings",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )

    ax.set_xlabel("Calibration Metric")
    ax.set_ylabel("Gender × Age Subgroup")

    colorbar = fig.colorbar(
        image,
        ax=ax,
    )

    colorbar.set_label(
        "Metric Rank (1 = Best)"
    )

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:.1f}",
                ha="center",
                va="center",
                fontsize=9,
            )

    fig.text(
        0.5,
        0.015,
        "Lower rank is better. MCE rankings may be sensitive "
        "to sparse calibration bins.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 1]
    )

    fig.savefig(
        METRIC_RANKING_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {METRIC_RANKING_FIGURE_PATH}"
    )


def create_overall_comparison_plot(comparison):
    """Compare subgroup metrics against overall population."""

    metrics = [
        (
            "Brier_Score",
            "Overall_Brier_Score",
            "Brier Score",
        ),
        (
            "Expected_Calibration_Error",
            "Overall_Expected_Calibration_Error",
            "Expected Calibration Error",
        ),
        (
            "Maximum_Calibration_Error",
            "Overall_Maximum_Calibration_Error",
            "Maximum Calibration Error",
        ),
        (
            "Absolute_Calibration_Gap",
            "Overall_Absolute_Calibration_Gap",
            "Absolute Calibration Gap",
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10),
    )

    axes = axes.flatten()

    for ax, (metric, overall_column, label) in zip(
        axes,
        metrics,
    ):
        data = comparison.sort_values(
            metric,
            ascending=True,
        )

        groups = data["Intersectional_Group"].tolist()
        values = data[metric].to_numpy()

        overall_value = float(
            data[overall_column].iloc[0]
        )

        ax.barh(
            groups,
            values,
        )

        ax.axvline(
            overall_value,
            linestyle="--",
            linewidth=1.5,
            label=f"Overall: {overall_value:.4f}",
        )

        ax.set_title(
            label,
            fontsize=11,
            fontweight="bold",
        )

        ax.set_xlabel("Metric Value")

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.3,
        )

        ax.set_axisbelow(True)

        ax.legend(
            fontsize=8,
        )

    fig.suptitle(
        "Intersectional Subgroup vs Overall Calibration",
        fontsize=16,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Dashed line represents the overall validation population. "
        "Lower metric values indicate better results.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 0.95]
    )

    fig.savefig(
        OVERALL_COMPARISON_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {OVERALL_COMPARISON_FIGURE_PATH}"
    )


def main():
    """Generate all calibration ranking visualizations."""

    print("=" * 75)
    print(
        "INTERSECTIONAL CALIBRATION RANKING VISUALIZATION"
    )
    print("=" * 75)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking, comparison = load_ranking_data()

    print(
        f"\nRanking records loaded: {len(ranking)}"
    )

    print(
        f"Comparison records loaded: {len(comparison)}"
    )

    create_composite_ranking_plot(ranking)

    create_metric_rankings_plot(ranking)

    create_overall_comparison_plot(comparison)

    print("\nVisualization generation completed.")

    print("\nGenerated figures:")
    print(COMPOSITE_FIGURE_PATH)
    print(METRIC_RANKING_FIGURE_PATH)
    print(OVERALL_COMPARISON_FIGURE_PATH)


if __name__ == "__main__":
    main()
