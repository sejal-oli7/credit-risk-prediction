
"""Visualize cross-metric intersectional calibration ranking agreement."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPORTS_DIR = Path("reports")
FIGURES_DIR = Path("reports/figures")

AGREEMENT_PATH = REPORTS_DIR / (
    "neural_network_intersectional_calibration_cross_metric_agreement.csv"
)

DISPLACEMENT_PATH = REPORTS_DIR / (
    "neural_network_intersectional_calibration_cross_metric_displacement.csv"
)

VARIABILITY_PATH = REPORTS_DIR / (
    "neural_network_intersectional_calibration_cross_metric_variability.csv"
)

AGREEMENT_HEATMAP_PATH = FIGURES_DIR / (
    "cross_metric_ranking_agreement_heatmap.png"
)

DISPLACEMENT_PATH_FIGURE = FIGURES_DIR / (
    "cross_metric_pairwise_rank_displacement.png"
)

VARIABILITY_FIGURE_PATH = FIGURES_DIR / (
    "cross_metric_subgroup_ranking_variability.png"
)

CORRELATION_FIGURE_PATH = FIGURES_DIR / (
    "cross_metric_pairwise_correlation.png"
)


def load_and_validate_reports():
    """Load and validate cross-metric ranking reports."""

    required_agreement_columns = {
        "Metric_A",
        "Metric_B",
        "Spearman_Correlation",
        "Kendall_Tau_B",
        "Mean_Absolute_Rank_Difference",
        "Maximum_Absolute_Rank_Difference",
    }

    required_displacement_columns = {
        "Intersectional_Group",
        "Applicant_Count",
        "Mean_Metric_Rank",
        "Median_Metric_Rank",
        "Rank_Standard_Deviation",
        "Minimum_Metric_Rank",
        "Maximum_Metric_Rank",
        "Rank_Range",
        "Best_Metric",
        "Worst_Metric",
    }

    required_variability_columns = {
        "Metric_Pair_Count",
        "Mean_Spearman_Correlation",
        "Mean_Kendall_Tau_B",
        "Mean_Absolute_Rank_Difference",
        "Maximum_Observed_Rank_Difference",
        "Perfect_Rank_Agreement_Pairs",
    }

    agreement = pd.read_csv(AGREEMENT_PATH)
    displacement = pd.read_csv(DISPLACEMENT_PATH)
    variability = pd.read_csv(VARIABILITY_PATH)

    if not required_agreement_columns.issubset(agreement.columns):
        raise ValueError("Agreement report is missing required columns.")

    if not required_displacement_columns.issubset(displacement.columns):
        raise ValueError("Displacement report is missing required columns.")

    if not required_variability_columns.issubset(variability.columns):
        raise ValueError("Variability report is missing required columns.")

    if len(agreement) != 6:
        raise ValueError("Expected exactly 6 pairwise metric comparisons.")

    if len(displacement) != 11:
        raise ValueError("Expected exactly 11 subgroup records.")

    if len(variability) != 1:
        raise ValueError("Expected exactly 1 overall summary record.")

    if displacement["Intersectional_Group"].duplicated().any():
        raise ValueError("Duplicate intersectional groups detected.")

    if not np.isfinite(
        agreement["Spearman_Correlation"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite Spearman correlation detected.")

    return agreement, displacement, variability


def get_metric_label(row):
    """Create a readable label for a metric pair."""

    return f"{row['Metric_A']} vs {row['Metric_B']}"


def create_correlation_matrix(agreement):
    """Build a symmetric Spearman correlation matrix."""

    metrics = [
        "Brier_Score",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Absolute_Calibration_Gap",
    ]

    matrix = pd.DataFrame(
        np.eye(len(metrics)),
        index=metrics,
        columns=metrics,
    )

    for _, row in agreement.iterrows():
        metric_a = row["Metric_A"]
        metric_b = row["Metric_B"]
        correlation = row["Spearman_Correlation"]

        if metric_a not in metrics or metric_b not in metrics:
            raise ValueError("Unexpected metric found in agreement report.")

        matrix.loc[metric_a, metric_b] = correlation
        matrix.loc[metric_b, metric_a] = correlation

    if matrix.isna().any().any():
        raise ValueError("Correlation matrix contains missing values.")

    return matrix


def plot_agreement_heatmap(correlation_matrix):
    """Visualize Spearman correlation between calibration metrics."""

    figure, axis = plt.subplots(figsize=(9, 7))

    image = axis.imshow(
        correlation_matrix.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    axis.set_xticks(range(len(correlation_matrix.columns)))
    axis.set_yticks(range(len(correlation_matrix.index)))

    axis.set_xticklabels(
        correlation_matrix.columns,
        rotation=25,
        ha="right",
    )

    axis.set_yticklabels(correlation_matrix.index)

    for row in range(len(correlation_matrix.index)):
        for column in range(len(correlation_matrix.columns)):
            value = correlation_matrix.iloc[row, column]

            axis.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
            )

    axis.set_title(
        "Cross-Metric Intersectional Ranking Agreement",
        fontsize=13,
        fontweight="bold",
    )

    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Spearman Rank Correlation")

    figure.tight_layout()
    figure.savefig(
        AGREEMENT_HEATMAP_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Saved: {AGREEMENT_HEATMAP_PATH}")


def plot_pairwise_rank_displacement(displacement):
    """Visualize standard deviation of metric ranks by subgroup."""

    plot_data = displacement.sort_values(
        "Rank_Standard_Deviation",
        ascending=True,
    )

    figure, axis = plt.subplots(figsize=(10, 7))

    bars = axis.barh(
        plot_data["Intersectional_Group"],
        plot_data["Rank_Standard_Deviation"],
    )

    for bar, rank_range in zip(bars, plot_data["Rank_Range"]):
        axis.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"Range: {rank_range}",
            va="center",
            fontsize=8,
        )

    axis.set_xlabel("Standard Deviation of Metric Ranks")
    axis.set_ylabel("Intersectional Subgroup")

    axis.set_title(
        "Cross-Metric Ranking Displacement by Subgroup",
        fontsize=13,
        fontweight="bold",
    )

    axis.grid(axis="x", linestyle="--", alpha=0.4)

    figure.tight_layout()
    figure.savefig(
        DISPLACEMENT_PATH_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Saved: {DISPLACEMENT_PATH_FIGURE}")


def plot_subgroup_ranking_variability(displacement):
    """Visualize metric rank range across intersectional subgroups."""

    plot_data = displacement.sort_values(
        "Rank_Range",
        ascending=True,
    )

    figure, axis = plt.subplots(figsize=(10, 7))

    bars = axis.barh(
        plot_data["Intersectional_Group"],
        plot_data["Rank_Range"],
    )

    for bar, mean_rank in zip(bars, plot_data["Mean_Metric_Rank"]):
        axis.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"Mean: {mean_rank:.2f}",
            va="center",
            fontsize=8,
        )

    axis.set_xlabel("Metric Ranking Range")
    axis.set_ylabel("Intersectional Subgroup")

    axis.set_title(
        "Cross-Metric Ranking Variability Range by Subgroup",
        fontsize=13,
        fontweight="bold",
    )

    axis.grid(axis="x", linestyle="--", alpha=0.4)

    figure.tight_layout()
    figure.savefig(
        VARIABILITY_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Saved: {VARIABILITY_FIGURE_PATH}")


def plot_pairwise_correlation(agreement):
    """Visualize Spearman correlations between metric pairs."""

    plot_data = agreement.copy()

    plot_data["Metric_Pair"] = plot_data.apply(
        get_metric_label,
        axis=1,
    )

    plot_data = plot_data.sort_values(
        "Spearman_Correlation",
        ascending=True,
    )

    figure, axis = plt.subplots(figsize=(11, 7))

    axis.barh(
        plot_data["Metric_Pair"],
        plot_data["Spearman_Correlation"],
    )

    axis.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    axis.set_xlabel("Spearman Rank Correlation")
    axis.set_ylabel("Calibration Metric Pair")

    axis.set_title(
        "Pairwise Cross-Metric Ranking Correlation",
        fontsize=13,
        fontweight="bold",
    )

    axis.set_xlim(-1.1, 1.1)
    axis.grid(axis="x", linestyle="--", alpha=0.4)

    figure.tight_layout()
    figure.savefig(
        CORRELATION_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Saved: {CORRELATION_FIGURE_PATH}")


def main():
    """Generate all cross-metric ranking agreement visualizations."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    agreement, displacement, variability = load_and_validate_reports()

    correlation_matrix = create_correlation_matrix(agreement)

    plot_agreement_heatmap(correlation_matrix)

    plot_pairwise_rank_displacement(displacement)

    plot_subgroup_ranking_variability(displacement)

    plot_pairwise_correlation(agreement)

    summary = variability.iloc[0]

    print("\nCross-Metric Ranking Agreement Visualization Completed.")
    print(f"Intersectional subgroups: {len(displacement)}")
    print(f"Pairwise metric comparisons: {len(agreement)}")
    print(f"Mean Spearman correlation: {summary['Mean_Spearman_Correlation']:.6f}")
    print("Independent test dataset: Not accessed")
    print("Generated figures: 4")
    print(f"Figures directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
