
"""Visualize bootstrap stability of intersectional calibration subgroup rankings.

Uses bootstrap ranking outputs generated from validation predictions only.
The independent test set is never accessed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

BOOTSTRAP_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_stability.csv"
)

SUMMARY_PATH = Path(
    "reports/neural_network_intersectional_calibration_ranking_stability_summary.csv"
)

FIGURES_DIR = Path("reports/figures")

COMPOSITE_STABILITY_FIGURE_PATH = (
    FIGURES_DIR
    / "neural_network_intersectional_calibration_composite_rank_stability.png"
)

TOP_THREE_FREQUENCY_FIGURE_PATH = (
    FIGURES_DIR
    / "neural_network_intersectional_calibration_top_three_frequency.png"
)

METRIC_STABILITY_FIGURE_PATH = (
    FIGURES_DIR
    / "neural_network_intersectional_calibration_metric_rank_stability.png"
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

EXPECTED_GROUPS = 11
EXPECTED_REPETITIONS = 500
EXPECTED_BOOTSTRAP_ROWS = EXPECTED_GROUPS * EXPECTED_REPETITIONS

CONFIDENCE_LEVEL = 0.95

GROUP_COLUMN = "Intersectional_Group"

METRIC_RANK_COLUMNS = [
    "Brier_Rank",
    "ECE_Rank",
    "MCE_Rank",
    "Calibration_Gap_Rank",
]

METRIC_LABELS = [
    "Brier Score",
    "Expected Calibration Error",
    "Maximum Calibration Error",
    "Absolute Calibration Gap",
]

COMPOSITE_RANK_COLUMN = "Composite_Rank"

GROUP_ORDER = [
    "F_55-64",
    "F_65+",
    "F_45-54",
    "M_45-54",
    "F_35-44",
    "M_55-64",
    "M_35-44",
    "F_25-34",
    "M_25-34",
    "F_Under25",
    "M_Under25",
]


# ---------------------------------------------------------------------
# LOAD AND VALIDATE DATA
# ---------------------------------------------------------------------

def load_visualization_data():
    """Load and validate bootstrap ranking and summary reports."""

    if not BOOTSTRAP_PATH.exists():
        raise FileNotFoundError(
            f"Bootstrap report not found: {BOOTSTRAP_PATH}"
        )

    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Summary report not found: {SUMMARY_PATH}"
        )

    bootstrap = pd.read_csv(BOOTSTRAP_PATH)
    summary = pd.read_csv(SUMMARY_PATH)

    required_bootstrap_columns = [
        "Bootstrap_Iteration",
        GROUP_COLUMN,
        *METRIC_RANK_COLUMNS,
        "Mean_Rank",
        COMPOSITE_RANK_COLUMN,
    ]

    required_summary_columns = [
        GROUP_COLUMN,
        "Ranking_Metric",
        "Baseline_Rank",
        "Bootstrap_Mean_Rank",
        "Bootstrap_Median_Rank",
        "Bootstrap_Rank_Std",
        "Rank_CI_Lower",
        "Rank_CI_Upper",
        "Top_1_Frequency",
        "Top_3_Frequency",
        "Bottom_1_Frequency",
        "Bottom_3_Frequency",
        "Bootstrap_Repetitions",
        "Confidence_Level",
    ]

    missing_bootstrap = [
        column
        for column in required_bootstrap_columns
        if column not in bootstrap.columns
    ]

    missing_summary = [
        column
        for column in required_summary_columns
        if column not in summary.columns
    ]

    if missing_bootstrap:
        raise ValueError(
            f"Missing bootstrap columns: {missing_bootstrap}"
        )

    if missing_summary:
        raise ValueError(
            f"Missing summary columns: {missing_summary}"
        )

    if len(bootstrap) != EXPECTED_BOOTSTRAP_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_BOOTSTRAP_ROWS} bootstrap records, "
            f"found {len(bootstrap)}."
        )

    if bootstrap[GROUP_COLUMN].nunique() != EXPECTED_GROUPS:
        raise ValueError(
            "Unexpected number of intersectional subgroups."
        )

    if bootstrap["Bootstrap_Iteration"].nunique() != EXPECTED_REPETITIONS:
        raise ValueError(
            "Unexpected number of bootstrap repetitions."
        )

    if bootstrap.duplicated(
        ["Bootstrap_Iteration", GROUP_COLUMN]
    ).any():
        raise ValueError(
            "Duplicate bootstrap iteration-group records."
        )

    expected_iterations = set(
        range(1, EXPECTED_REPETITIONS + 1)
    )

    actual_iterations = set(
        bootstrap["Bootstrap_Iteration"].unique()
    )

    if actual_iterations != expected_iterations:
        raise ValueError(
            "Bootstrap iteration numbers are incomplete or invalid."
        )

    actual_groups = set(bootstrap[GROUP_COLUMN].unique())

    if actual_groups != set(GROUP_ORDER):
        raise ValueError(
            "Bootstrap subgroup names do not match expected groups."
        )

    if len(summary) != EXPECTED_GROUPS * 5:
        raise ValueError(
            "Expected 55 summary records "
            "(four metric rankings and one composite ranking per group)."
        )

    if summary.duplicated(
        [GROUP_COLUMN, "Ranking_Metric"]
    ).any():
        raise ValueError(
            "Duplicate subgroup-ranking metric summary records."
        )

    composite_summary = summary[
        summary["Ranking_Metric"] == COMPOSITE_RANK_COLUMN
    ].copy()

    if len(composite_summary) != EXPECTED_GROUPS:
        raise ValueError(
            "Expected 11 composite ranking summary records."
        )

    if set(composite_summary[GROUP_COLUMN]) != set(GROUP_ORDER):
        raise ValueError(
            "Composite summary subgroup names do not match bootstrap data."
        )

    for column in METRIC_RANK_COLUMNS + [
        "Mean_Rank",
        COMPOSITE_RANK_COLUMN,
    ]:
        values = pd.to_numeric(
            bootstrap[column],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite bootstrap ranking values: {column}"
            )

        if not values.between(1, EXPECTED_GROUPS).all():
            raise ValueError(
                f"Ranking values outside expected range: {column}"
            )

    numeric_summary_columns = [
        "Baseline_Rank",
        "Bootstrap_Mean_Rank",
        "Bootstrap_Median_Rank",
        "Bootstrap_Rank_Std",
        "Rank_CI_Lower",
        "Rank_CI_Upper",
        "Top_1_Frequency",
        "Top_3_Frequency",
        "Bottom_1_Frequency",
        "Bottom_3_Frequency",
    ]

    for column in numeric_summary_columns:
        values = pd.to_numeric(
            composite_summary[column],
            errors="raise",
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite summary values: {column}"
            )

    if (
        composite_summary["Rank_CI_Lower"]
        > composite_summary["Rank_CI_Upper"]
    ).any():
        raise ValueError(
            "Invalid composite ranking confidence intervals."
        )

    if not composite_summary[
        "Top_3_Frequency"
    ].between(0, 100).all():
        raise ValueError(
            "Top-three frequencies must be between 0 and 100."
        )

    return bootstrap, composite_summary


# ---------------------------------------------------------------------
# FIGURE 1: COMPOSITE RANK STABILITY
# ---------------------------------------------------------------------

def create_composite_stability_plot(summary):
    """Plot composite bootstrap mean ranks and percentile intervals."""

    data = summary.sort_values(
        "Bootstrap_Mean_Rank",
        ascending=True,
    ).copy()

    labels = data[GROUP_COLUMN].tolist()

    means = data[
        "Bootstrap_Mean_Rank"
    ].to_numpy(dtype=float)

    lower = data[
        "Rank_CI_Lower"
    ].to_numpy(dtype=float)

    upper = data[
        "Rank_CI_Upper"
    ].to_numpy(dtype=float)

    baseline = data[
        "Baseline_Rank"
    ].to_numpy(dtype=float)

    # Percentile confidence intervals do not mathematically
    # guarantee that the bootstrap mean lies inside the interval.
    # Matplotlib requires non-negative error distances.
    # Clip distances only for drawing the error bars.
    lower_errors = np.maximum(
        means - lower,
        0,
    )

    upper_errors = np.maximum(
        upper - means,
        0,
    )

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    positions = np.arange(len(data))

    ax.errorbar(
        means,
        positions,
        xerr=np.vstack([
            lower_errors,
            upper_errors,
        ]),
        fmt="o",
        capsize=5,
        markersize=7,
        linewidth=1.5,
        label="Bootstrap mean rank and 95% percentile interval",
    )

    ax.scatter(
        baseline,
        positions,
        marker="x",
        s=65,
        label="Original baseline rank",
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlim(
        0.5,
        EXPECTED_GROUPS + 0.8,
    )

    ax.set_xticks(
        np.arange(1, EXPECTED_GROUPS + 1)
    )

    ax.set_xlabel(
        "Composite Ranking Position (1 = Best)",
        fontsize=11,
    )

    ax.set_ylabel(
        "Gender × Age Subgroup",
        fontsize=11,
    )

    ax.set_title(
        "Bootstrap Stability of Intersectional Calibration Composite Rankings",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.35,
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="lower right",
        fontsize=9,
    )

    fig.text(
        0.5,
        0.015,
        "Intervals represent 2.5th–97.5th bootstrap rank percentiles. "
        "Lower ranks indicate better relative calibration performance.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.055, 1, 1]
    )

    fig.savefig(
        COMPOSITE_STABILITY_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {COMPOSITE_STABILITY_FIGURE_PATH}"
    )


# ---------------------------------------------------------------------
# FIGURE 2: TOP-THREE FREQUENCY
# ---------------------------------------------------------------------

def create_top_three_frequency_plot(summary):
    """Plot how frequently each subgroup ranks in the composite top three."""

    data = summary.sort_values(
        "Top_3_Frequency",
        ascending=True,
    ).copy()

    labels = data[GROUP_COLUMN].tolist()

    frequencies = data[
        "Top_3_Frequency"
    ].to_numpy(dtype=float)

    fig, ax = plt.subplots(
        figsize=(12, 7),
    )

    bars = ax.barh(
        labels,
        frequencies,
        height=0.68,
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 108)

    ax.set_xlabel(
        "Bootstrap Repetitions in Composite Top Three (%)",
        fontsize=11,
    )

    ax.set_ylabel(
        "Gender × Age Subgroup",
        fontsize=11,
    )

    ax.set_title(
        "Bootstrap Frequency of Top-Three Composite Rankings",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    for bar, frequency in zip(bars, frequencies):
        ax.text(
            frequency + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{frequency:.1f}%",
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
        "Frequency is calculated across 500 bootstrap repetitions. "
        "A higher percentage indicates more frequent top-three placement.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.055, 1, 1]
    )

    fig.savefig(
        TOP_THREE_FREQUENCY_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {TOP_THREE_FREQUENCY_FIGURE_PATH}"
    )


# ---------------------------------------------------------------------
# FIGURE 3: METRIC-WISE RANK STABILITY
# ---------------------------------------------------------------------

def create_metric_stability_plot(bootstrap):
    """Compare bootstrap rank distributions across four calibration metrics."""

    metric_configurations = [
        ("Brier_Rank", "Brier Score"),
        ("ECE_Rank", "Expected Calibration Error"),
        ("MCE_Rank", "Maximum Calibration Error"),
        ("Calibration_Gap_Rank", "Absolute Calibration Gap"),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 11),
    )

    axes = axes.flatten()

    for ax, (rank_column, metric_label) in zip(
        axes,
        metric_configurations,
    ):
        distributions = []

        for group_name in GROUP_ORDER:
            values = bootstrap.loc[
                bootstrap[GROUP_COLUMN] == group_name,
                rank_column,
            ].to_numpy(dtype=float)

            if len(values) != EXPECTED_REPETITIONS:
                raise ValueError(
                    f"Expected {EXPECTED_REPETITIONS} values "
                    f"for {group_name}, found {len(values)}."
                )

            distributions.append(values)

        positions = np.arange(
            1,
            EXPECTED_GROUPS + 1,
        )

        ax.boxplot(
            distributions,
            positions=positions,
            tick_labels=GROUP_ORDER,
            showfliers=False,
            patch_artist=True,
        )

        ax.set_title(
            metric_label,
            fontsize=11,
            fontweight="bold",
        )

        ax.set_xlabel(
            "Gender × Age Subgroup",
            fontsize=9,
        )

        ax.set_ylabel(
            "Bootstrap Rank (1 = Best)",
            fontsize=9,
        )

        ax.set_ylim(
            0.5,
            EXPECTED_GROUPS + 0.5,
        )

        ax.set_yticks(
            np.arange(1, EXPECTED_GROUPS + 1)
        )

        ax.tick_params(
            axis="x",
            labelrotation=40,
            labelsize=8,
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3,
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "Metric-wise Bootstrap Intersectional Calibration Rank Stability",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Each box represents 500 bootstrap rank values per subgroup. "
        "Lower ranks indicate better relative performance. "
        "MCE may be more sensitive to calibration-bin population variation.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.055, 1, 0.94]
    )

    fig.savefig(
        METRIC_STABILITY_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {METRIC_STABILITY_FIGURE_PATH}"
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    """Generate all bootstrap ranking stability visualizations."""

    print("=" * 75)
    print(
        "INTERSECTIONAL CALIBRATION RANKING STABILITY VISUALIZATION"
    )
    print("=" * 75)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading bootstrap ranking reports...")

    bootstrap, summary = load_visualization_data()

    print(
        f"Bootstrap records loaded: {len(bootstrap):,}"
    )

    print(
        f"Composite summary records loaded: {len(summary)}"
    )

    print(
        f"Bootstrap repetitions: "
        f"{bootstrap['Bootstrap_Iteration'].nunique()}"
    )

    print(
        f"Eligible subgroups: "
        f"{bootstrap[GROUP_COLUMN].nunique()}"
    )

    print(
        "\nIndependent test predictions are not accessed."
    )

    print("\nCreating composite ranking stability visualization...")

    create_composite_stability_plot(summary)

    print("\nCreating top-three frequency visualization...")

    create_top_three_frequency_plot(summary)

    print("\nCreating metric-wise ranking stability visualization...")

    create_metric_stability_plot(bootstrap)

    print("\n" + "=" * 75)
    print("VISUALIZATION GENERATION COMPLETED")
    print("=" * 75)

    print("\nGenerated figures:")

    print(f"1. {COMPOSITE_STABILITY_FIGURE_PATH}")
    print(f"2. {TOP_THREE_FREQUENCY_FIGURE_PATH}")
    print(f"3. {METRIC_STABILITY_FIGURE_PATH}")


if __name__ == "__main__":
    main()
