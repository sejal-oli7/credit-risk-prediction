
"""
Neural Network Threshold Sensitivity Visualization
Home Credit Default Risk Prediction

Visualizes subgroup fairness gaps and classification
trade-offs across different decision thresholds.

Uses previously generated validation reports only.
The independent test set is not used.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

GROUP_REPORT_PATH = (
    "reports/neural_network_subgroup_threshold_metrics.csv"
)

GAP_REPORT_PATH = (
    "reports/neural_network_subgroup_threshold_gaps.csv"
)

OUTPUT_DIR = Path("reports/figures")

SELECTED_THRESHOLD = 0.654183

THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.654183,
    0.70,
    0.80
]


# --------------------------------------------------
# LOAD REPORTS
# --------------------------------------------------

def load_reports():

    print("=" * 75)
    print("NEURAL NETWORK THRESHOLD SENSITIVITY VISUALIZATION")
    print("=" * 75)

    print("\nLoading subgroup threshold metrics...")

    group_report = pd.read_csv(
        GROUP_REPORT_PATH
    )

    print("Group report shape:", group_report.shape)

    print("\nLoading subgroup fairness gaps...")

    gap_report = pd.read_csv(
        GAP_REPORT_PATH
    )

    print("Gap report shape:", gap_report.shape)

    # Validate input reports.

    assert not group_report.empty
    assert not gap_report.empty

    assert set(group_report["Threshold"].unique()) == set(
        THRESHOLDS
    )

    assert set(gap_report["Threshold"].unique()) == set(
        THRESHOLDS
    )

    assert set(gap_report["Group_Type"].unique()) == {
        "Gender",
        "Age"
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nInput reports validated successfully.")

    return group_report, gap_report


# --------------------------------------------------
# CHART 1: GENDER FAIRNESS GAP
# --------------------------------------------------

def plot_gender_fairness_gaps(gap_report):

    print("\nGenerating gender fairness gap visualization...")

    gender_data = gap_report[
        gap_report["Group_Type"] == "Gender"
    ].sort_values("Threshold")

    plt.figure(figsize=(10, 6))

    plt.plot(
        gender_data["Threshold"],
        gender_data["Demographic_Parity_Difference"],
        marker="o",
        linewidth=2,
        label="Demographic Parity Difference"
    )

    plt.plot(
        gender_data["Threshold"],
        gender_data["Equal_Opportunity_Difference"],
        marker="s",
        linewidth=2,
        label="Equal Opportunity Difference"
    )

    plt.plot(
        gender_data["Threshold"],
        gender_data["False_Positive_Rate_Difference"],
        marker="^",
        linewidth=2,
        label="False Positive Rate Difference"
    )

    plt.axvline(
        SELECTED_THRESHOLD,
        linestyle="--",
        linewidth=1.5,
        label="Selected Threshold"
    )

    plt.title(
        "Gender Fairness Gaps Across Classification Thresholds"
    )

    plt.xlabel("Classification Threshold")

    plt.ylabel("Fairness Gap")

    plt.xticks(THRESHOLDS, rotation=30)

    plt.ylim(bottom=0)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "neural_network_gender_threshold_gaps.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# CHART 2: AGE FAIRNESS GAP
# --------------------------------------------------

def plot_age_fairness_gaps(gap_report):

    print("\nGenerating age fairness gap visualization...")

    age_data = gap_report[
        gap_report["Group_Type"] == "Age"
    ].sort_values("Threshold")

    plt.figure(figsize=(10, 6))

    plt.plot(
        age_data["Threshold"],
        age_data["Demographic_Parity_Difference"],
        marker="o",
        linewidth=2,
        label="Demographic Parity Difference"
    )

    plt.plot(
        age_data["Threshold"],
        age_data["Equal_Opportunity_Difference"],
        marker="s",
        linewidth=2,
        label="Equal Opportunity Difference"
    )

    plt.plot(
        age_data["Threshold"],
        age_data["False_Positive_Rate_Difference"],
        marker="^",
        linewidth=2,
        label="False Positive Rate Difference"
    )

    plt.axvline(
        SELECTED_THRESHOLD,
        linestyle="--",
        linewidth=1.5,
        label="Selected Threshold"
    )

    plt.title(
        "Age Fairness Gaps Across Classification Thresholds"
    )

    plt.xlabel("Classification Threshold")

    plt.ylabel("Fairness Gap")

    plt.xticks(THRESHOLDS, rotation=30)

    plt.ylim(bottom=0)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "neural_network_age_threshold_gaps.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# CHART 3: AGE SUBGROUP RECALL VS FALSE POSITIVE RATE
# --------------------------------------------------

def plot_age_recall_vs_fpr(group_report):

    print(
        "\nGenerating age subgroup Recall vs FPR visualization..."
    )

    age_data = group_report[
        group_report["Group_Type"] == "Age"
    ].copy()

    age_groups = [
        "Under 25",
        "25-34",
        "35-44",
        "45-54",
        "55-64",
        "65+"
    ]

    plt.figure(figsize=(11, 7))

    for age_group in age_groups:

        subgroup = age_data[
            age_data["Group"] == age_group
        ].sort_values("Threshold")

        if subgroup.empty:
            continue

        plt.plot(
            subgroup["False_Positive_Rate"],
            subgroup["Recall_TPR"],
            marker="o",
            linewidth=2,
            label=age_group
        )

        # Highlight the selected threshold.
        selected = subgroup[
            subgroup["Threshold"] == SELECTED_THRESHOLD
        ]

        if not selected.empty:

            plt.scatter(
                selected["False_Positive_Rate"],
                selected["Recall_TPR"],
                marker="*",
                s=180,
                edgecolors="black",
                zorder=5
            )

    plt.title(
        "Age Subgroup Recall vs False Positive Rate"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("Recall (True Positive Rate)")

    plt.xlim(0, 1)

    plt.ylim(0, 1)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend(
        title="Age Group"
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "neural_network_age_recall_vs_fpr.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    group_report, gap_report = load_reports()

    plot_gender_fairness_gaps(
        gap_report
    )

    plot_age_fairness_gaps(
        gap_report
    )

    plot_age_recall_vs_fpr(
        group_report
    )

    print("\n" + "=" * 75)
    print("VISUALIZATION SUMMARY")
    print("=" * 75)

    print("\nGenerated visualizations:")

    print(
        OUTPUT_DIR
        / "neural_network_gender_threshold_gaps.png"
    )

    print(
        OUTPUT_DIR
        / "neural_network_age_threshold_gaps.png"
    )

    print(
        OUTPUT_DIR
        / "neural_network_age_recall_vs_fpr.png"
    )

    print("\nSelected threshold:", SELECTED_THRESHOLD)

    print("\nAll visualizations generated successfully!")


if __name__ == "__main__":
    main()
