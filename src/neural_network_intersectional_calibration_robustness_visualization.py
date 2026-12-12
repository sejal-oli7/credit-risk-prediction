
"""
Visualize intersectional calibration robustness across bin configurations.

Outputs:
1. Expected Calibration Error (ECE) stability.
2. Maximum Calibration Error (MCE) sensitivity.
3. Applicant population distribution across occupied bins.

Uses saved validation predictions only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = REPORT_DIR / "figures"

CALIBRATION_FILE = (
    REPORT_DIR
    / "neural_network_intersectional_calibration_robustness.csv"
)

RELIABILITY_FILE = (
    REPORT_DIR
    / "neural_network_intersectional_calibration_robustness_reliability.csv"
)

EXPECTED_BINS = [5, 10, 15, 20]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load and validate calibration robustness reports."""

    calibration = pd.read_csv(CALIBRATION_FILE)
    reliability = pd.read_csv(RELIABILITY_FILE)

    required_calibration = {
        "Intersectional_Group",
        "Number_Of_Bins",
        "Expected_Calibration_Error",
        "Maximum_Calibration_Error",
        "Brier_Score",
    }

    required_reliability = {
        "Intersectional_Group",
        "Number_Of_Bins",
        "Applicant_Count",
        "Absolute_Calibration_Gap",
    }

    missing_calibration = (
        required_calibration - set(calibration.columns)
    )

    missing_reliability = (
        required_reliability - set(reliability.columns)
    )

    if missing_calibration:
        raise ValueError(
            f"Missing calibration columns: {sorted(missing_calibration)}"
        )

    if missing_reliability:
        raise ValueError(
            f"Missing reliability columns: {sorted(missing_reliability)}"
        )

    if len(calibration) != 48:
        raise ValueError(
            f"Expected 48 calibration records, found {len(calibration)}"
        )

    if len(reliability) != 600:
        raise ValueError(
            f"Expected 600 reliability records, found {len(reliability)}"
        )

    if calibration["Intersectional_Group"].nunique() != 12:
        raise ValueError("Expected 12 populations.")

    if set(calibration["Number_Of_Bins"].unique()) != set(
        EXPECTED_BINS
    ):
        raise ValueError("Unexpected bin configurations.")

    if calibration[
        [
            "Expected_Calibration_Error",
            "Maximum_Calibration_Error",
            "Brier_Score",
        ]
    ].isnull().any().any():
        raise ValueError("Calibration metrics contain missing values.")

    # Applicant counts must never be missing.
    if reliability["Applicant_Count"].isnull().any():
        raise ValueError("Applicant counts contain missing values.")

    # Empty bins legitimately have NaN calibration gaps.
    occupied_bins = reliability[
        reliability["Applicant_Count"] > 0
    ]

    if occupied_bins["Absolute_Calibration_Gap"].isnull().any():
        raise ValueError(
            "Occupied bins contain missing calibration gaps."
        )

    if (reliability["Applicant_Count"] < 0).any():
        raise ValueError("Negative applicant count found.")

    print("Calibration records:", len(calibration))
    print("Reliability records:", len(reliability))
    print(
        "Populations:",
        calibration["Intersectional_Group"].nunique(),
    )
    print("Bin configurations:", EXPECTED_BINS)
    print("Occupied reliability bins:", len(occupied_bins))

    return calibration, reliability


def plot_ece_stability(calibration):
    """Compare ECE across different bin configurations."""

    pivot = calibration.pivot(
        index="Intersectional_Group",
        columns="Number_Of_Bins",
        values="Expected_Calibration_Error",
    )

    pivot = pivot.reindex(
        columns=EXPECTED_BINS
    ).sort_index()

    fig, ax = plt.subplots(figsize=(11, 7))

    for group_name in pivot.index:
        ax.plot(
            EXPECTED_BINS,
            pivot.loc[group_name, EXPECTED_BINS].to_numpy(),
            marker="o",
            linewidth=1.8,
            markersize=5,
            alpha=0.75,
            label=group_name,
        )

    mean_ece = (
        calibration.groupby("Number_Of_Bins")[
            "Expected_Calibration_Error"
        ].mean()
    )

    ax.plot(
        EXPECTED_BINS,
        mean_ece.reindex(EXPECTED_BINS).to_numpy(),
        marker="s",
        linewidth=3,
        markersize=8,
        color="black",
        label="Mean across populations",
    )

    ax.set_title(
        "Intersectional Expected Calibration Error Across Bin Configurations",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Number of Probability Bins")
    ax.set_ylabel("Expected Calibration Error")
    ax.set_xticks(EXPECTED_BINS)

    ax.grid(
        axis="both",
        linestyle="--",
        alpha=0.5,
    )

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_calibration_robustness_ece.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


def plot_mce_sensitivity(calibration):
    """Compare MCE sensitivity across bin configurations."""

    pivot = calibration.pivot(
        index="Intersectional_Group",
        columns="Number_Of_Bins",
        values="Maximum_Calibration_Error",
    )

    pivot = pivot.reindex(
        columns=EXPECTED_BINS
    ).sort_index()

    fig, ax = plt.subplots(figsize=(11, 7))

    for group_name in pivot.index:
        ax.plot(
            EXPECTED_BINS,
            pivot.loc[group_name, EXPECTED_BINS].to_numpy(),
            marker="o",
            linewidth=1.8,
            markersize=5,
            alpha=0.7,
            label=group_name,
        )

    mean_mce = (
        calibration.groupby("Number_Of_Bins")[
            "Maximum_Calibration_Error"
        ].mean()
    )

    ax.plot(
        EXPECTED_BINS,
        mean_mce.reindex(EXPECTED_BINS).to_numpy(),
        marker="s",
        linewidth=3,
        markersize=8,
        color="black",
        label="Mean across populations",
    )

    ax.set_title(
        "Intersectional Maximum Calibration Error Sensitivity",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Number of Probability Bins")
    ax.set_ylabel("Maximum Calibration Error")
    ax.set_xticks(EXPECTED_BINS)

    ax.grid(
        axis="both",
        linestyle="--",
        alpha=0.5,
    )

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_calibration_robustness_mce.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


def plot_bin_population_distribution(reliability):
    """Visualize applicant counts in occupied reliability bins."""

    occupied = reliability[
        reliability["Applicant_Count"] > 0
    ].copy()

    if occupied.empty:
        raise ValueError("No occupied reliability bins found.")

    populations = [
        occupied.loc[
            occupied["Number_Of_Bins"] == number_of_bins,
            "Applicant_Count",
        ].to_numpy()
        for number_of_bins in EXPECTED_BINS
    ]

    if any(len(values) == 0 for values in populations):
        raise ValueError("A bin configuration has no occupied bins.")

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.boxplot(
        populations,
        tick_labels=[
            str(number_of_bins)
            for number_of_bins in EXPECTED_BINS
        ],
        showfliers=True,
    )

    ax.set_title(
        "Applicant Population Distribution Across Occupied Calibration Bins",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Number of Probability Bins")
    ax.set_ylabel("Applicants per Occupied Bin")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_calibration_robustness_bin_population.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


def main():
    print("=" * 75)
    print("INTERSECTIONAL CALIBRATION ROBUSTNESS VISUALIZATION")
    print("=" * 75)

    calibration, reliability = load_data()

    plot_ece_stability(calibration)
    plot_mce_sensitivity(calibration)
    plot_bin_population_distribution(reliability)

    print("\nAll three visualizations generated successfully.")


if __name__ == "__main__":
    main()
