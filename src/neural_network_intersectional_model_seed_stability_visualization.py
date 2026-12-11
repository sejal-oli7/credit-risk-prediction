
"""Visualize intersectional fairness and model stability across random seeds.

Outputs:
- Model performance stability across five seeds.
- Intersectional fairness stability across five seeds.
- Mean and standard deviation of selected performance and fairness metrics.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports"
OUTPUT_DIR = REPORT_DIR / "figures"

PERFORMANCE_FILE = (
    REPORT_DIR / "neural_network_intersectional_seed_performance.csv"
)
FAIRNESS_FILE = (
    REPORT_DIR / "neural_network_intersectional_seed_fairness.csv"
)
SUMMARY_FILE = (
    REPORT_DIR / "neural_network_intersectional_seed_stability_summary.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    performance = pd.read_csv(PERFORMANCE_FILE)
    fairness = pd.read_csv(FAIRNESS_FILE)
    summary = pd.read_csv(SUMMARY_FILE)

    required_performance = {
        "Seed",
        "Accuracy",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
    }

    required_fairness = {
        "Seed",
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
        "Equalized_Odds_Difference",
        "Mean_Group_Accuracy",
        "Mean_Group_F1",
    }

    required_summary = {
        "Metric",
        "Mean",
        "Standard_Deviation",
        "Minimum",
        "Maximum",
        "Range",
    }

    for data, required, name in [
        (performance, required_performance, "performance"),
        (fairness, required_fairness, "fairness"),
        (summary, required_summary, "summary"),
    ]:
        missing = required - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing {name} columns: {sorted(missing)}"
            )

    if len(performance) != 5:
        raise ValueError(
            f"Expected 5 performance records, found {len(performance)}"
        )

    if len(fairness) != 5:
        raise ValueError(
            f"Expected 5 fairness records, found {len(fairness)}"
        )

    if performance["Seed"].nunique() != 5:
        raise ValueError("Expected five unique random seeds.")

    if set(performance["Seed"]) != set(fairness["Seed"]):
        raise ValueError("Performance and fairness seeds do not match.")

    if performance.isnull().any().any():
        raise ValueError("Performance data contains missing values.")

    if fairness.isnull().any().any():
        raise ValueError("Fairness data contains missing values.")

    return (
        performance.sort_values("Seed"),
        fairness.sort_values("Seed"),
        summary,
    )


def plot_performance_stability(performance):
    metrics = [
        ("ROC_AUC", "ROC-AUC"),
        ("F1_Score", "F1 Score"),
        ("Average_Precision", "Average Precision"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (metric, label) in zip(axes, metrics):
        ax.plot(
            performance["Seed"],
            performance[metric],
            marker="o",
            linewidth=2,
            markersize=8,
        )

        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Random Seed")
        ax.set_ylabel(label)
        ax.set_xticks(performance["Seed"])
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(
        "Neural Network Performance Stability Across Random Seeds",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_seed_performance_stability.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def plot_fairness_stability(fairness):
    metrics = [
        (
            "Demographic_Parity_Difference",
            "Demographic Parity Difference",
        ),
        (
            "Equal_Opportunity_Difference",
            "Equal Opportunity Difference",
        ),
        (
            "False_Positive_Rate_Difference",
            "False Positive Rate Difference",
        ),
        (
            "Equalized_Odds_Difference",
            "Equalized Odds Difference",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (metric, label) in zip(axes.flat, metrics):
        ax.plot(
            fairness["Seed"],
            fairness[metric],
            marker="o",
            linewidth=2,
            markersize=8,
        )

        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Random Seed")
        ax.set_ylabel("Fairness Gap")
        ax.set_xticks(fairness["Seed"])
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(
        "Intersectional Fairness Stability Across Random Seeds",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_seed_fairness_stability.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def plot_metric_variability(summary):
    metrics = [
        "ROC_AUC",
        "F1_Score",
        "Average_Precision",
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
    ]

    data = summary[summary["Metric"].isin(metrics)].copy()

    if set(data["Metric"]) != set(metrics):
        raise ValueError("Some requested summary metrics are missing.")

    labels = {
        "ROC_AUC": "ROC-AUC",
        "F1_Score": "F1 Score",
        "Average_Precision": "Average Precision",
        "Demographic_Parity_Difference": "DP Difference",
        "Equal_Opportunity_Difference": "EO Difference",
        "False_Positive_Rate_Difference": "FPR Difference",
    }

    data["Label"] = data["Metric"].map(labels)
    data = data.set_index("Metric").loc[metrics].reset_index()

    fig, ax = plt.subplots(figsize=(12, 6))

    positions = range(len(data))

    ax.bar(
        positions,
        data["Mean"],
        yerr=data["Standard_Deviation"],
        capsize=5,
    )

    ax.set_xticks(list(positions))
    ax.set_xticklabels(data["Label"], rotation=20, ha="right")
    ax.set_ylabel("Mean Metric Value")
    ax.set_title(
        "Mean and Standard Deviation Across Five Random Seeds",
        fontsize=14,
        fontweight="bold",
    )

    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "neural_network_intersectional_seed_metric_variability.png"
    )

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


def main():
    print("=" * 70)
    print("INTERSECTIONAL MODEL SEED STABILITY VISUALIZATION")
    print("=" * 70)

    performance, fairness, summary = load_data()

    print(f"Random seeds: {sorted(performance['Seed'].tolist())}")
    print(f"Performance records: {len(performance)}")
    print(f"Fairness records: {len(fairness)}")

    plot_performance_stability(performance)
    plot_fairness_stability(fairness)
    plot_metric_variability(summary)

    print("\nAll three visualizations generated successfully.")


if __name__ == "__main__":
    main()
