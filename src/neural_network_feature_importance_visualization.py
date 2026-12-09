
"""
Neural Network Feature Importance Visualization
Home Credit Default Risk Prediction

Visualizes permutation feature importance using:
1. ROC-AUC importance
2. Average Precision importance

Uses previously generated validation permutation results.
No model retraining or test-set evaluation is performed.
"""

import os

import pandas as pd
import matplotlib.pyplot as plt


INPUT_PATH = (
    "reports/neural_network_permutation_importance.csv"
)

OUTPUT_DIR = "reports/figures"

ROC_OUTPUT_PATH = (
    f"{OUTPUT_DIR}/neural_network_roc_auc_importance.png"
)

AP_OUTPUT_PATH = (
    f"{OUTPUT_DIR}/neural_network_average_precision_importance.png"
)

COMPARISON_OUTPUT_PATH = (
    f"{OUTPUT_DIR}/neural_network_importance_comparison.png"
)

TOP_N = 20


def load_importance_data():

    print("\nLoading permutation importance results...")

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Importance report not found: {INPUT_PATH}"
        )

    results_df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Feature",
        "ROC-AUC Importance Mean",
        "ROC-AUC Importance Std",
        "Average Precision Importance Mean",
        "Average Precision Importance Std",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in results_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if results_df.empty:
        raise ValueError("Importance report is empty.")

    print("Loaded records:", len(results_df))

    return results_df


def plot_roc_auc_importance(results_df):

    print("\nCreating ROC-AUC importance visualization...")

    top_features = (
        results_df
        .nlargest(TOP_N, "ROC-AUC Importance Mean")
        .sort_values("ROC-AUC Importance Mean")
    )

    plt.figure(figsize=(12, 9))

    plt.barh(
        top_features["Feature"],
        top_features["ROC-AUC Importance Mean"],
        xerr=top_features["ROC-AUC Importance Std"],
        capsize=3
    )

    plt.xlabel("Mean ROC-AUC Decrease")
    plt.ylabel("Feature")

    plt.title(
        f"Top {TOP_N} Neural Network Features "
        "by ROC-AUC Permutation Importance"
    )

    plt.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    plt.savefig(
        ROC_OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", ROC_OUTPUT_PATH)


def plot_average_precision_importance(results_df):

    print(
        "\nCreating Average Precision importance visualization..."
    )

    top_features = (
        results_df
        .nlargest(
            TOP_N,
            "Average Precision Importance Mean"
        )
        .sort_values(
            "Average Precision Importance Mean"
        )
    )

    plt.figure(figsize=(12, 9))

    plt.barh(
        top_features["Feature"],
        top_features["Average Precision Importance Mean"],
        xerr=top_features[
            "Average Precision Importance Std"
        ],
        capsize=3
    )

    plt.xlabel("Mean Average Precision Decrease")
    plt.ylabel("Feature")

    plt.title(
        f"Top {TOP_N} Neural Network Features "
        "by Average Precision Permutation Importance"
    )

    plt.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    plt.savefig(
        AP_OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", AP_OUTPUT_PATH)


def plot_importance_comparison(results_df):

    print("\nCreating importance comparison visualization...")

    top_features = (
        results_df
        .nlargest(TOP_N, "ROC-AUC Importance Mean")
        .sort_values("ROC-AUC Importance Mean")
    )

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(17, 9)
    )

    axes[0].barh(
        top_features["Feature"],
        top_features["ROC-AUC Importance Mean"],
        xerr=top_features["ROC-AUC Importance Std"],
        capsize=3
    )

    axes[0].set_title("ROC-AUC Importance")
    axes[0].set_xlabel("Mean ROC-AUC Decrease")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(
        top_features["Feature"],
        top_features["Average Precision Importance Mean"],
        xerr=top_features[
            "Average Precision Importance Std"
        ],
        capsize=3
    )

    axes[1].set_title("Average Precision Importance")
    axes[1].set_xlabel("Mean Average Precision Decrease")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    figure.suptitle(
        "Neural Network Permutation Feature Importance Comparison",
        fontsize=15
    )

    figure.tight_layout()

    figure.savefig(
        COMPARISON_OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", COMPARISON_OUTPUT_PATH)


def main():

    print("=" * 75)
    print("NEURAL NETWORK FEATURE IMPORTANCE VISUALIZATION")
    print("=" * 75)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    results_df = load_importance_data()

    plot_roc_auc_importance(results_df)

    plot_average_precision_importance(results_df)

    plot_importance_comparison(results_df)

    print("\n========== VISUALIZATION SUMMARY ==========")

    print("Features available:", len(results_df))
    print("Top features visualized:", TOP_N)
    print("Output directory:", OUTPUT_DIR)

    print("\nGenerated visualizations:")

    print("-", ROC_OUTPUT_PATH)
    print("-", AP_OUTPUT_PATH)
    print("-", COMPARISON_OUTPUT_PATH)

    print("\nFeature importance visualization completed!")


if __name__ == "__main__":
    main()
