
"""
Gradient Boosting Threshold Performance Visualization
Home Credit Default Risk Prediction
"""

import pandas as pd
import matplotlib.pyplot as plt


def visualize_threshold_results():

    df = pd.read_csv(
        "reports/gradient_boosting_thresholds.csv"
    )

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    plt.figure(figsize=(12, 7))

    for metric in metrics:
        plt.plot(
            df["Threshold"],
            df[metric],
            marker="o",
            label=metric
        )

    best_index = df["F1 Score"].idxmax()
    best_threshold = df.loc[best_index, "Threshold"]
    best_f1 = df.loc[best_index, "F1 Score"]

    plt.axvline(
        x=best_threshold,
        linestyle="--",
        label=f"Best F1 Threshold: {best_threshold:.2f}"
    )

    plt.scatter(
        best_threshold,
        best_f1,
        s=100,
        zorder=5
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title("Gradient Boosting Threshold Performance")
    plt.xticks(df["Threshold"], rotation=45)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_file = (
        "reports/gradient_boosting_threshold_performance.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Visualization saved to {output_file}")


if __name__ == "__main__":
    visualize_threshold_results()
