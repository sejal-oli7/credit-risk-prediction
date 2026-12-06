
"""
Outlier Percentage Visualization
Home Credit Default Risk Prediction
"""

import pandas as pd
import matplotlib.pyplot as plt


def visualize_outliers():
    df = pd.read_csv("reports/outlier_detection.csv")

    top_features = df.nlargest(15, "outlier_percentage")
    top_features = top_features.sort_values("outlier_percentage")

    plt.figure(figsize=(12, 8))

    plt.barh(
        top_features["feature"],
        top_features["outlier_percentage"]
    )

    plt.xlabel("Outlier Percentage (%)")
    plt.ylabel("Features")
    plt.title("Top 15 Features with Highest Outlier Percentage")

    plt.tight_layout()
    plt.savefig("reports/outlier_percentage.png", dpi=300)

    print("Visualization saved to reports/outlier_percentage.png")

    plt.close()


if __name__ == "__main__":
    visualize_outliers()
