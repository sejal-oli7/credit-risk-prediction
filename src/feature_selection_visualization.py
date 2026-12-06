
"""
Feature Selection Score Visualization
Home Credit Default Risk Prediction
"""

import pandas as pd
import matplotlib.pyplot as plt


def visualize_feature_selection():

    df = pd.read_csv("reports/feature_selection_scores.csv")

    selected = df[df["selected"] == True].copy()

    top_features = selected.nlargest(20, "f_score")
    top_features = top_features.sort_values("f_score")

    plt.figure(figsize=(12, 9))

    plt.barh(
        top_features["feature"],
        top_features["f_score"]
    )

    plt.xlabel("ANOVA F-score")
    plt.ylabel("Features")
    plt.title("Top 20 Selected Features")

    plt.tight_layout()

    plt.savefig(
        "reports/feature_selection_scores.png",
        dpi=300
    )

    plt.close()

    print(
        "Visualization saved to "
        "reports/feature_selection_scores.png"
    )


if __name__ == "__main__":
    visualize_feature_selection()
