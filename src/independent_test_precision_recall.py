
"""
Independent Test Precision-Recall Curve
Home Credit Default Risk Prediction

Visualizes precision-recall trade-offs on the independent test set.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import create_gradient_boosting_pipeline


def main():

    print("Loading dataset...")
    df = pd.read_csv("data/raw/application_train.csv")

    print("\nApplying feature engineering...")
    df = create_features(df)

    print("\nCreating three-way split...")

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_three_way(df)

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)
    model.set_params(classifier__class_weight="balanced")
    model.fit(X_train, y_train)

    print("\nCalculating test probabilities...")

    probabilities = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities
    )

    average_precision = average_precision_score(
        y_test,
        probabilities
    )

    print("\n========== PRECISION-RECALL RESULTS ==========")
    print(f"Average Precision: {average_precision:.4f}")
    print(f"Number of thresholds: {len(thresholds)}")

    # Save precision-recall data
    pr_df = pd.DataFrame({
        "Precision": precision[:-1],
        "Recall": recall[:-1],
        "Threshold": thresholds
    })

    os.makedirs("reports", exist_ok=True)

    pr_df.to_csv(
        "reports/independent_test_precision_recall.csv",
        index=False
    )

    # Plot curve
    plt.figure(figsize=(9, 6))

    plt.plot(
        recall,
        precision,
        label=f"Average Precision = {average_precision:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Independent Test Precision-Recall Curve")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "reports/independent_test_precision_recall.png",
        dpi=300
    )

    plt.close()

    print("\nSaved:")
    print("reports/independent_test_precision_recall.csv")
    print("reports/independent_test_precision_recall.png")


if __name__ == "__main__":
    main()
