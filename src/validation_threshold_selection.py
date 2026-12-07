
"""
Validation-Based Threshold Selection
Home Credit Default Risk Prediction

Selects a classification threshold using validation data only.
The independent test set is not used.
"""

import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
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

    print("\nGenerating validation probabilities...")

    probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = [
        0.20, 0.25, 0.30, 0.35, 0.40,
        0.45, 0.50, 0.55, 0.60, 0.65,
        0.70, 0.75, 0.80
    ]

    results = []

    print("\nEvaluating validation thresholds...")

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions,
                zero_division=0
            ),
            "F1_Score": f1_score(
                y_val, predictions,
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "reports/validation_threshold_selection.csv",
        index=False
    )

    best_row = results_df.loc[
        results_df["F1_Score"].idxmax()
    ]

    print("\n========== VALIDATION THRESHOLD RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n========== BEST VALIDATION THRESHOLD ==========")
    print(f"Threshold: {best_row['Threshold']:.2f}")
    print(f"Accuracy:  {best_row['Accuracy']:.4f}")
    print(f"Precision: {best_row['Precision']:.4f}")
    print(f"Recall:    {best_row['Recall']:.4f}")
    print(f"F1 Score:  {best_row['F1_Score']:.4f}")

    print(
        "\nReport saved to "
        "reports/validation_threshold_selection.csv"
    )

    print(
        "\nNote: Threshold selection uses validation data only. "
        "The independent test set remains unused."
    )


if __name__ == "__main__":
    main()
