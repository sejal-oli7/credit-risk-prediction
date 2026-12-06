
"""
Gradient Boosting Decision Threshold Tuning
Home Credit Default Risk Prediction
"""

from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


def tune_thresholds():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    print("Splitting dataset...")

    X_train, X_val, y_train, y_val = split_data(df)

    print("Training balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)

    model.set_params(
        classifier__class_weight="balanced"
    )

    model.fit(X_train, y_train)

    print("Generating validation probabilities...")

    probabilities = model.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, probabilities)

    thresholds = [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.80,
        0.85, 0.90
    ]

    results = []

    print("\nEvaluating different thresholds...")

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = {
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc
        }

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Threshold"
    )

    best_result = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    print("\n========== THRESHOLD TUNING RESULTS ==========")

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Threshold": "{:.2f}".format,
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1 Score": "{:.4f}".format,
                "ROC-AUC": "{:.4f}".format
            }
        )
    )

    print("\n========== BEST THRESHOLD ==========")

    print(f"Threshold: {best_result['Threshold']:.2f}")
    print(f"Accuracy:  {best_result['Accuracy']:.4f}")
    print(f"Precision: {best_result['Precision']:.4f}")
    print(f"Recall:    {best_result['Recall']:.4f}")
    print(f"F1 Score:  {best_result['F1 Score']:.4f}")

    Path("reports").mkdir(exist_ok=True)

    output_file = "reports/gradient_boosting_thresholds.csv"

    results_df.to_csv(
        output_file,
        index=False
    )

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    tune_thresholds()
