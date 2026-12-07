
"""
Final Threshold Test Evaluation
Home Credit Default Risk Prediction

Evaluates the threshold selected on validation data
against the independent test set.
"""

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import create_gradient_boosting_pipeline


def main():

    selected_threshold = 0.65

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

    print("\nGenerating independent test predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= selected_threshold
    ).astype(int)

    print("\n========== FINAL TEST RESULTS ==========")

    results = {
        "Threshold": selected_threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_test, probabilities
        )
    }

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\n========== CONFUSION MATRIX ==========")

    cm = confusion_matrix(y_test, predictions)

    print(cm)

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Non-Default", "Default"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    print(report_df.round(4))

    results_df = pd.DataFrame([results])

    results_df.to_csv(
        "reports/final_threshold_test_metrics.csv",
        index=False
    )

    report_df.to_csv(
        "reports/final_threshold_test_classification_report.csv"
    )

    print("\nReports saved:")
    print("- reports/final_threshold_test_metrics.csv")
    print("- reports/final_threshold_test_classification_report.csv")

    print(
        "\nNote: Threshold 0.65 was selected using validation data. "
        "This independent test evaluation does not tune the threshold."
    )


if __name__ == "__main__":
    main()
