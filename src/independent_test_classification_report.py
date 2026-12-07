
"""
Independent Test Classification Report
Home Credit Default Risk Prediction

Saves class-wise precision, recall, F1-score
and support into a CSV report.
"""

import pandas as pd

from sklearn.metrics import classification_report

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

    print("\nPredicting test set...")

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    print("\nGenerating classification report...")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-Default", "Default"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.index.name = "Class"

    report_df.to_csv(
        "reports/independent_test_classification_report.csv"
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report_df.round(4))

    print(
        "\nReport saved to "
        "reports/independent_test_classification_report.csv"
    )


if __name__ == "__main__":
    main()
