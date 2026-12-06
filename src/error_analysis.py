
"""
Prediction Error Analysis
Home Credit Default Risk Prediction
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


def run_error_analysis():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    X_train, X_val, y_train, y_val = split_data(df)

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)
    model.set_params(classifier__class_weight="balanced")

    model.fit(X_train, y_train)

    print("\nGenerating validation predictions...")

    predictions = model.predict(X_val)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    total = len(y_val)

    results = pd.DataFrame({
        "Metric": [
            "True Negatives",
            "False Positives",
            "False Negatives",
            "True Positives",
            "Total Validation Samples",
            "False Positive Rate",
            "False Negative Rate",
            "Overall Error Rate"
        ],
        "Value": [
            tn,
            fp,
            fn,
            tp,
            total,
            fp / (fp + tn),
            fn / (fn + tp),
            (fp + fn) / total
        ]
    })

    Path("reports").mkdir(exist_ok=True)

    results.to_csv(
        "reports/error_analysis.csv",
        index=False
    )

    print("\n========== PREDICTION ERROR ANALYSIS ==========")

    print(f"True Negatives:  {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Positives:  {tp:,}")

    print("\n========== ERROR RATES ==========")

    print(f"False Positive Rate: {fp / (fp + tn):.4f}")
    print(f"False Negative Rate: {fn / (fn + tp):.4f}")
    print(f"Overall Error Rate:  {(fp + fn) / total:.4f}")

    print("\nResults saved to reports/error_analysis.csv")


if __name__ == "__main__":
    run_error_analysis()
