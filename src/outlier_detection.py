
"""
Outlier Detection using IQR Method
Home Credit Default Risk Prediction
"""

import pandas as pd


def detect_outliers():
    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    numeric_df = df.select_dtypes(include="number")
    numeric_df = numeric_df.drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")

    results = []

    print("\n========== OUTLIER DETECTION ==========")

    for column in numeric_df.columns:
        series = numeric_df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = (
            (series < lower_bound) | (series > upper_bound)
        ).sum()

        outlier_percentage = (outlier_count / len(series)) * 100

        results.append({
            "feature": column,
            "outlier_count": outlier_count,
            "outlier_percentage": outlier_percentage,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="outlier_percentage",
        ascending=False
    )

    results_df.to_csv(
        "reports/outlier_detection.csv",
        index=False
    )

    print("\nTop 15 features by outlier percentage:")
    print(
        results_df[
            ["feature", "outlier_count", "outlier_percentage"]
        ].head(15).to_string(index=False)
    )

    print("\nSaved results to reports/outlier_detection.csv")
    print("\nOutlier detection completed.")


if __name__ == "__main__":
    detect_outliers()
