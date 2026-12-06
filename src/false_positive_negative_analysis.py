
"""
False Positive vs False Negative Applicant Analysis
Home Credit Default Risk Prediction
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_split import split_data
from src.gradient_boosting import create_gradient_boosting_pipeline


def run_analysis():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/application_train.csv")

    X_train, X_val, y_train, y_val = split_data(df)

    print("\nTraining balanced Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)
    model.set_params(classifier__class_weight="balanced")

    model.fit(X_train, y_train)

    print("\nPredicting validation data...")

    predictions = model.predict(X_val)

    # Create a dataframe for applicant analysis
    analysis_df = X_val.copy()

    analysis_df["ACTUAL"] = np.asarray(y_val)
    analysis_df["PREDICTED"] = predictions

    # Identify false positives and false negatives
    analysis_df["ERROR_TYPE"] = np.select(
        [
            (analysis_df["ACTUAL"] == 0) &
            (analysis_df["PREDICTED"] == 1),

            (analysis_df["ACTUAL"] == 1) &
            (analysis_df["PREDICTED"] == 0)
        ],
        [
            "False Positive",
            "False Negative"
        ],
        default="Other"
    )

    # Convert age from days into years
    if "DAYS_BIRTH" in analysis_df.columns:
        analysis_df["AGE_YEARS"] = (
            -analysis_df["DAYS_BIRTH"] / 365.25
        )

    # Convert employment duration into years
    # 365243 is a special placeholder, not a real duration
    if "DAYS_EMPLOYED" in analysis_df.columns:
        employment_days = analysis_df["DAYS_EMPLOYED"].replace(
            365243, np.nan
        )

        analysis_df["EMPLOYMENT_YEARS"] = (
            -employment_days / 365.25
        )

    features = [
        "AGE_YEARS",
        "EMPLOYMENT_YEARS",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3"
    ]

    features = [
        feature for feature in features
        if feature in analysis_df.columns
    ]

    print("\nComparing False Positive and False Negative groups...")

    error_groups = ["False Positive", "False Negative"]

    results = []

    for group in error_groups:

        group_df = analysis_df[
            analysis_df["ERROR_TYPE"] == group
        ]

        row = {
            "Error_Type": group,
            "Applicant_Count": len(group_df),
            "Percentage_of_Validation_Set": (
                len(group_df) / len(analysis_df) * 100
            )
        }

        for feature in features:

            row[f"{feature}_Mean"] = group_df[feature].mean()
            row[f"{feature}_Median"] = group_df[feature].median()

        results.append(row)

    results_df = pd.DataFrame(results)

    Path("reports").mkdir(exist_ok=True)

    results_df.to_csv(
        "reports/fp_fn_profile_comparison.csv",
        index=False
    )

    print("\n========== FALSE POSITIVE vs FALSE NEGATIVE ==========")

    print(results_df.to_string(index=False))

    print("\nAnalysis saved to:")
    print("reports/fp_fn_profile_comparison.csv")


if __name__ == "__main__":
    run_analysis()
