"""
Subgroup Performance Analysis
Home Credit Default Risk Prediction

Evaluates model performance across income
and credit amount groups using validation data.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from src.feature_engineering import create_features
from src.three_way_data_split import split_three_way
from src.gradient_boosting import create_gradient_boosting_pipeline


def evaluate_group(name, group, y_true, probabilities):

    if len(group) == 0:
        return None

    predictions = (probabilities[group] >= 0.50).astype(int)

    actual = y_true.iloc[group]

    if actual.nunique() < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(
            actual,
            probabilities[group]
        )

    return {
        "Group": name,
        "Applicants": len(group),
        "Default_Rate": actual.mean(),
        "ROC_AUC": auc,
        "Precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "Recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            actual, predictions, zero_division=0
        )
    }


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

    print("\nTraining Gradient Boosting model...")

    model = create_gradient_boosting_pipeline(X_train)

    model.set_params(
        classifier__class_weight="balanced"
    )

    model.fit(X_train, y_train)

    print("\nGenerating validation predictions...")

    probabilities = model.predict_proba(X_val)[:, 1]

    # Recover original applicant income and credit amounts
    income = X_val["AMT_INCOME_TOTAL"].reset_index(drop=True)
    credit = X_val["AMT_CREDIT"].reset_index(drop=True)
    y_val_reset = y_val.reset_index(drop=True)

    results = []

    # Income groups based on validation-set quartiles
    income_groups = pd.qcut(
        income,
        q=4,
        labels=["Low_Income", "Lower_Middle_Income",
                "Upper_Middle_Income", "High_Income"],
        duplicates="drop"
    )

    for group_name in income_groups.dropna().unique():

        indices = np.where(
            income_groups == group_name
        )[0]

        result = evaluate_group(
            str(group_name),
            indices,
            y_val_reset,
            probabilities
        )

        if result:
            result["Category"] = "Income"
            results.append(result)

    # Credit amount groups based on validation-set quartiles
    credit_groups = pd.qcut(
        credit,
        q=4,
        labels=["Low_Credit", "Lower_Middle_Credit",
                "Upper_Middle_Credit", "High_Credit"],
        duplicates="drop"
    )

    for group_name in credit_groups.dropna().unique():

        indices = np.where(
            credit_groups == group_name
        )[0]

        result = evaluate_group(
            str(group_name),
            indices,
            y_val_reset,
            probabilities
        )

        if result:
            result["Category"] = "Credit_Amount"
            results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "Category",
            "Group",
            "Applicants",
            "Default_Rate",
            "ROC_AUC",
            "Precision",
            "Recall",
            "F1_Score"
        ]
    ]

    results_df.to_csv(
        "reports/subgroup_performance_analysis.csv",
        index=False
    )

    print("\n========== SUBGROUP PERFORMANCE ==========")

    print(
        results_df.round(4).to_string(index=False)
    )

    print(
        "\nReport saved to "
        "reports/subgroup_performance_analysis.csv"
    )

    print(
        "\nNote: Groups are based on validation-set quartiles. "
        "Results are descriptive and do not establish causation "
        "or prove fairness. The independent test set is not used."
    )


if __name__ == "__main__":
    main()